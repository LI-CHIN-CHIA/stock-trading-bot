"""
當沖紙上交易模組
================
每 2 分鐘掃描 TRADEABLE 候選股票，依量能 + K 線形態決策。
即使不交易也會持續記錄盤況（持續盯盤模式）。

特性：
- 獨立 state file：day_trader_state.json（不影響原有帳戶）
- 當日初始資金 DAY_INITIAL_CAPITAL，每日重置
- 13:20 強制平倉（確保當沖 T+0）
- 停損 -1.5%，停利 +2.5%

訊號邏輯：
- VWAP：價格在 VWAP 上方為偏多
- 量能方向：上漲 K 棒買方量估計 vs 下跌 K 棒賣方量
- 突破：最新收盤突破近 10 根 K 棒高點（含量確認）
- K 線形態：錘子線 / 吞噬形態
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, date
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2
import pytz
import yfinance as yf

from utils.constants import OTC_SYMBOLS, TRADEABLE

logger = logging.getLogger(__name__)

# yfinance 開盤前抓不到資料時會發 ERROR-level "possibly delisted" 訊息，對我們是雜訊
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

# Lazy-load DayModel to avoid import errors if ai package isn't ready
try:
    from ai.day_model import DayModel as _DayModel
    _DAY_MODEL_AVAILABLE = True
except ImportError:
    _DAY_MODEL_AVAILABLE = False

TZ = pytz.timezone("Asia/Taipei")

# ── 參數 ─────────────────────────────────────────────────────────────────────
DAY_INITIAL_CAPITAL = float(os.getenv("DAY_INITIAL_CAPITAL", "300000"))
DAY_PER_TRADE_PCT   = float(os.getenv("DAY_PER_TRADE_PCT",   "0.20"))   # 每筆最多 20%
DAY_MAX_POSITIONS   = int(os.getenv("DAY_MAX_POSITIONS",     "3"))
DAY_STOP_LOSS_PCT   = float(os.getenv("DAY_STOP_LOSS_PCT",   "-0.015")) # -1.5%
DAY_TAKE_PROFIT_PCT = float(os.getenv("DAY_TAKE_PROFIT_PCT", "0.025"))  # +2.5%
DAY_FORCE_CLOSE_H   = 13
DAY_FORCE_CLOSE_M   = 20
ENABLE_DAY_TRADING   = os.getenv("ENABLE_DAY_TRADING",   "false").lower() == "true"
ENABLE_SHORT_TRADING = os.getenv("ENABLE_SHORT_TRADING", "false").lower() == "true"

# 手續費 & 證交稅（當沖）
# 手續費折數：0.28 = 2.8 折；1.0 = 無折扣。依券商實際折數設定，回測與紙上損益才會貼近真實
DAY_FEE_DISCOUNT = float(os.getenv("DAY_FEE_DISCOUNT", "1.0"))
_COMMISSION_RATE = 0.001425 * DAY_FEE_DISCOUNT   # 券商手續費 0.1425% × 折數
_STT_RATE        = 0.0015     # 證交稅 0.15%（當沖減半）
_MIN_FEE         = 20         # 最低手續費 20 元

# 真實下單旗標
DAY_REAL_TRADING  = os.getenv("DAY_REAL_TRADING", "false").lower() == "true"
TRADING_USER_ID   = int(os.getenv("TRADING_USER_ID", "0"))   # 0 = 停用 DB 設定查詢
DAY_SHADOW_BUDGET = float(os.getenv("DAY_SHADOW_BUDGET", "160000"))  # 影子帳戶單筆預算（已棄用，保留相容）
_SHADOW_CAPS_STR  = os.getenv("DAY_SHADOW_CAPITALS", "500000,1000000,1500000,2000000,2500000,3000000,3500000,4000000,4500000,5000000")
SHADOW_CAPITALS: list[int] = [int(x.strip()) for x in _SHADOW_CAPS_STR.split(",") if x.strip().isdigit()]

# 移動停利：達 +1.5% 後啟動，trailing distance 1%
DAY_TRAIL_ACTIVATE_PCT = float(os.getenv("DAY_TRAIL_ACTIVATE_PCT", "0.015"))
DAY_TRAIL_DISTANCE_PCT = float(os.getenv("DAY_TRAIL_DISTANCE_PCT", "0.010"))
# 時間衰退：持倉 N 分鐘仍在 ±band 橫盤 → 主動出場
DAY_TIME_DECAY_MIN  = int(os.getenv("DAY_TIME_DECAY_MIN",  "30"))
DAY_TIME_DECAY_BAND = float(os.getenv("DAY_TIME_DECAY_BAND", "0.005"))
# 重播回測（backtest/replay_live.py，30 日）：VWAP 反向出場勝率 0%、空單時間衰退勝率 14%，
# 關閉後多空期望值皆改善，故預設關閉；保留開關以便對照。
DAY_VWAP_EXIT        = os.getenv("DAY_VWAP_EXIT",        "false").lower() == "true"
DAY_SHORT_TIME_DECAY = os.getenv("DAY_SHORT_TIME_DECAY", "false").lower() == "true"

# 量能門檻：近20根1min K 均量至少 15,000 股（≈日均3000張@1min），進場那根至少均量 80%
DAY_MIN_AVG_VOLUME    = int(os.getenv("DAY_MIN_AVG_VOLUME",    "15000"))
DAY_MIN_ENTRY_VOL_PCT = float(os.getenv("DAY_MIN_ENTRY_VOL_PCT", "0.8"))

_INTERVAL = "1m"   # 1-minute bars for tighter monitoring
_PERIOD   = "1d"

WATCH_STOCKS: set[str] = TRADEABLE   # 用現有候選清單

# 大量告警門檻：當前K棒量 >= 均量 × N 倍觸發
VOL_SURGE_ALERT_X = float(os.getenv("VOL_SURGE_ALERT_X", "3.0"))


def _symbol(code: str) -> str:
    return f"{code}.TWO" if code in OTC_SYMBOLS else f"{code}.TW"


def _state_path(real: bool = False) -> Path:
    data_dir = Path(os.getenv("DATA_DIR", Path(__file__).parent.parent))
    return data_dir / ("day_trader_real_state.json" if real else "day_trader_state.json")


# 真實下單：委託前用富邦即時報價；與訊號價（yfinance，可能延遲）差太多就放棄這次訊號
DAY_REAL_MAX_DEVIATION = float(os.getenv("DAY_REAL_MAX_DEVIATION", "0.015"))
# 真實反沖進場委託類型（富邦 OrderType）：DayTrade = 現股當沖先賣；回補用一般現股買進
DAY_SHORT_OPEN_ORDER_TYPE = os.getenv("DAY_SHORT_OPEN_ORDER_TYPE", "DayTrade")
# 真實帳戶的進場訊號用富邦即時 1 分 K 計算（yfinance 只用來篩流動性）
DAY_REAL_LIVE_BARS = os.getenv("DAY_REAL_LIVE_BARS", "true").lower() == "true"
# 模擬帳戶（主模擬＋影子）也用富邦即時 1 分 K：yfinance 延遲 10~20 分，紙上成交價不可信
# 富邦未登入時退回 yfinance；登入但某檔拿不到即時 K → 與真實帳戶一樣不進場
DAY_PAPER_LIVE_BARS = os.getenv("DAY_PAPER_LIVE_BARS", "true").lower() == "true"
# 金管會限空令：低於前一營業日收盤價先賣（現股當沖）若沒買回，不能改成融券/借券賣出 → 會違約，
# 所以遇到受限情況直接不放空（真實與紙上都一樣，紙上績效才代表實盤做得到）。
#   SHORT_RESTRICT_MODE=all  ：2026-11-23 起「全面平盤下禁空」— 所有股票低於前收都不放空（預設）
#   SHORT_RESTRICT_MODE=drop ：2026-11-20 版 — 只限前日跌幅 ≥ DAY_SHORT_LIMIT_DROP 的股票
#   SHORT_RESTRICT_MODE=off  ：金管會解除限空令後改這個
SHORT_RESTRICT_MODE = os.getenv("SHORT_RESTRICT_MODE", "all").lower()
DAY_SHORT_LIMIT_DROP = float(os.getenv("DAY_SHORT_LIMIT_DROP", "0.035"))
_prev_closes: dict = {}   # code -> (date, prev_close, prev_day_change)


def _prev_day(code: str):
    """(前一交易日收盤, 前一交易日漲跌幅)；每檔每天查一次日線，失敗回 None。"""
    today = str(datetime.now(TZ).date())
    hit = _prev_closes.get(code)
    if hit and hit[0] == today:
        return hit[1:]
    try:
        d = yf.Ticker(_symbol(code)).history(period="10d", interval="1d")["Close"].dropna()
        d = d[[x.date() < datetime.now(TZ).date() for x in d.index.tz_convert(TZ)]]
        out = (float(d.iloc[-1]), float(d.iloc[-1] / d.iloc[-2] - 1)) if len(d) >= 2 else None
    except Exception:
        out = None
    if out:
        _prev_closes[code] = (today, *out)
    return out


def short_restricted_by(prev_close, prev_chg, price: float, mode: str | None = None) -> bool:
    """限空令判斷（純函式）；前收未知時保守視為受限。"""
    mode = (mode or SHORT_RESTRICT_MODE)
    if mode == "off":
        return False
    if prev_close is None:
        return True
    if mode == "drop":
        return (prev_chg or 0.0) <= -DAY_SHORT_LIMIT_DROP and price < prev_close
    return price < prev_close


def _short_restricted(code: str, price: float) -> bool:
    if SHORT_RESTRICT_MODE == "off":
        return False
    pd_ = _prev_day(code)
    return short_restricted_by(*(pd_ or (None, None)), price)


_COVER_TIMEOUT = 45   # 回補單幾秒沒成交就取消重下（先賣後買當日一定要買回）


def _candles_df(resp) -> pd.DataFrame | None:
    """富邦/Fugle intraday candles 回應 → 與 yfinance 相同欄位的 DataFrame。"""
    if resp is None:
        return None
    data = resp.get("data") if isinstance(resp, dict) else getattr(resp, "data", None)
    if not data:
        return None
    rows = []
    for c in data:
        g = (lambda k: c.get(k)) if isinstance(c, dict) else (lambda k: getattr(c, k, None))
        try:
            rows.append({"ts": pd.Timestamp(g("date")), "Open": float(g("open")), "High": float(g("high")),
                         "Low": float(g("low")), "Close": float(g("close")), "Volume": float(g("volume") or 0)})
        except (TypeError, ValueError):
            continue
    if not rows:
        return None
    df = pd.DataFrame(rows).set_index("ts").sort_index()
    df = df[df["Volume"] > 0]
    return df if not df.empty else None


def _quote_prices(q) -> dict:
    """富邦/Fugle intraday quote（dict）→ {last, bid, ask}；缺的欄位為 None。"""
    def g(o, k):
        return o.get(k) if isinstance(o, dict) else getattr(o, k, None)
    if q is None:
        return {"last": None, "bid": None, "ask": None}
    last = g(q, "lastPrice") or g(q, "closePrice")
    bids, asks = g(q, "bids") or [], g(q, "asks") or []
    bid = g(bids[0], "price") if bids else None
    ask = g(asks[0], "price") if asks else None
    f = lambda v: float(v) if v not in (None, "", 0) else None
    return {"last": f(last), "bid": f(bid), "ask": f(ask)}


# ── 技術計算 ──────────────────────────────────────────────────────────────────

def _vwap(df: pd.DataFrame) -> pd.Series:
    """累計 VWAP（從當日開盤算起）。"""
    typical = (df["High"] + df["Low"] + df["Close"]) / 3
    cum_vol = df["Volume"].cumsum()
    cum_tp_vol = (typical * df["Volume"]).cumsum()
    return cum_tp_vol / cum_vol.replace(0, np.nan)


def _volume_delta(df: pd.DataFrame) -> pd.Series:
    """
    估算每根 K 棒的買賣方量差值（Volume Delta）。
    Bull candle: buy_vol ≈ volume * (Close-Low)/(High-Low)
    Bear candle: sell_vol ≈ volume * (High-Close)/(High-Low)
    delta = buy_vol - sell_vol
    """
    hl = (df["High"] - df["Low"]).replace(0, np.nan)
    bull = df["Volume"] * (df["Close"] - df["Low"]) / hl
    bear = df["Volume"] * (df["High"] - df["Close"]) / hl
    return (bull - bear).fillna(0)


def _candle_pattern(df: pd.DataFrame) -> str:
    """
    根據最近兩根 K 棒判斷形態，回傳 'hammer' | 'engulf_bull' | 'engulf_bear' | 'none'。
    只看最新兩根。
    """
    if len(df) < 2:
        return "none"
    cur = df.iloc[-1]
    prv = df.iloc[-2]
    body_cur = abs(cur["Close"] - cur["Open"])
    body_prv = abs(prv["Close"] - prv["Open"])
    hl = cur["High"] - cur["Low"]
    if hl == 0:
        return "none"

    # 錘子線（看多反轉）：下影線 >= 2x 實體，上影線 <= 10% hl，小實體
    lower_shadow = min(cur["Open"], cur["Close"]) - cur["Low"]
    upper_shadow = cur["High"] - max(cur["Open"], cur["Close"])
    if (lower_shadow >= 2 * body_cur and
            upper_shadow <= 0.1 * hl and
            body_cur <= 0.4 * hl):
        return "hammer"

    # 看漲吞噬：前一根收黑，當根收紅且實體完全包住前一根實體
    if (prv["Close"] < prv["Open"] and
            cur["Close"] > cur["Open"] and
            cur["Close"] > prv["Open"] and
            cur["Open"] < prv["Close"]):
        return "engulf_bull"

    # 看跌吞噬：前一根收紅，當根收黑且實體完全包住前一根實體
    if (prv["Close"] > prv["Open"] and
            cur["Close"] < cur["Open"] and
            cur["Open"] > prv["Close"] and
            cur["Close"] < prv["Open"]):
        return "engulf_bear"

    return "none"


def _analyze_bars(df: pd.DataFrame) -> dict:
    """
    給定當日分鐘 K，回傳盤況分析結果：
    {
      price, vwap, above_vwap,
      vol_delta_sum,    # 近10根累積量差
      vol_delta_signal, # 'buy' | 'sell' | 'neutral'
      avg_volume,       # 近20根平均量
      last_volume,      # 最新一根量
      vol_surge,        # 最新量 > 2.5x 均量
      breakout,         # 突破近10根高點
      pattern,          # candle pattern
      score,            # 綜合分數 -4~+4，正數偏多
    }
    """
    if len(df) < 5:
        return {}

    vwap_ser   = _vwap(df)
    delta_ser  = _volume_delta(df)
    price      = float(df["Close"].iloc[-1])
    vwap_val   = float(vwap_ser.iloc[-1]) if not np.isnan(vwap_ser.iloc[-1]) else price
    above_vwap = price > vwap_val

    window = min(10, len(df))
    # 指數加權 Volume Delta：近期 K 棒權重較大（λ=1 → 最後一根權重最大）
    raw_delta = delta_ser.iloc[-window:].values
    weights   = np.exp(np.linspace(0, 1, len(raw_delta)))
    delta_sum = float((raw_delta * weights).sum())

    avg_vol    = float(df["Volume"].iloc[-20:].mean()) if len(df) >= 20 else float(df["Volume"].mean())
    last_vol   = float(df["Volume"].iloc[-1])
    vol_surge  = last_vol > 2.5 * avg_vol

    recent_high = float(df["High"].iloc[-window-1:-1].max()) if len(df) > window else float(df["High"].max())
    breakout    = price > recent_high and vol_surge

    pattern = _candle_pattern(df)

    # ── 評分（base -5 ~ +6，不含大盤加成）──────────────────────────────────
    # 注意：大盤加成 (±1/±2) 在 _scan_entries 加入，使評分與市場方向解耦
    score = 0
    if above_vwap:
        score += 1
    else:
        score -= 1

    if delta_sum > 0:
        score += 1
        vol_delta_signal = "buy"
    elif delta_sum < 0:
        score -= 1
        vol_delta_signal = "sell"
    else:
        vol_delta_signal = "neutral"

    if breakout:
        score += 2   # 突破 = 價格 + 大量雙確認，可信度最高給 +2
    if vol_surge:
        score += 1   # 大量本身也加分（方向已由 delta_sum 決定）
    if pattern == "hammer":
        score += 1
    elif pattern == "engulf_bull":
        score += 1
    elif pattern == "engulf_bear":
        score -= 1

    return {
        "price":            price,
        "vwap":             round(vwap_val, 2),
        "above_vwap":       above_vwap,
        "vol_delta_sum":    round(delta_sum, 0),
        "vol_delta_signal": vol_delta_signal,
        "avg_volume":       round(avg_vol, 0),
        "last_volume":      round(last_vol, 0),
        "vol_surge":        vol_surge,
        "breakout":         breakout,
        "pattern":          pattern,
        "score":            score,
    }


_intraday_cache: dict = {}            # code -> (ts, df)；模擬與真實兩個 DayTrader 共用
_intraday_lock = threading.Lock()
_INTRADAY_TTL  = 30                   # 秒


def _fetch_intraday(code: str) -> pd.DataFrame | None:
    """取得當日 1 分鐘 K 線資料（30 秒快取，避免兩個帳戶重複抓同一檔）。"""
    now = time.time()
    with _intraday_lock:
        hit = _intraday_cache.get(code)
    if hit and now - hit[0] < _INTRADAY_TTL:
        return None if hit[1] is None else hit[1].copy()
    try:
        symbol = _symbol(code)
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=_PERIOD, interval=_INTERVAL)
        if df.empty:
            df = None
        else:
            df = df.dropna(subset=["Close"])
            df = df[df["Volume"] > 0]
        with _intraday_lock:
            _intraday_cache[code] = (now, df)
        return None if df is None else df.copy()
    except Exception as e:
        logger.debug(f"[DayTrader] {code} 資料擷取失敗: {e}")
        return None


_live_cache: dict = {}                # code -> (ts, df)；富邦即時 K，真實與模擬共用（省行情額度）
_live_lock  = threading.Lock()
_LIVE_TTL   = 30                      # 秒


def _live_bars_cached(fn, code: str) -> pd.DataFrame | None:
    now = time.time()
    with _live_lock:
        hit = _live_cache.get(code)
    if hit and now - hit[0] < _LIVE_TTL:
        return None if hit[1] is None else hit[1].copy()
    df = _candles_df(fn(code))
    with _live_lock:
        # 被限流/失敗（None）只快取 5 秒，避免整整 30 秒拿不到
        _live_cache[code] = (now if df is not None else now - _LIVE_TTL + 5, df)
    return None if df is None else df.copy()


_user_config_cache: dict = {
    "ts":             0.0,
    "auto_trade":     True,
    "enable_day":     True,    # App「當沖（做多）」開關
    "enable_short":   True,    # App「反沖（做空）」開關
    "real_enable_day":   False,   # App 真實帳戶「當沖（做多）」開關
    "real_enable_short": False,   # App 真實帳戶「反沖（做空）」開關
    "stop_loss_pct":  DAY_STOP_LOSS_PCT,
    "take_profit_pct":DAY_TAKE_PROFIT_PCT,
    "day_budget":     DAY_INITIAL_CAPITAL * DAY_PER_TRADE_PCT,
    "max_positions":  DAY_MAX_POSITIONS,
    # 模擬帳戶額度清單：第一個是主要模擬帳戶，其餘為影子帳戶（App 設定優先）
    "paper_budgets":  [int(DAY_INITIAL_CAPITAL)] + (SHADOW_CAPITALS if DAY_REAL_TRADING else []),
}


def _fetch_user_config() -> dict:
    """查詢 platform DB 中該 user 的所有交易設定。快取 60 秒。
    若 TRADING_USER_ID=0 或 DB 不可達，回傳模組預設值（不中斷交易）。
    """
    if not TRADING_USER_ID:
        return _user_config_cache
    now = time.time()
    if now - _user_config_cache["ts"] < 60:
        return _user_config_cache
    try:
        conn = psycopg2.connect(
            host=os.getenv("PLATFORM_DB_HOST", "postgres"),
            port=int(os.getenv("PLATFORM_DB_PORT", "5432")),
            dbname=os.getenv("PLATFORM_DB_NAME", "trading"),
            user=os.getenv("PLATFORM_DB_USER", "trading"),
            password=os.getenv("PLATFORM_DB_PASS", ""),
            connect_timeout=3,
        )
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT auto_trade, stop_loss_pct, take_profit_pct, day_budget, max_positions,"
                    " paper_budgets, enable_day, enable_short,"
                    " COALESCE(real_enable_day, false), COALESCE(real_enable_short, false)"
                    " FROM platform_configs WHERE user_id = %s LIMIT 1",
                    (TRADING_USER_ID,),
                )
                row = cur.fetchone()
        conn.close()
        if row:
            prev_auto = _user_config_cache["auto_trade"]
            _user_config_cache.update({
                "ts":             now,
                "auto_trade":     bool(row[0]),
                "stop_loss_pct":  float(row[1]),
                "take_profit_pct":float(row[2]),
                "day_budget":     float(row[3]),
                "max_positions":  int(row[4]),
                "enable_day":     bool(row[6]),
                "enable_short":   bool(row[7]),
                "real_enable_day":   bool(row[8]),
                "real_enable_short": bool(row[9]),
            })
            budgets = [int(float(x)) for x in str(row[5] or "").split(",") if x.strip()]
            if budgets:
                _user_config_cache["paper_budgets"] = budgets
            if not row[0] and prev_auto:
                logger.info(f"[DayTrader] 自動下單已由 user_id={TRADING_USER_ID} 在 App 關閉")
        else:
            _user_config_cache["ts"] = now
    except Exception as e:
        logger.debug(f"[DayTrader] DB 查詢 user_config 失敗，沿用上次設定: {e}")
    return _user_config_cache


def _fetch_user_auto_trade() -> bool:
    return _fetch_user_config()["auto_trade"]


_mkt_dir_cache: dict = {"ts": 0.0, "dir": "FLAT", "gap": 0.0}
_us_overnight_cache: dict = {"date": "", "dir": "NEUTRAL", "spx": 0.0, "ndx": 0.0}


def _fetch_mkt_direction() -> tuple[str, float, str]:
    """Return ('UP'|'DOWN'|'FLAT', gap_pct, intraday_signal). Cached 5 min.

    gap_pct       = (cur - prev_close) / prev_close
    intraday_signal:
      'FADE' = 盤中從高點回落 >1.5%（開高回落）
      'PUSH' = 盤中持續推升
      'NONE' = 無明顯盤中走勢
    """
    now = time.time()
    if now - _mkt_dir_cache["ts"] < 300:
        return _mkt_dir_cache["dir"], _mkt_dir_cache["gap"], _mkt_dir_cache.get("intraday", "NONE")
    try:
        df = yf.Ticker("^TWII").history(period="5d", interval="1d")
        if len(df) < 2:
            return "FLAT", 0.0, "NONE"
        prev_close = float(df["Close"].iloc[-2])
        cur = getattr(yf.Ticker("^TWII").fast_info, "last_price", None)
        if not cur:
            return "FLAT", 0.0, "NONE"
        cur = float(cur)
        gap = (cur - prev_close) / prev_close
        d = "UP" if gap >= 0.003 else ("DOWN" if gap <= -0.003 else "FLAT")

        # 盤中走勢：取今日 5m K 棒，判斷是否從高點回落
        intraday_signal = "NONE"
        try:
            idf = yf.Ticker("^TWII").history(period="1d", interval="5m")
            if not idf.empty:
                today_high = float(idf["High"].max())
                pullback = (cur - today_high) / today_high
                if pullback <= -0.015:          # 從高點回落 ≥1.5% → FADE
                    intraday_signal = "FADE"
                elif cur > float(idf["Open"].iloc[0]) * 1.005:
                    intraday_signal = "PUSH"    # 盤中持續推升
        except Exception:
            pass

        _mkt_dir_cache.update({"ts": now, "dir": d, "gap": gap, "intraday": intraday_signal})
        return d, gap, intraday_signal
    except Exception:
        return "FLAT", 0.0, "NONE"


def _fetch_us_overnight() -> tuple[str, float, float]:
    """Return ('BULL'|'BEAR'|'NEUTRAL', spx_pct, ndx_pct). Cached per calendar day.

    台灣交易時段（9:00-13:30 UTC+8）美股已收盤，取前一個美股交易日表現
    作為當日台股開盤方向的結構性參考。
    """
    today = datetime.now(TZ).strftime("%Y-%m-%d")
    if _us_overnight_cache["date"] == today:
        return _us_overnight_cache["dir"], _us_overnight_cache["spx"], _us_overnight_cache["ndx"]
    try:
        spx_df = yf.Ticker("^GSPC").history(period="5d", interval="1d")
        ndx_df = yf.Ticker("^IXIC").history(period="5d", interval="1d")
        if len(spx_df) < 2 or len(ndx_df) < 2:
            return "NEUTRAL", 0.0, 0.0
        spx_pct = float((spx_df["Close"].iloc[-1] - spx_df["Close"].iloc[-2]) / spx_df["Close"].iloc[-2])
        ndx_pct = float((ndx_df["Close"].iloc[-1] - ndx_df["Close"].iloc[-2]) / ndx_df["Close"].iloc[-2])
        avg = (spx_pct + ndx_pct) / 2
        d = "BULL" if avg >= 0.003 else ("BEAR" if avg <= -0.003 else "NEUTRAL")
        _us_overnight_cache.update({"date": today, "dir": d, "spx": spx_pct, "ndx": ndx_pct})
        return d, spx_pct, ndx_pct
    except Exception:
        return "NEUTRAL", 0.0, 0.0


def _mkt_score(gap: float, us_dir: str = "NEUTRAL", intraday: str = "NONE") -> tuple[int, int]:
    """Return (long_bonus, short_bonus).

    語意：
      long_bonus  > 0 → 鼓勵做多（eff_long 更高，更容易過 >= 門檻）
      short_bonus > 0 → 抑制做空（eff_short 更高，更難過 <= 負門檻）
      short_bonus < 0 → 鼓勵做空（eff_short 更負，更容易過 <= 負門檻）

    大盤 UP → short_bonus 為正（抑制空單）；大盤 DOWN → short_bonus 為負（鼓勵空單）。
    注意：此符號邏輯與 long_bonus 相同，均為「順市場方向為正」。
    """
    if gap >= 0.010:
        base_long, base_short = +2, +2    # 大盤強彈：助多抑空
    elif gap >= 0.003:
        base_long, base_short = +1, +1
    elif gap <= -0.010:
        base_long, base_short = -2, -2   # 大盤強跌：抑多助空
    elif gap <= -0.003:
        base_long, base_short = -1, -1
    else:
        base_long, base_short = 0, 0

    # 盤中高點回落修正：開高後盤中明顯回落 → 空方機會增加，降低 1 點抑制
    if intraday == "FADE" and gap > 0.003:
        base_short -= 1

    # 美股方向衝突修正
    if gap >= 0.003 and us_dir == "BEAR":
        base_long = max(0, base_long - 1)        # 開高但美股熊：降低多方信心
    elif gap <= -0.003 and us_dir == "BULL":
        base_short = min(0, base_short + 1)      # 開低但美股牛：降低空方鼓勵力道

    return base_long, base_short


# ── 主類別 ────────────────────────────────────────────────────────────────────

_FAST_MONITOR_INTERVAL = 10   # 持倉時每 10 秒查一次即時價


def _fast_price(code: str) -> float | None:
    """用 yfinance fast_info 快速取得最新成交價（不下載完整 K 棒）。"""
    try:
        info = yf.Ticker(_symbol(code)).fast_info
        p = getattr(info, "last_price", None) or getattr(info, "regularMarketPrice", None)
        return float(p) if p else None
    except Exception:
        return None


def _paper_budgets() -> list[int]:
    out: list[int] = []
    for b in _fetch_user_config()["paper_budgets"]:
        if b > 0 and b not in out:
            out.append(int(b))
    return out or [int(DAY_INITIAL_CAPITAL)]


def _new_shadow(cap: int) -> dict:
    return {"initial": int(cap), "cash": float(cap), "pnl": 0.0, "holdings": {}, "traded": 0.0}


def _day_room(acc: dict) -> float:
    """模擬帳戶今日還能進場的金額：額度 = 一天的進場總額（買進＋放空，平倉後不回補）。"""
    return max(0.0, acc["initial"] - acc.get("traded", 0.0))


def _new_shadows() -> dict:
    """額外的模擬帳戶（設定清單中第一個以外的額度）。"""
    return {str(cap): _new_shadow(cap) for cap in _paper_budgets()[1:]}


def _paper_account(cap: float) -> str:
    return f"paper-{int(cap)}"


class DayTrader:
    """當沖紙上交易，每 1 分鐘 run_cycle() 一次；持倉時背景執行緒每 10 秒盯盤。"""

    def __init__(self, real: bool = False):
        # real=True：真實帳戶（account="real"），只送富邦委託、絕不紙上結算；
        # real=False：模擬帳戶（主模擬 + 影子帳戶），永遠只做紙上交易。
        self.real          = real
        self._quote_fn     = None   # callable(code) -> 富邦 intraday quote（真實帳戶用）
        self._candles_fn   = None   # callable(code) -> 富邦 intraday candles（真實帳戶訊號用）
        self._lock         = threading.RLock()
        self._state        = self._load_state()
        self._model        = self._load_model()
        self._monitor_stop = threading.Event()
        self._monitor_thr: threading.Thread | None = None
        # 真實下單 SDK 注入（預設為 None，即純紙上模式）
        self._place_order_fn:     object = None  # callable(code, side, shares, price) -> order_no|None
        self._check_filled_fn:    object = None  # callable(code, order_no) -> (qty, fill_price)
        self._cancel_order_fn:    object = None  # callable(code, order_no)
        self._inventories_fn:     object = None  # callable() -> SDK result (inventories)
        self._unrealized_fn:      object = None  # callable() -> SDK result (unrealized_gains)
        self._daytrade_info_fn:   object = None  # callable(code) -> SDK result (daytrade_and_stock_info)
        self._daytrade_cache:     dict   = {}    # code -> {date, status, quota, eligible}
        self._pending_buy_orders:  dict = {}   # order_no -> {code, shares, price, reserved_cash, analysis, predicted_gain, placed_at}
        self._pending_sell_orders: dict = {}   # order_no -> {code, shares, price, reason, placed_at}
        # 從 state 還原（啟動後恢復未成交委託，避免重啟後遺漏）
        self._pending_buy_orders  = self._state.pop("pending_buy",  {})
        self._pending_sell_orders = self._state.pop("pending_sell", {})
        self._pending_short_orders = self._state.pop("pending_short", {})   # 真實反沖進場（先賣）
        self._pending_cover_orders = self._state.pop("pending_cover", {})   # 真實反沖回補（買回）
        self._last_monitoring_tg_ts: float = 0.0  # 上次盯盤 Telegram 發送時間
        # 若啟動時已有持倉（跨週期 reload），立即啟動背景監控
        if self._state.get("holdings"):
            self._start_fast_monitor()

    # ── SDK 注入（真實下單）─────────────────────────────────────────────────────

    def set_real_trading(self, place_order_fn, check_filled_fn, cancel_order_fn=None,
                         inventories_fn=None, unrealized_fn=None, daytrade_info_fn=None,
                         quote_fn=None, candles_fn=None):
        """
        注入 TradingBot 的下單 / 查詢成交 / 取消委託 / 庫存查詢 / 當沖資格查詢函式。
        呼叫後若 DAY_REAL_TRADING=true，買賣將透過 Fubon SDK 執行。
        """
        self._place_order_fn    = place_order_fn
        self._check_filled_fn   = check_filled_fn
        self._cancel_order_fn   = cancel_order_fn
        self._inventories_fn    = inventories_fn
        self._unrealized_fn     = unrealized_fn
        self._daytrade_info_fn  = daytrade_info_fn
        self._quote_fn          = quote_fn
        self._candles_fn        = candles_fn
        if not self.real:
            raise RuntimeError("set_real_trading 只能用在真實帳戶 DayTrader(real=True)")
        logger.info(f"[DayTrader-真實] 富邦下單已接上（DAY_REAL_TRADING={DAY_REAL_TRADING}），"
                    f"單筆額度/最大持倉/開關由 App 設定")

    def set_live_bars(self, candles_fn):
        """模擬帳戶接上富邦即時 1 分 K（只讀行情，不下單）。"""
        if self.real:
            raise RuntimeError("真實帳戶請用 set_real_trading")
        self._candles_fn = candles_fn
        logger.info(f"[DayTrader] 模擬帳戶改用富邦即時 1 分 K（DAY_PAPER_LIVE_BARS={DAY_PAPER_LIVE_BARS}）")

    def _live_on(self) -> bool:
        """訊號/盯盤是否用富邦即時 K。"""
        if self.real:
            return DAY_REAL_LIVE_BARS
        return DAY_PAPER_LIVE_BARS and self._candles_fn is not None

    # ── 真實帳戶：App 設定與即時報價 ────────────────────────────────────────────

    def _real_ready(self) -> bool:
        """真實下單所有條件：伺服器允許 + 已登入富邦 + App 自動下單開。"""
        return (self.real and DAY_REAL_TRADING and self._place_order_fn is not None
                and _fetch_user_config()["auto_trade"])

    def _max_pos(self) -> int:
        return int(_fetch_user_config()["max_positions"]) if self.real else DAY_MAX_POSITIONS

    def _live_quote(self, code: str) -> dict:
        if not self._quote_fn:
            return _quote_prices(None)
        try:
            return _quote_prices(self._quote_fn(code))
        except Exception as e:
            logger.warning(f"[DayTrader-真實] {code} 富邦報價失敗: {e}")
            return _quote_prices(None)

    def _live_bars(self, code: str) -> pd.DataFrame | None:
        if not self._candles_fn:
            return None
        try:
            return _live_bars_cached(self._candles_fn, code)
        except Exception as e:
            logger.warning(f"[DayTrader{'-真實' if self.real else ''}] {code} 富邦即時K線失敗: {e}")
            return None

    def _bars(self, code: str) -> pd.DataFrame | None:
        """持倉監控用 K 線：優先富邦即時（模擬帳戶未接富邦時用 yfinance）。"""
        if self._live_on():
            df = self._live_bars(code)
            if df is not None and not df.empty:
                return df
        return _fetch_intraday(code)

    def _n_positions(self) -> int:
        """持倉 + 所有進行中委託（真實帳戶的委託未成交前也佔一個名額）。"""
        return (len(self._state["holdings"]) + len(self._pending_buy_orders)
                + len(self._pending_short_orders) + len(self._pending_cover_orders))

    def _px(self, code: str) -> float | None:
        """盯盤用現價：真實帳戶用富邦即時價，模擬帳戶用 yfinance。"""
        if self.real:
            return self._live_quote(code)["last"]
        if self._live_on():
            df = self._live_bars(code)
            if df is not None and not df.empty:
                return float(df["Close"].iloc[-1])
        return _fast_price(code)

    # ── 10 秒背景盯盤 ─────────────────────────────────────────────────────────

    def _start_fast_monitor(self):
        if self._monitor_thr and self._monitor_thr.is_alive():
            return
        self._monitor_stop.clear()
        self._monitor_thr = threading.Thread(
            target=self._fast_monitor_loop, daemon=True, name="DayTrader-FastMonitor"
        )
        self._monitor_thr.start()
        logger.info("[DayTrader] ⏱ 10秒盯盤執行緒已啟動")

    def _stop_fast_monitor(self):
        self._monitor_stop.set()

    def _fast_monitor_loop(self):
        """背景執行緒：有持倉時每 10 秒檢查停損/停利。
        設計原則：網路 I/O (_fast_price) 在鎖外執行，避免與 run_cycle 互相卡死。
        """
        while not self._monitor_stop.is_set():
            time.sleep(_FAST_MONITOR_INTERVAL)
            # 快速快照（短暫持鎖）
            with self._lock:
                holdings_snap = dict(self._state.get("holdings", {}))
            if not holdings_snap:
                self._monitor_stop.set()
                logger.info("[DayTrader] ⏱ 無持倉，10秒盯盤執行緒停止")
                break
            now = self._now_tw()
            if not ((9, 0) <= (now.hour, now.minute) <= (13, 30)):
                continue
            # 網路取價在鎖外（避免佔鎖 0.5~2 秒）
            for key in list(holdings_snap):
                h = holdings_snap[key]
                is_short = h.get("direction") == "short"
                code = h.get("code", key) if is_short else key
                try:
                    price = self._px(code)
                    if price is None:
                        continue

                    if is_short:
                        sl = h["stop_loss"]
                        tp = h["take_profit"]
                        pct = (h["entry_price"] - price) / h["entry_price"]
                        if now.second < 15:
                            try:
                                from utils.telegram_notify import send, _name
                                send(
                                    f"📍 <b>反沖盯盤 {_name(code)}</b>  {price:.2f}"
                                    f"  ({pct:+.2%})\n"
                                    f"SL {sl:.2f} / TP {tp:.2f}",
                                    key=f"watch_s:{code}:{now.minute}",
                                    cooldown=50,
                                )
                            except Exception:
                                pass
                        if price >= sl:
                            self._paper_cover(code, price, f"停損 {sl:.2f}")
                        elif price <= tp:
                            self._paper_cover(code, price, f"停利 {tp:.2f}")
                        continue

                    # 多方邏輯
                    # 移動停利更新（在鎖內；holdings_snap[key] 與 _state["holdings"][key] 共享引用）
                    with self._lock:
                        self._update_trailing_stop(code, price)

                    h = holdings_snap[key]
                    entry = h["entry_price"]
                    pct   = (price - entry) / entry
                    sl    = h["stop_loss"]   # 可能已被 _update_trailing_stop 上移
                    tp    = h["take_profit"]

                    # 推播持倉狀態（每分鐘第一次 tick，避免過多訊息）
                    if now.second < 15:
                        try:
                            from utils.telegram_notify import send, _name
                            send(
                                f"📍 <b>釘盤 {_name(code)}</b>  {price:.2f}"
                                f"  ({pct:+.2%})\n"
                                f"SL {sl:.2f} / TP {tp:.2f}",
                                key=f"watch:{code}:{now.minute}",
                                cooldown=50,
                            )
                        except Exception:
                            pass

                    # 觸發停損/停利（_paper_sell 內部持鎖）
                    if price <= sl:
                        self._paper_sell(code, price, f"停損 {sl:.2f}")
                    elif price >= tp:
                        self._paper_sell(code, price, f"停利 {tp:.2f}")
                    # 即將觸碰停損 (距 SL < 0.3%) → 緊急預警
                    elif (price - sl) / entry < 0.003:
                        try:
                            from utils.telegram_notify import send, _name
                            send(f"⚠️ <b>接近停損 {_name(code)}</b>  現價 {price:.2f}  SL {sl:.2f}",
                                 key=f"nearsl:{code}", cooldown=120)
                        except Exception:
                            pass
                except Exception as e:
                    logger.debug(f"[DayTrader] fast_monitor {code} 異常: {e}")
            with self._lock:
                self._save_state()

    def _load_model(self):
        if not _DAY_MODEL_AVAILABLE:
            return None
        try:
            m = _DayModel.load_latest()
            if m:
                logger.info(f"[DayTrader] 當沖 model 已載入，trained_at={m.trained_at}")
            else:
                logger.info("[DayTrader] 無當沖 model，使用純規則選股")
            return m
        except Exception as e:
            logger.warning(f"[DayTrader] model 載入失敗: {e}")
            return None

    # ── 狀態 I/O ─────────────────────────────────────────────────────────────

    def _load_state(self) -> dict:
        path = _state_path(self.real)
        if path.exists():
            try:
                with open(path, encoding="utf-8") as f:
                    state = json.load(f)
                # 遷移：舊單一影子帳戶欄位 → 新多帳戶 shadows dict
                if "shadow_cash" in state or "shadow_holdings" in state:
                    state.pop("shadow_cash",     None)
                    state.pop("shadow_pnl",      None)
                    state.pop("shadow_holdings", None)
                state.setdefault("shadows", {} if self.real else _new_shadows())
                return state
            except Exception:
                pass
        return self._new_state()

    def _new_state(self) -> dict:
        if self.real:
            cfg = _fetch_user_config()
            cap = float(cfg["day_budget"]) * int(cfg["max_positions"])   # 真實一天總額度 = 單筆 × 最大持倉
        else:
            cap = float(_paper_budgets()[0])
        return {
            "date":           str(datetime.now(TZ).date()),
            "initial":        cap,
            "cash":           cap,
            "holdings":       {},
            "trade_log":      [],
            "daily_pnl":      0.0,
            "watch_log":      {},
            "shadows":        {} if self.real else _new_shadows(),
            "short_cooldown": {},   # {code: last_cover_ts}
            "traded":         0.0,  # 今日累計進場金額（模擬額度 = 一天進場總額）
        }

    def _account(self, is_real: bool = False) -> str:
        if is_real or self.real:
            return "real"
        return _paper_account(self._state.get("initial", DAY_INITIAL_CAPITAL))

    def _trade_budget(self) -> float:
        """單筆預算：模擬 = 帳戶額度 × 比例；真實 = App 的單筆額度。兩者都受「今日剩餘額度」限制。"""
        if self.real:
            per = float(_fetch_user_config()["day_budget"])
        else:
            per = self._state.get("initial", DAY_INITIAL_CAPITAL) * DAY_PER_TRADE_PCT
        return max(0.0, min(per, self._state["cash"], _day_room(self._state)))

    def _sync_shadows(self):
        """依 App 設定增減影子帳戶（需在 _lock 內呼叫）。有持倉的帳戶等平倉後才移除。"""
        if self.real:
            return
        shadows = self._state.setdefault("shadows", {})
        main_cap = int(self._state.get("initial", DAY_INITIAL_CAPITAL))
        want = {str(c) for c in _paper_budgets()[1:] if c != main_cap}
        for k in want - set(shadows):
            shadows[k] = _new_shadow(int(k))
            logger.info(f"[DayTrader] 新增模擬帳戶 {int(k)//10000}萬")
        for k in [k for k, acc in shadows.items() if k not in want and not acc["holdings"]]:
            del shadows[k]

    def _report_shadow(self, acc: dict, code: str, side: str, shares: int, price: float,
                       reason: str, pnl: float = 0.0):
        """影子帳戶成交與持倉回報到 platform（App 依帳戶區分顯示）。"""
        account = _paper_account(acc["initial"])
        try:
            from utils.platform_signal import report_trade, report_position
            report_trade(user_id=TRADING_USER_ID, code=code, action=side, shares=shares,
                         price=price, pnl=pnl, reason=reason, is_real=False, account=account)
            direction = "SHORT" if side in ("SHORT", "COVER") else "LONG"
            report_position(TRADING_USER_ID, code, direction,
                            shares if side in ("BUY", "SHORT") else 0, price,
                            is_real=False, account=account)
        except Exception:
            pass

    def _save_state(self):
        try:
            # 寫入前把 pending orders 一併存入 state（啟動後可還原）
            self._state["pending_buy"]  = dict(self._pending_buy_orders)
            self._state["pending_sell"] = dict(self._pending_sell_orders)
            self._state["pending_short"] = dict(self._pending_short_orders)
            self._state["pending_cover"] = dict(self._pending_cover_orders)
            with open(_state_path(self.real), "w", encoding="utf-8") as f:
                json.dump(self._state, f, ensure_ascii=False, indent=2, default=str)
        except Exception as e:
            logger.warning(f"[DayTrader] state 儲存失敗: {e}")

    def _reset_if_new_day(self):
        today = str(datetime.now(TZ).date())
        if self._state.get("date") != today:
            leftover = self._state.get("holdings", {})
            # 真實帳戶：昨天沒平掉的現股多單還在券商庫存 → 帶到今天，開盤第一輪就賣出（不再無人監控）
            carry = {k: dict(h, force_exit="昨日未平倉，開盤賣出", carried=True)
                     for k, h in leftover.items()
                     if self.real and h.get("is_real") and not k.startswith("SHORT_")}
            if leftover:
                logger.warning(f"[DayTrader] ⚠️ 昨日有 {len(leftover)} 個未平倉部位: {list(leftover)}"
                               f"{'，真實多單帶到今天開盤賣出' if carry else ''}")
                try:
                    from utils.telegram_notify import send
                    lines = []
                    for c, h in leftover.items():
                        tag = ("→ 今天開盤自動賣出" if c in carry
                               else "→ 空單未回補！請立即手動處理" if self.real and c.startswith("SHORT_")
                               else "→ 紙上部位已清除")
                        lines.append(f"  {c}: {h['shares']}股 @{h['entry_price']:.2f} {tag}")
                    send(f"{'🚨' if self.real else '⚠️'} <b>當沖{'(真實)' if self.real else ''}未平倉</b>\n"
                         f"昨日收盤後仍有 {len(leftover)} 筆持倉:\n" + "\n".join(lines),
                         key=f"leftover:{'real' if self.real else 'paper'}:{today}", cooldown=0)
                except Exception:
                    pass
            logger.info(f"[DayTrader] 新的一天（{today}），重置帳戶")
            closed_pnl = self._state.get("daily_pnl", 0.0)
            self._state = self._new_state()
            self._state["date"] = today
            self._state["holdings"].update(carry)
            self._pending_buy_orders  = {}
            self._pending_sell_orders = {}
            self._pending_short_orders = {}
            self._pending_cover_orders = {}
            logger.info(f"[DayTrader] 昨日損益 {closed_pnl:+,.0f} TWD")

    # ── 時間判斷 ──────────────────────────────────────────────────────────────

    @staticmethod
    def _now_tw() -> datetime:
        return datetime.now(TZ)

    def _is_market_open(self) -> bool:
        now = self._now_tw()
        if now.weekday() >= 5:
            return False
        return (9, 0) <= (now.hour, now.minute) <= (13, 30)

    def _is_after_close(self) -> bool:
        """收盤後到 14:30（當天）：真實帳戶還要確認委託、告警沒平掉的部位。"""
        now = self._now_tw()
        return now.weekday() < 5 and (13, 30) < (now.hour, now.minute) <= (14, 30)

    def _after_close_check(self):
        """真實帳戶收盤後：繼續確認委託成交，仍有持倉或委託就 Telegram 告警（每小時最多一次）。"""
        if self._pending_buy_orders or self._pending_sell_orders or \
                self._pending_short_orders or self._pending_cover_orders:
            try:
                self._confirm_pending_orders()
            except Exception as e:
                logger.warning(f"[DayTrader-真實] 收盤後確認委託失敗: {e}")
        h = self._state.get("holdings", {})
        pend = [o["code"] for d in (self._pending_buy_orders, self._pending_sell_orders,
                                    self._pending_short_orders, self._pending_cover_orders) for o in d.values()]
        if not h and not pend:
            return
        longs = [f"  {c}: {x['shares']}股（明天開盤自動賣出，可考慮盤後定價 13:40~14:30 手動賣）"
                 for c, x in h.items() if not c.startswith("SHORT_")]
        shorts = [f"  {x.get('code', c[6:])}: {x['shares']}股 空單未回補！今天必須手動買回，否則違約"
                  for c, x in h.items() if c.startswith("SHORT_")]
        logger.error(f"[DayTrader-真實] 🚨 收盤後仍有未平倉 持倉={list(h)} 委託={pend}")
        self._alert("🚨 <b>收盤後真實帳戶仍有未平倉</b>\n" + "\n".join(shorts + longs)
                    + (f"\n未結委託: {', '.join(pend)}" if pend else "")
                    + "\n請到富邦 App 確認庫存與委託",
                    key=f"after_close:{self._state.get('date')}", cooldown=3600)

    def _is_buy_window(self) -> bool:
        """09:05 ~ 12:30 均可買進（大量突破盤中隨時出現）。"""
        now = self._now_tw()
        return (9, 5) <= (now.hour, now.minute) < (12, 30)

    def _is_force_close_time(self) -> bool:
        now = self._now_tw()
        return (now.hour, now.minute) >= (DAY_FORCE_CLOSE_H, DAY_FORCE_CLOSE_M)

    # ── 買賣執行（紙上）──────────────────────────────────────────────────────

    def _paper_buy(self, code: str, price: float, analysis: dict,
                   predicted_gain: float | None = None) -> bool:
        with self._lock:
            return self.__paper_buy(code, price, analysis, predicted_gain)

    def __paper_buy(self, code: str, price: float, analysis: dict,
                    predicted_gain: float | None = None) -> bool:
        holdings = self._state["holdings"]
        if code in holdings:
            return False
        # 也排除正在等待成交的買單（避免重複下單）
        if any(o["code"] == code and o["side"] == "BUY" for o in self._pending_buy_orders.values()):
            return False
        if f"SHORT_{code}" in holdings or any(o["code"] == code for o in
                list(self._pending_short_orders.values()) + list(self._pending_cover_orders.values())):
            return False   # 同一檔不同時做多做空
        if self._n_positions() >= self._max_pos():
            return False

        if self.real:
            # 真實帳戶：條件不齊就不做（絕不退回紙上，紙上是模擬帳戶的事）
            if not (self._real_ready() and _fetch_user_config()["real_enable_day"]):
                return False
            # 以富邦即時報價下單；訊號價（yfinance）落後太多 → 訊號已過時，放棄
            q = self._live_quote(code)
            live = q["ask"] or q["last"]
            if not live:
                logger.warning(f"[DayTrader-真實] {code} 取不到富邦即時報價，不下單")
                return False
            dev = live / price - 1
            if abs(dev) > DAY_REAL_MAX_DEVIATION:
                logger.info(f"[DayTrader-真實] {code} 即時價 {live:.2f} 與訊號價 {price:.2f} 差 {dev:+.2%}"
                            f"（上限 ±{DAY_REAL_MAX_DEVIATION:.1%}），訊號過時不下單")
                return False
            price = live

        budget  = self._trade_budget()
        # 當沖只能整張（零股不支援當沖），不足1張直接跳過
        shares = int(budget // (price * 1000)) * 1000
        if shares <= 0:
            logger.debug(f"[DayTrader] ⛔ {code} 預算不足一張  需={price*1000:,.0f}  可用={budget:,.0f}，跳過")
            return False
        cost     = shares * price
        buy_fee  = max(_MIN_FEE, round(cost * _COMMISSION_RATE))
        total_cost = cost + buy_fee
        if total_cost > self._state["cash"]:
            return False

        # 真實下單路徑（非阻塞，等待下次 _confirm_pending_orders 確認成交）
        if self.real:
            order_no = self._place_order_fn(code, "BUY", shares, price)
            if not order_no:
                logger.warning(f"[DayTrader-真實] ❌ {code} 真實買單送出失敗")
                return False
            # 預扣資金與當日額度，成交後才建倉；若失敗/超時則退款
            self._state["cash"] -= total_cost
            self._state["traded"] = self._state.get("traded", 0.0) + cost
            self._pending_buy_orders[order_no] = {
                "side": "BUY", "code": code, "shares": shares, "price": price,
                "reserved_cash": total_cost, "reserved_traded": cost, "analysis": analysis,
                "predicted_gain": predicted_gain, "placed_at": time.time(),
            }
            logger.info(
                f"[DayTrader-真實] ⏳ 買單送出 {code} {shares}股 @{price:.2f}（富邦即時價）"
                f"  單筆額度={_fetch_user_config()['day_budget']:,.0f}  單號={order_no}"
            )
            return True

        _cfg = _fetch_user_config()
        _sl  = _cfg["stop_loss_pct"]
        _tp  = _cfg["take_profit_pct"]
        self._state["cash"] -= total_cost
        self._state["traded"] = self._state.get("traded", 0.0) + cost
        holdings[code] = {
            "shares":         shares,
            "entry_price":    price,
            "entry_time":     self._now_tw().strftime("%H:%M"),
            "entry_ts":       time.time(),
            "is_real":        False,  # 紙上買入，賣出不走真實委託
            "cost":           total_cost,   # 含買進手續費
            "stop_loss":      round(price * (1 + _sl), 2),
            "take_profit":    round(price * (1 + _tp), 2),
            "predicted_gain": round(predicted_gain * 100, 3) if predicted_gain is not None else None,
        }
        self._log_trade(code, "BUY", shares, price, "當沖買入", analysis, predicted_gain, is_real=False)
        try:
            from utils.platform_signal import report_position as _rpos
            _rpos(TRADING_USER_ID, code, "LONG", shares, price, is_real=False, account=self._account())
        except Exception:
            pass
        gain_str = f"  model={predicted_gain*100:.2f}%" if predicted_gain is not None else ""
        logger.info(
            f"[DayTrader] 🟢 買入 {code}  {shares}股 @{price:.2f}"
            f"  score={analysis.get('score')}  delta={analysis.get('vol_delta_signal')}"
            f"{gain_str}"
        )
        try:
            from utils.telegram_notify import notify_buy
            notify_buy("當沖", code, shares, price,
                       f"score={analysis.get('score')} model={predicted_gain*100:.2f}%" if predicted_gain else f"score={analysis.get('score')}")
        except Exception:
            pass
        # 有持倉 → 啟動 10 秒盯盤執行緒
        self._start_fast_monitor()
        return True

    # ── 反沖（空方）紙上交易 ──────────────────────────────────────────────────

    def _paper_short(self, code: str, price: float, analysis: dict) -> bool:
        """空方進場：模擬先賣後買（反沖），只走紙上，不送真實委託。"""
        if not self.real and _short_restricted(code, price):
            logger.info(f"[DayTrader] {code} @{price:.2f} 低於前收，限空令（{SHORT_RESTRICT_MODE}）下實盤不能放空，紙上也略過")
            return False
        with self._lock:
            holdings = self._state["holdings"]
            short_key = f"SHORT_{code}"
            if short_key in holdings or code in holdings:
                return False
            if self._n_positions() >= self._max_pos():
                return False
            if self.real:
                return self.__real_short(code, price, analysis)   # 只送富邦委託，絕不轉紙上

            budget = self._trade_budget()
            shares = int(budget // (price * 1000)) * 1000
            if shares <= 0:
                logger.debug(f"[DayTrader] {code} 單價過高/預算不足，略過空單（需 {price*1000:,.0f}，上限 {budget:,.0f}）")
                return False

            sell_value = shares * price
            sell_fee   = max(_MIN_FEE, round(sell_value * _COMMISSION_RATE))
            stt        = round(sell_value * _STT_RATE)
            self._state["traded"] = self._state.get("traded", 0.0) + sell_value

            holdings[short_key] = {
                "code":         code,
                "direction":    "short",
                "shares":       shares,
                "entry_price":  price,
                "entry_time":   self._now_tw().strftime("%H:%M"),
                "entry_ts":     time.time(),
                "is_real":      False,
                "proceeds":     sell_value - sell_fee - stt,   # 賣出淨收
                "stop_loss":    round(price * (1 + abs(_fetch_user_config()["stop_loss_pct"])), 2),
                "take_profit":  round(price * (1 - abs(_fetch_user_config()["take_profit_pct"])), 2),
            }
            self._log_trade(code, "SHORT", shares, price, "反沖賣出", analysis, is_real=False)
            try:
                from utils.platform_signal import report_position as _rpos
                _rpos(TRADING_USER_ID, code, "SHORT", shares, price, is_real=False, account=self._account())
            except Exception:
                pass
            logger.info(
                f"[DayTrader] 🔴 反沖空頭 {code}  {shares}股 @{price:.2f}"
                f"  score={analysis.get('score')}  delta={analysis.get('vol_delta_signal')}"
            )
            try:
                from utils.telegram_notify import notify_buy
                notify_buy("反沖(空)", code, shares, price,
                           f"score={analysis.get('score')} 反沖空頭進場")
            except Exception:
                pass
            self._start_fast_monitor()
            return True

    def __real_short(self, code: str, price: float, analysis: dict) -> bool:
        """真實反沖進場：富邦現股當沖先賣（需在 _lock 內呼叫）。成交後才建倉。"""
        cfg = _fetch_user_config()
        if not (self._real_ready() and cfg["real_enable_short"]):
            return False
        if any(o["code"] == code for o in
               list(self._pending_short_orders.values()) + list(self._pending_cover_orders.values())
               + list(self._pending_buy_orders.values()) + list(self._pending_sell_orders.values())):
            return False
        q = self._live_quote(code)
        live = q["bid"] or q["last"]
        if not live:
            logger.warning(f"[DayTrader-真實] {code} 取不到富邦即時報價，不放空")
            return False
        dev = live / price - 1
        if abs(dev) > DAY_REAL_MAX_DEVIATION:
            logger.info(f"[DayTrader-真實] {code} 即時價 {live:.2f} 與訊號價 {price:.2f} 差 {dev:+.2%}"
                        f"（上限 ±{DAY_REAL_MAX_DEVIATION:.1%}），不放空")
            return False
        if _short_restricted(code, live):
            logger.info(f"[DayTrader-真實] {code} 先賣價 {live:.2f} 低於前收（限空令 {SHORT_RESTRICT_MODE}："
                        f"沒買回不能轉融券），不放空")
            return False
        shares = int(self._trade_budget() // (live * 1000)) * 1000
        if shares <= 0:
            return False
        value = shares * live
        order_no = self._place_order_fn(code, "SELL", shares, live, order_type=DAY_SHORT_OPEN_ORDER_TYPE)
        if not order_no:
            logger.warning(f"[DayTrader-真實] ❌ {code} 反沖先賣委託送出失敗")
            self._alert(f"❌ <b>反沖先賣送出失敗</b> {code} {shares}股 @{live:.2f}\n"
                        f"請確認富邦帳戶已開通現股當沖先賣", key=f"short_fail:{code}", cooldown=600)
            return False
        # 預扣額度（成交後才建倉；被拒/超時退回）
        self._state["cash"]  -= value
        self._state["traded"] = self._state.get("traded", 0.0) + value
        self._pending_short_orders[order_no] = {
            "side": "SHORT", "code": code, "shares": shares, "price": live,
            "reserved": value, "analysis": analysis, "placed_at": time.time(),
        }
        logger.info(f"[DayTrader-真實] ⏳ 反沖先賣送出 {code} {shares}股 @{live:.2f}（富邦即時價）"
                    f"  單筆額度={cfg['day_budget']:,.0f}  單號={order_no}")
        return True

    def __real_cover(self, h: dict, price: float, reason: str) -> float:
        """真實反沖回補：以富邦即時賣一價買回（需在 _lock 內呼叫）。損益等成交後計算。"""
        code = h["code"]
        if any(o["code"] == code for o in self._pending_cover_orders.values()):
            return 0.0
        retries = int(h.get("cover_retries", 0))
        q = self._live_quote(code)
        px = q["ask"] or q["last"] or price
        px = px * (1 + 0.002 * min(retries, 5))     # 重試時逐步加價，確保當日買回
        order_no = self._place_order_fn(code, "BUY", h["shares"], px)
        if not order_no:
            h["force_exit"] = reason                 # 留著持倉，下一輪（或 10 秒盯盤）再送
            self._alert(f"🚨 <b>反沖回補送出失敗</b> {code} {h['shares']}股\n原因={reason}\n"
                        f"先賣部位必須當日買回，系統會持續重試；必要時請手動回補",
                        key=f"cover_fail:{code}", cooldown=60)
            return 0.0
        self._state["holdings"].pop(f"SHORT_{code}", None)
        self._pending_cover_orders[order_no] = dict(h, price=px, reason=reason,
                                                    placed_at=time.time(), cancel_sent=False)
        logger.info(f"[DayTrader-真實] ⏳ 反沖回補送出 {code} {h['shares']}股 @{px:.2f}"
                    f"  原因={reason}  單號={order_no}")
        return 0.0

    def _requeue_real_short(self, o: dict, shares: int | None = None):
        """回補沒成交：把空單放回持倉並標記 force_exit，下一輪立即再回補（需在 _lock 內呼叫）。"""
        key = f"SHORT_{o['code']}"
        if key in self._state["holdings"]:
            return
        h = {k: v for k, v in o.items()
             if k not in ("price", "reason", "placed_at", "cancel_sent", "analysis")}
        if shares is not None and shares != o["shares"]:
            ratio = shares / o["shares"]
            h["proceeds"] = o["proceeds"] * ratio
            h["reserved"] = o.get("reserved", 0.0) * ratio
            h["shares"]   = shares
        h["force_exit"]    = o.get("reason", "重試回補")
        h["cover_retries"] = int(o.get("cover_retries", 0)) + 1
        self._state["holdings"][key] = h

    def _paper_cover(self, code: str, price: float, reason: str) -> float:
        """空方平倉：買回，計算損益。"""
        with self._lock:
            holdings = self._state["holdings"]
            short_key = f"SHORT_{code}"
            if short_key not in holdings:
                return 0.0
            if self.real:
                if not holdings[short_key].get("is_real") or self._place_order_fn is None:
                    return 0.0
                return self.__real_cover(holdings[short_key], price, reason)
            h = holdings.pop(short_key)
            shares = h["shares"]
            buy_back = shares * price
            buy_fee  = max(_MIN_FEE, round(buy_back * _COMMISSION_RATE))
            pnl = h["proceeds"] - (buy_back + buy_fee)
            self._state["daily_pnl"] += pnl
            # 記錄冷卻計時，避免同日反覆進場同一空標
            self._state.setdefault("short_cooldown", {})[code] = time.time()
            self._log_trade(code, "COVER", shares, price, reason, {}, is_real=False, pnl=pnl)
            try:
                from utils.platform_signal import report_position as _rpos
                _rpos(TRADING_USER_ID, code, "SHORT", 0, price, is_real=False, account=self._account())
            except Exception:
                pass
            emoji = "🟩" if pnl >= 0 else "🟥"
            logger.info(
                f"[DayTrader] {emoji} 反沖回補 {code}  {shares}股 @{price:.2f}"
                f"  損益={pnl:+,.0f} TWD  原因={reason}"
            )
            try:
                from utils.telegram_notify import notify_sell
                notify_sell("反沖(空)", code, shares, price, pnl, reason)
            except Exception:
                pass
            return pnl

    # ── 影子帳戶（多資本層模擬） ──────────────────────────────────────────────

    def __create_shadow_long(self, code: str, price: float, analysis: dict):
        """對每個影子帳戶嘗試多方進場（需在 _lock 內呼叫）。"""
        for cap_key, acc in self._state.get("shadows", {}).items():
            sh = acc["holdings"]
            if code in sh or len(sh) >= DAY_MAX_POSITIONS:
                continue
            budget = min(acc["initial"] * DAY_PER_TRADE_PCT, acc["cash"], _day_room(acc))
            shares = int(budget // (price * 1000)) * 1000
            if shares <= 0:
                continue
            cost  = shares * price
            fee   = max(_MIN_FEE, round(cost * _COMMISSION_RATE))
            total = cost + fee
            if total > acc["cash"]:
                continue
            acc["cash"] -= total
            acc["traded"] = acc.get("traded", 0.0) + cost
            sh[code] = {
                "shares":      shares,
                "entry_price": price,
                "entry_time":  self._now_tw().strftime("%H:%M"),
                "entry_ts":    time.time(),
                "cost":        total,
                "stop_loss":   round(price * (1 + _fetch_user_config()["stop_loss_pct"]), 2),
                "take_profit": round(price * (1 + _fetch_user_config()["take_profit_pct"]), 2),
            }
            cap = acc["initial"]
            logger.info(
                f"[Shadow-{cap//10000}萬] 🔵 買入 {code}  {shares}股 @{price:.2f}"
                f"  現金={acc['cash']:,.0f}"
            )
            self._report_shadow(acc, code, "BUY", shares, price, "當沖買入")

    def __create_shadow_short(self, code: str, price: float, analysis: dict):
        """對每個影子帳戶嘗試空方進場（需在 _lock 內呼叫）。"""
        if _short_restricted(code, price):
            return                                  # 限空令：實盤做不到的空單，影子帳戶也不做
        for cap_key, acc in self._state.get("shadows", {}).items():
            sh = acc["holdings"]
            short_key = f"SHORT_{code}"
            if short_key in sh or len(sh) >= DAY_MAX_POSITIONS:
                continue
            budget   = min(acc["initial"] * DAY_PER_TRADE_PCT, acc["cash"], _day_room(acc))
            shares   = int(budget // (price * 1000)) * 1000
            if shares <= 0:
                continue
            sell_val = shares * price
            sell_fee = max(_MIN_FEE, round(sell_val * _COMMISSION_RATE))
            stt      = round(sell_val * _STT_RATE)
            acc["traded"] = acc.get("traded", 0.0) + sell_val
            sh[short_key] = {
                "code":        code,
                "direction":   "short",
                "shares":      shares,
                "entry_price": price,
                "entry_time":  self._now_tw().strftime("%H:%M"),
                "entry_ts":    time.time(),
                "proceeds":    sell_val - sell_fee - stt,
                "stop_loss":   round(price * (1 + abs(_fetch_user_config()["stop_loss_pct"])), 2),
                "take_profit": round(price * (1 - abs(_fetch_user_config()["take_profit_pct"])), 2),
            }
            cap = acc["initial"]
            logger.info(
                f"[Shadow-{cap//10000}萬] 🔴 反沖空頭 {code}  {shares}股 @{price:.2f}"
                f"  現金={acc['cash']:,.0f}"
            )
            self._report_shadow(acc, code, "SHORT", shares, price, "反沖賣出")

    def _shadow_sell_acc(self, acc: dict, code: str, price: float, reason: str) -> float:
        """單一影子帳戶多方出場（需在 _lock 內呼叫）。"""
        sh = acc["holdings"]
        if code not in sh:
            return 0.0
        h        = sh.pop(code)
        shares   = h["shares"]
        proceeds = shares * price
        sell_fee = max(_MIN_FEE, round(proceeds * _COMMISSION_RATE))
        stt      = round(proceeds * _STT_RATE)
        net      = proceeds - sell_fee - stt
        pnl      = net - h["cost"]
        acc["cash"] += net
        acc["pnl"]  += pnl
        cap = acc["initial"]
        logger.info(
            f"[Shadow-{cap//10000}萬] {'🟩' if pnl>=0 else '🟥'} 賣出 {code}"
            f"  {shares}股 @{price:.2f}  損益={pnl:+,.0f}  原因={reason}"
        )
        self._report_shadow(acc, code, "SELL", shares, price, reason, pnl)
        return pnl

    def _shadow_cover_acc(self, acc: dict, code: str, price: float, reason: str) -> float:
        """單一影子帳戶空方平倉（需在 _lock 內呼叫）。"""
        sh = acc["holdings"]
        short_key = f"SHORT_{code}"
        if short_key not in sh:
            return 0.0
        h       = sh.pop(short_key)
        shares  = h["shares"]
        buy_bk  = shares * price
        buy_fee = max(_MIN_FEE, round(buy_bk * _COMMISSION_RATE))
        pnl     = h["proceeds"] - (buy_bk + buy_fee)
        acc["pnl"] += pnl
        cap = acc["initial"]
        logger.info(
            f"[Shadow-{cap//10000}萬] {'🟩' if pnl>=0 else '🟥'} 反沖回補 {code}"
            f"  {shares}股 @{price:.2f}  損益={pnl:+,.0f}  原因={reason}"
        )
        self._report_shadow(acc, code, "COVER", shares, price, reason, pnl)
        return pnl

    def _shadow_sell(self, code: str, price: float, reason: str):
        with self._lock:
            for acc in self._state.get("shadows", {}).values():
                self._shadow_sell_acc(acc, code, price, reason)

    def _shadow_cover(self, code: str, price: float, reason: str):
        with self._lock:
            for acc in self._state.get("shadows", {}).values():
                self._shadow_cover_acc(acc, code, price, reason)

    def _check_shadow_holdings(self):
        """影子帳戶持倉監控（同等 SL/TP/時間衰退邏輯）。每個代碼只抓一次行情。"""
        shadows = self._state.get("shadows", {})
        if not shadows:
            return

        force_close = self._is_force_close_time()

        # 收集所有影子帳戶持有的唯一代碼
        long_codes:  set[str] = set()
        short_codes: set[str] = set()
        for acc in shadows.values():
            for key in acc["holdings"]:
                if key.startswith("SHORT_"):
                    short_codes.add(key[6:])
                else:
                    long_codes.add(key)

        if not long_codes and not short_codes:
            return

        # 每個代碼只下載一次
        price_map: dict[str, float | None] = {}
        df_map:    dict[str, object]        = {}
        for code in long_codes | short_codes:
            df = self._bars(code)
            df_map[code]    = df
            price_map[code] = float(df["Close"].iloc[-1]) if df is not None and not df.empty else None

        # 多方持倉
        for code in long_codes:
            price = price_map.get(code)
            if price is None:
                continue
            # 移動停利（每帳戶各自更新 SL）
            with self._lock:
                for acc in shadows.values():
                    _h = acc["holdings"].get(code)
                    if _h:
                        pct2 = (price - _h["entry_price"]) / _h["entry_price"]
                        if pct2 >= DAY_TRAIL_ACTIVATE_PCT:
                            new_sl = round(price * (1 - DAY_TRAIL_DISTANCE_PCT), 2)
                            if new_sl > _h["stop_loss"]:
                                _h["stop_loss"] = new_sl
            # 各帳戶獨立判斷出場
            for cap_key, acc in shadows.items():
                h = acc["holdings"].get(code)
                if h is None:
                    continue
                entry = h["entry_price"]
                pct   = (price - entry) / entry
                with self._lock:
                    if force_close:
                        self._shadow_sell_acc(acc, code, price, "強制平倉 13:20")
                    elif price <= h["stop_loss"]:
                        self._shadow_sell_acc(acc, code, price, f"停損 {h['stop_loss']:.2f}")
                    elif price >= h["take_profit"]:
                        self._shadow_sell_acc(acc, code, price, f"停利 {h['take_profit']:.2f}")
                    elif h.get("entry_ts") and (time.time() - h["entry_ts"]) >= DAY_TIME_DECAY_MIN * 60:
                        if abs(pct) < DAY_TIME_DECAY_BAND:
                            self._shadow_sell_acc(acc, code, price, f"時間衰退 {DAY_TIME_DECAY_MIN}分鐘")

        # 空方持倉
        for code in short_codes:
            price = price_map.get(code)
            if price is None:
                continue
            for cap_key, acc in shadows.items():
                short_key = f"SHORT_{code}"
                h = acc["holdings"].get(short_key)
                if h is None:
                    continue
                entry_ts = h.get("entry_ts")
                pct = (h["entry_price"] - price) / h["entry_price"]
                with self._lock:
                    if force_close:
                        self._shadow_cover_acc(acc, code, price, "強制平倉 13:20")
                    elif price >= h["stop_loss"]:
                        self._shadow_cover_acc(acc, code, price, f"停損 {h['stop_loss']:.2f}")
                    elif price <= h["take_profit"]:
                        self._shadow_cover_acc(acc, code, price, f"停利 {h['take_profit']:.2f}")
                    elif DAY_SHORT_TIME_DECAY and entry_ts and (time.time() - entry_ts) >= DAY_TIME_DECAY_MIN * 60:
                        if abs(pct) < DAY_TIME_DECAY_BAND:
                            self._shadow_cover_acc(acc, code, price, f"時間衰退 {DAY_TIME_DECAY_MIN}分鐘")

    def _paper_sell(self, code: str, price: float, reason: str) -> float:
        with self._lock:
            return self.__paper_sell(code, price, reason)

    def __paper_sell(self, code: str, price: float, reason: str) -> float:
        holdings = self._state["holdings"]
        if code not in holdings:
            return 0.0
        # 已有進行中的賣單（避免重複下單）
        if any(o["code"] == code and o["side"] == "SELL" for o in self._pending_sell_orders.values()):
            return 0.0

        h = holdings[code]

        # 真實下單路徑：只有真實買入的持倉（is_real=True）才走真實賣出，
        # 避免對紙上持倉下真實委託而出現「集保庫存不足」錯誤。
        if self.real and self._place_order_fn is not None and h.get("is_real"):
            shares = h["shares"]
            q = self._live_quote(code)
            price = q["bid"] or q["last"] or price     # 以富邦即時價委託（yfinance 價只當備援）
            order_no = self._place_order_fn(code, "SELL", shares, price)
            if not order_no:
                logger.warning(f"[DayTrader] ❌ {code} 真實賣單送出失敗，保留持倉等下次重試")
                try:
                    from utils.telegram_notify import send
                    send(f"❌ <b>真實賣單失敗</b> {code}\n原因={reason}\n持倉已保留，下次觸發再試",
                         key=f"sell_fail:{code}", cooldown=60)
                except Exception:
                    pass
                return 0.0  # 保留持倉，不做紙上結算
            else:
                # 從 holdings 移除（防止 fast monitor 觸發重複賣單），記錄 pending
                holdings.pop(code)
                self._pending_sell_orders[order_no] = {
                    "side": "SELL", "code": code, "shares": shares, "price": price,
                    "cost": h["cost"], "reason": reason, "placed_at": time.time(),
                    "retries": 0,
                    "entry_price": h["entry_price"],
                    "entry_ts":    h.get("entry_ts"),
                }
                logger.info(
                    f"[DayTrader] ⏳ 真實賣單送出 {code} {shares}股 @{price:.2f}"
                    f"  原因={reason}  單號={order_no}"
                )
                return 0.0   # 損益等成交後計算

        h       = holdings.pop(code)
        shares  = h["shares"]
        cost    = h["cost"]
        proceeds = shares * price
        sell_fee = max(_MIN_FEE, round(proceeds * _COMMISSION_RATE))
        stt      = round(proceeds * _STT_RATE)
        net_proceeds = proceeds - sell_fee - stt
        pnl     = net_proceeds - cost
        self._state["cash"]      += net_proceeds
        self._state["daily_pnl"] += pnl
        self._log_trade(code, "SELL", shares, price, reason, {}, is_real=False, pnl=pnl)
        try:
            from utils.platform_signal import report_position as _rpos
            _rpos(TRADING_USER_ID, code, "LONG", 0, price, is_real=False, account=self._account())
        except Exception:
            pass
        emoji = "🟩" if pnl >= 0 else "🟥"
        logger.info(
            f"[DayTrader] {emoji} 賣出 {code}  {shares}股 @{price:.2f}"
            f"  手續費={sell_fee+stt:,.0f}  損益={pnl:+,.0f} TWD  原因={reason}"
        )
        try:
            from utils.telegram_notify import notify_sell
            notify_sell("當沖", code, shares, price, pnl, reason)
        except Exception:
            pass
        return pnl

    def _log_trade(self, code: str, side: str, shares: int,
                   price: float, reason: str, analysis: dict,
                   predicted_gain: float | None = None,
                   is_real: bool = False, pnl: float = 0.0,
                   order_no: str = ""):
        entry = {
            "time":            self._now_tw().strftime("%H:%M"),
            "code":            code,
            "side":            side,
            "shares":          shares,
            "price":           price,
            "reason":          reason,
            "is_real":         is_real,
            "pnl":             round(pnl, 0),
            "score":           analysis.get("score"),
            "delta":           analysis.get("vol_delta_signal"),
            "pattern":         analysis.get("pattern"),
            "predicted_gain":  round(predicted_gain * 100, 3) if predicted_gain is not None else None,
        }
        self._state["trade_log"].append(entry)
        try:
            from utils.platform_signal import report_trade as _report
            _report(
                user_id=TRADING_USER_ID,
                code=code,
                action=side,
                shares=shares,
                price=price,
                pnl=pnl,
                reason=reason,
                order_no=order_no,
                is_real=is_real,
                account=self._account(is_real),
            )
        except Exception:
            pass

    # ── 真實委託確認 ──────────────────────────────────────────────────────────

    @staticmethod
    def _alert(msg: str, key: str, cooldown: int = 300):
        """真實下單異常一律 Telegram 告警（失敗不影響主流程）。"""
        try:
            from utils.telegram_notify import send
            send(msg, key=key, cooldown=cooldown)
        except Exception:
            pass

    def _cancel(self, o: dict, order_no: str) -> bool:
        """送取消並回傳是否確定送出。失敗時告警；呼叫端不得當作已取消（避免重複下單 / 退款後留下真實持倉）。"""
        if not self._cancel_order_fn:
            return True
        try:
            ok = self._cancel_order_fn(o["code"], order_no)
        except Exception as e:
            logger.warning(f"[DayTrader] 取消委託例外 {o['code']} {order_no}: {e}")
            ok = False
        if ok is False:
            self._alert(f"⚠️ <b>取消委託失敗</b> {o['code']} 單號={order_no}\n"
                        f"原委託可能仍在掛單，系統暫不重下也不退款，下一輪再試取消",
                        key=f"cancel_fail:{order_no}", cooldown=120)
            return False
        return True

    def _requeue_real_holding(self, o: dict, shares: int | None = None, cost: float | None = None):
        """賣單沒賣掉：把真實持倉放回 holdings 並標記 force_exit，下一輪立即再賣（需在 _lock 內呼叫）。"""
        if o["code"] in self._state["holdings"]:
            return
        ep = o.get("entry_price", o["price"])
        cfg = _fetch_user_config()
        self._state["holdings"][o["code"]] = {
            "shares": shares if shares is not None else o["shares"],
            "entry_price": ep,
            "entry_time": "??:??",
            "entry_ts":   o.get("entry_ts", time.time()),
            "is_real": True,
            "cost": cost if cost is not None else o["cost"],
            "stop_loss":   round(ep * (1 + cfg["stop_loss_pct"]), 2),
            "take_profit": round(ep * (1 + cfg["take_profit_pct"]), 2),
            "force_exit": o.get("reason", "重試賣出"),
        }

    def _confirm_pending_orders(self):
        """
        查詢 pending 買/賣單是否成交（每 run_cycle 呼叫一次，在鎖外執行 API）。
        成交 → 更新 holdings/cash/pnl；超時 60s → 取消重試（賣單最多 1 次）；
        超時 120s 仍未成交 → 賣單紙上強制結算（確保 T+0）。
        """
        if not self._check_filled_fn:
            return

        # ── 買單確認 ──────────────────────────────────────────────────────────
        buy_done = []
        for order_no, o in list(self._pending_buy_orders.items()):
            filled, fill_price = self._check_filled_fn(o["code"], order_no)
            if filled == -2:
                continue      # 查詢失敗：狀態不明，這輪不動作
            if filled > 0:
                # 以實際成交價建倉；fill_price=0 代表 SDK 未回報，退守委託價
                price = fill_price if fill_price > 0 else o["price"]
                if fill_price > 0 and abs(fill_price - o["price"]) > 0.01:
                    logger.info(
                        f"[DayTrader] 📋 買入滑價 {o['code']}  委託={o['price']:.2f} → 成交={fill_price:.2f}"
                        f"  差={fill_price - o['price']:+.2f}"
                    )
                cost  = filled * price
                fee   = max(_MIN_FEE, round(cost * _COMMISSION_RATE))
                total = cost + fee
                # 若實際金額 < 預扣，退還差額
                refund = o["reserved_cash"] - total
                with self._lock:
                    if refund > 0:
                        self._state["cash"] += refund
                    # 當日額度以實際成交額計（部分成交時退回未成交部分）
                    self._state["traded"] = self._state.get("traded", 0.0) - o.get("reserved_traded", cost) + cost
                    self._state["holdings"][o["code"]] = {
                        "shares":         filled,
                        "entry_price":    price,
                        "entry_time":     self._now_tw().strftime("%H:%M"),
                        "entry_ts":       time.time(),
                        "is_real":        True,
                        "cost":           total,
                        "stop_loss":      round(price * (1 + _fetch_user_config()["stop_loss_pct"]), 2),
                        "take_profit":    round(price * (1 + _fetch_user_config()["take_profit_pct"]), 2),
                        "predicted_gain": round(o["predicted_gain"] * 100, 3) if o.get("predicted_gain") else None,
                    }
                    self._log_trade(o["code"], "BUY", filled, price, "當沖買入(真實)", o.get("analysis") or {}, o.get("predicted_gain"), is_real=True, order_no=order_no)
                try:
                    from utils.platform_signal import report_position as _rpos
                    _rpos(TRADING_USER_ID, o["code"], "LONG", filled, price, is_real=True, account="real")
                except Exception:
                    pass
                logger.info(f"[DayTrader] ✅ 買入確認 {o['code']} {filled}股 @{price:.2f}")
                try:
                    from utils.telegram_notify import notify_buy
                    gain_str = f"model={o['predicted_gain']*100:.2f}%" if o.get("predicted_gain") else ""
                    score_str = o.get("analysis", {}).get("score", "")
                    notify_buy("當沖(真實)", o["code"], filled, price,
                               f"score={score_str} {gain_str}".strip())
                except Exception:
                    pass
                if filled < o["shares"]:
                    # 部分成交：取消剩餘委託，避免之後成交卻沒被追蹤
                    if not o.get("cancel_sent"):
                        self._cancel(o, order_no)
                    logger.warning(f"[DayTrader] ⚠️ 買單部分成交 {o['code']} {filled}/{o['shares']}股，已取消剩餘委託")
                    self._alert(f"⚠️ <b>當沖買單部分成交</b> {o['code']}  {filled}/{o['shares']}股\n"
                                f"剩餘委託已送取消，請確認券商庫存", key=f"buy_partial:{order_no}")
                self._start_fast_monitor()
                buy_done.append(order_no)
            elif filled == -1:
                # 被拒：退還預扣資金，Telegram 告警
                with self._lock:
                    self._state["cash"] += o["reserved_cash"]
                    self._state["traded"] = self._state.get("traded", 0.0) - o.get("reserved_traded", 0.0)
                logger.warning(f"[DayTrader] ❌ 買單被拒 {o['code']} {order_no}，已退款")
                try:
                    from utils.telegram_notify import send
                    send(f"❌ <b>當沖買入失敗</b> {o['code']}  委託價={o['price']:.2f}  單號={order_no}", key=f"buy_reject:{order_no}")
                except Exception:
                    pass
                buy_done.append(order_no)
            elif time.time() - o["placed_at"] > 120:
                # 2 分鐘無成交：先送取消，下一輪確認「取消前沒有成交」才退款
                # （取消與成交可能同時發生；直接退款會留下沒人盯的真實持倉）
                if not o.get("cancel_sent"):
                    if not self._cancel(o, order_no):
                        continue
                    o["cancel_sent"] = True
                    logger.warning(f"[DayTrader] ⏰ 買單超時，已送取消 {o['code']} {order_no}，下一輪確認")
                    continue
                again, _ = self._check_filled_fn(o["code"], order_no)
                if again != 0:
                    continue   # 取消前已成交 / 被拒 / 查詢失敗 → 下一輪正常路徑處理
                with self._lock:
                    self._state["cash"] += o["reserved_cash"]
                    self._state["traded"] = self._state.get("traded", 0.0) - o.get("reserved_traded", 0.0)
                logger.warning(f"[DayTrader] ⏰ 買單超時取消完成 {o['code']} {order_no}，已退款")
                buy_done.append(order_no)
        for no in buy_done:
            del self._pending_buy_orders[no]

        # ── 賣單確認 ──────────────────────────────────────────────────────────
        # o["booked"]：這張委託已入帳的股數（_check_filled 回傳的是累計成交）。
        # 部分成交時委託留在 pending 繼續追蹤，直到確定剩餘部分已取消才把剩餘股數放回持倉重賣；
        # 取消失敗就一直留著追蹤，避免剩餘股數脫離監控、也避免重賣造成多賣。
        sell_done = []
        for order_no, o in list(self._pending_sell_orders.items()):
            filled, fill_price = self._check_filled_fn(o["code"], order_no)
            if filled == -2:
                continue      # 查詢失敗：狀態不明，這輪不動作
            booked = o.get("booked", 0)
            if filled > booked:
                new_sh = filled - booked
                price = fill_price if fill_price > 0 else o["price"]
                if fill_price > 0 and abs(fill_price - o["price"]) > 0.01:
                    logger.info(
                        f"[DayTrader] 📋 賣出滑價 {o['code']}  委託={o['price']:.2f} → 成交={fill_price:.2f}"
                        f"  差={fill_price - o['price']:+.2f}"
                    )
                proceeds = new_sh * price
                fee  = max(_MIN_FEE, round(proceeds * _COMMISSION_RATE))
                stt  = round(proceeds * _STT_RATE)
                net  = proceeds - fee - stt
                cost_part = o["cost"] * new_sh / o["shares"]
                pnl  = net - cost_part
                remaining = max(o["shares"] - filled, 0)
                with self._lock:
                    self._state["cash"]      += net
                    self._state["daily_pnl"] += pnl
                    self._log_trade(o["code"], "SELL", new_sh, price, o["reason"], {}, is_real=True, pnl=pnl, order_no=order_no)
                o["booked"] = filled
                try:
                    from utils.platform_signal import report_position as _rpos
                    _rpos(TRADING_USER_ID, o["code"], "LONG", remaining, o.get("entry_price", price),
                          is_real=True, account="real")
                except Exception:
                    pass
                emoji = "🟩" if pnl >= 0 else "🟥"
                slip_str = (f"  滑價={fill_price - o['price']:+.2f}" if fill_price > 0 and abs(fill_price - o["price"]) > 0.01 else "")
                logger.info(
                    f"[DayTrader] {emoji} 賣出確認 {o['code']} {new_sh}股 @{price:.2f}{slip_str}"
                    f"  手續費={fee+stt:,.0f}  損益={pnl:+,.0f} TWD"
                )
                try:
                    from utils.telegram_notify import notify_sell
                    notify_sell("當沖(真實)", o["code"], new_sh, price, pnl, f"{o['reason']}{slip_str}")
                except Exception:
                    pass
                if not remaining:
                    sell_done.append(order_no)
                    continue
                # 部分成交：先送取消剩餘，下一輪確認沒有再成交才把剩餘股數放回持倉重賣
                if not o.get("cancel_sent") and self._cancel(o, order_no):
                    o["cancel_sent"] = True
                logger.warning(f"[DayTrader] ⚠️ 賣單部分成交 {o['code']} {filled}/{o['shares']}股，剩餘 {remaining} 股"
                               f"{'已送取消，下一輪確認後重賣' if o.get('cancel_sent') else '取消失敗，原委託持續追蹤'}")
                self._alert(f"⚠️ <b>當沖賣單部分成交</b> {o['code']}  {filled}/{o['shares']}股\n"
                            + (f"剩餘 {remaining} 股已送取消，確認後會重新賣出" if o.get("cancel_sent")
                               else f"剩餘 {remaining} 股取消失敗，原委託仍掛著，系統持續追蹤並重試取消"),
                            key=f"sell_partial:{order_no}")
                continue
            if booked > 0:
                # 已部分成交、這輪沒有新成交：確定取消後才把剩餘股數放回持倉重賣
                remaining = o["shares"] - booked
                if not o.get("cancel_sent"):
                    if self._cancel(o, order_no):
                        o["cancel_sent"] = True
                    continue
                with self._lock:
                    self._requeue_real_holding(o, shares=remaining, cost=o["cost"] * remaining / o["shares"])
                logger.warning(f"[DayTrader] 🔁 {o['code']} 剩餘 {remaining} 股取消完成，放回持倉重賣")
                sell_done.append(order_no)
                continue
            elif filled == -1:
                logger.warning(f"[DayTrader] ❌ 賣單被拒 {o['code']} {order_no}，重試")
                try:
                    from utils.telegram_notify import send
                    send(f"❌ <b>當沖賣出失敗</b> {o['code']}  委託價={o['price']:.2f}  重試中", key=f"sell_reject:{order_no}")
                except Exception:
                    pass
                sell_done.append(order_no)
                # 放回 holdings 並標記 force_exit，下一輪立即再賣
                with self._lock:
                    self._requeue_real_holding(o)
            elif time.time() - o["placed_at"] > 60:
                # 60 秒未成交：先送取消，下一輪確認「取消前沒有成交」才重下
                # （若原單其實已成交還重下，會變成多賣一次＝真實放空）
                if not o.get("cancel_sent"):
                    if not self._cancel(o, order_no):
                        continue
                    o["cancel_sent"] = True
                    logger.warning(f"[DayTrader] ⏰ 賣單超時，已送取消 {o['code']} {order_no}，下一輪確認")
                    continue
                # 動作前再查一次成交，降低查詢失敗被當成「未成交」的機率
                again, _ = self._check_filled_fn(o["code"], order_no)
                if again != 0:
                    continue   # 已成交或被拒 → 交給下一輪的正常路徑處理
                new_no = None
                if o.get("retries", 0) == 0 and self._place_order_fn:
                    q = self._live_quote(o["code"])
                    new_price = q["bid"] or q["last"]
                    if not new_price:
                        df = _fetch_intraday(o["code"])
                        new_price = float(df["Close"].iloc[-1]) if df is not None and not df.empty else o["price"]
                    new_no = self._place_order_fn(o["code"], "SELL", o["shares"], new_price)
                    if new_no:
                        self._pending_sell_orders[new_no] = dict(
                            o, price=new_price, placed_at=time.time(), retries=1, cancel_sent=False)
                        logger.warning(f"[DayTrader] ⚠️ 賣單超時重試 {o['code']} @{new_price:.2f} 新單號={new_no}")
                if not new_no:
                    # 真實股票還在庫存：不做紙上結算（會讓帳面與券商不一致），放回持倉續賣並告警
                    with self._lock:
                        self._requeue_real_holding(o)
                    logger.error(f"[DayTrader] ❌ {o['code']} 賣單未成交（已重試 {o.get('retries', 0)} 次），持倉保留續賣")
                    self._alert(f"🚨 <b>當沖賣單未成交</b> {o['code']}  {o['shares']}股\n"
                                f"原因={o['reason']}  已重試 {o.get('retries', 0)} 次\n"
                                f"持倉已保留並持續嘗試賣出，請確認券商庫存，必要時手動處理",
                                key=f"sell_stuck:{o['code']}", cooldown=120)
                sell_done.append(order_no)
        for no in sell_done:
            del self._pending_sell_orders[no]

        self._confirm_short_orders()

    def _confirm_short_orders(self):
        """真實反沖：確認先賣（進場）與買回（回補）委託。回補沒成交就一直重下，直到買回為止。"""
        cfg = _fetch_user_config()
        # ── 先賣進場 ─────────────────────────────────────────────────────────
        done = []
        for order_no, o in list(self._pending_short_orders.items()):
            filled, fill_price = self._check_filled_fn(o["code"], order_no)
            if filled == -2:
                continue      # 查詢失敗：狀態不明，這輪不動作
            if filled > 0:
                price = fill_price if fill_price > 0 else o["price"]
                value = filled * price
                fee   = max(_MIN_FEE, round(value * _COMMISSION_RATE))
                stt   = round(value * _STT_RATE)
                reserved = o["reserved"] * filled / o["shares"]
                with self._lock:
                    self._state["cash"]  += o["reserved"] - reserved            # 未成交部分退回
                    self._state["traded"] += value - o["reserved"]               # 以實際成交額計
                    self._state["holdings"][f"SHORT_{o['code']}"] = {
                        "code": o["code"], "direction": "short", "shares": filled,
                        "entry_price": price, "entry_time": self._now_tw().strftime("%H:%M"),
                        "entry_ts": time.time(), "is_real": True,
                        "proceeds": value - fee - stt, "reserved": reserved,
                        "stop_loss":   round(price * (1 + abs(cfg["stop_loss_pct"])), 2),
                        "take_profit": round(price * (1 - abs(cfg["take_profit_pct"])), 2),
                    }
                    self._log_trade(o["code"], "SHORT", filled, price, "反沖賣出(真實)",
                                    o.get("analysis") or {}, is_real=True, order_no=order_no)
                try:
                    from utils.platform_signal import report_position as _rpos
                    _rpos(TRADING_USER_ID, o["code"], "SHORT", filled, price, is_real=True, account="real")
                except Exception:
                    pass
                logger.info(f"[DayTrader-真實] ✅ 反沖先賣成交 {o['code']} {filled}股 @{price:.2f}")
                try:
                    from utils.telegram_notify import notify_buy
                    notify_buy("反沖(真實)", o["code"], filled, price,
                               f"score={(o.get('analysis') or {}).get('score', '')} 先賣成交")
                except Exception:
                    pass
                if filled < o["shares"] and not o.get("cancel_sent"):
                    self._cancel(o, order_no)
                    self._alert(f"⚠️ <b>反沖先賣部分成交</b> {o['code']} {filled}/{o['shares']}股\n"
                                f"剩餘委託已送取消", key=f"short_partial:{order_no}")
                self._start_fast_monitor()
                done.append(order_no)
            elif filled == -1:
                with self._lock:
                    self._state["cash"]  += o["reserved"]
                    self._state["traded"] = self._state.get("traded", 0.0) - o["reserved"]
                logger.warning(f"[DayTrader-真實] ❌ 反沖先賣被拒 {o['code']} {order_no}，已退回額度")
                self._alert(f"❌ <b>反沖先賣被拒</b> {o['code']} 委託價={o['price']:.2f}\n"
                            f"可能不在可先賣名單或額度不足，請查看富邦委託回報",
                            key=f"short_reject:{order_no}")
                done.append(order_no)
            elif time.time() - o["placed_at"] > 120:
                if not o.get("cancel_sent"):
                    if not self._cancel(o, order_no):
                        continue
                    o["cancel_sent"] = True
                    continue
                again, _ = self._check_filled_fn(o["code"], order_no)
                if again != 0:
                    continue
                with self._lock:
                    self._state["cash"]  += o["reserved"]
                    self._state["traded"] = self._state.get("traded", 0.0) - o["reserved"]
                logger.warning(f"[DayTrader-真實] ⏰ 反沖先賣超時取消 {o['code']} {order_no}，已退回額度")
                done.append(order_no)
        for no in done:
            del self._pending_short_orders[no]

        # ── 買回回補 ─────────────────────────────────────────────────────────
        done = []
        for order_no, o in list(self._pending_cover_orders.items()):
            filled, fill_price = self._check_filled_fn(o["code"], order_no)
            if filled == -2:
                continue      # 查詢失敗：狀態不明，這輪不動作
            if filled > 0:
                price = fill_price if fill_price > 0 else o["price"]
                buy_back = filled * price
                fee  = max(_MIN_FEE, round(buy_back * _COMMISSION_RATE))
                part = filled / o["shares"]
                pnl  = o["proceeds"] * part - (buy_back + fee)
                remaining = max(o["shares"] - filled, 0)
                requeue = bool(remaining) and (o.get("cancel_sent") or self._cancel(o, order_no))
                with self._lock:
                    self._state["cash"]      += o.get("reserved", 0.0) * part + pnl
                    self._state["daily_pnl"] += pnl
                    self._state.setdefault("short_cooldown", {})[o["code"]] = time.time()
                    self._log_trade(o["code"], "COVER", filled, price, o["reason"], {},
                                    is_real=True, pnl=pnl, order_no=order_no)
                    if requeue:
                        self._requeue_real_short(o, shares=remaining)
                if remaining:
                    self._alert(f"⚠️ <b>反沖回補部分成交</b> {o['code']} {filled}/{o['shares']}股\n"
                                f"剩餘 {remaining} 股繼續買回", key=f"cover_partial:{order_no}")
                try:
                    from utils.platform_signal import report_position as _rpos
                    _rpos(TRADING_USER_ID, o["code"], "SHORT", remaining, o["entry_price"],
                          is_real=True, account="real")
                except Exception:
                    pass
                logger.info(f"[DayTrader-真實] {'🟩' if pnl >= 0 else '🟥'} 反沖回補成交 {o['code']}"
                            f" {filled}股 @{price:.2f}  損益={pnl:+,.0f}  原因={o['reason']}")
                try:
                    from utils.telegram_notify import notify_sell
                    notify_sell("反沖(真實)", o["code"], filled, price, pnl, o["reason"])
                except Exception:
                    pass
                done.append(order_no)
            elif filled == -1:
                with self._lock:
                    self._requeue_real_short(o)
                self._alert(f"🚨 <b>反沖回補被拒</b> {o['code']} {o['shares']}股\n"
                            f"系統會立即重下；若持續失敗請手動買回", key=f"cover_reject:{order_no}", cooldown=60)
                done.append(order_no)
            elif time.time() - o["placed_at"] > _COVER_TIMEOUT:
                if not o.get("cancel_sent"):
                    if not self._cancel(o, order_no):
                        continue
                    o["cancel_sent"] = True
                    continue
                again, _ = self._check_filled_fn(o["code"], order_no)
                if again != 0:
                    continue        # 取消前已成交或被拒 → 下一輪正常路徑處理
                with self._lock:
                    self._requeue_real_short(o)
                if int(o.get("cover_retries", 0)) >= 1:
                    self._alert(f"🚨 <b>反沖回補未成交</b> {o['code']} {o['shares']}股\n"
                                f"已重試 {int(o.get('cover_retries', 0)) + 1} 次，持續加價買回中",
                                key=f"cover_stuck:{o['code']}", cooldown=120)
                done.append(order_no)
        for no in done:
            del self._pending_cover_orders[no]

        now = self._now_tw()
        if (now.hour, now.minute) >= (13, 25):
            open_shorts = [h["code"] for h in self._state["holdings"].values()
                           if h.get("direction") == "short" and h.get("is_real")]
            open_shorts += [o["code"] for o in self._pending_cover_orders.values()]
            if open_shorts:
                self._alert(f"🚨🚨 <b>13:25 仍有未買回的先賣部位</b>：{', '.join(sorted(set(open_shorts)))}\n"
                            f"請立即手動回補，避免違約交割", key="short_eod", cooldown=120)

    # ── 當沖資格查詢 ─────────────────────────────────────────────────────────

    def _check_daytrade_eligible(self, code: str) -> bool:
        """
        查詢富邦 daytrade_and_stock_info，確認該股今日是否可現股當沖。
        結果每日快取，API 失敗時 fallback=True（不擋單，避免誤殺）。
        第一版先記錄完整 status / quota，讓 log 幫我們確認值域。
        """
        if not self._daytrade_info_fn:
            return True  # 未注入時不擋

        today = self._now_tw().strftime("%Y-%m-%d")
        cached = self._daytrade_cache.get(code)
        if cached and cached.get("date") == today:
            return cached["eligible"]

        try:
            result = self._daytrade_info_fn(code)
            if not result.is_success or not result.data:
                logger.warning(f"[DayTrader] 當沖資格查詢失敗 {code}，預設允許")
                return True

            d = result.data
            status  = getattr(d, "status",                  None)
            orig_q  = getattr(d, "daytrade_orig_quota",     None)
            trade_q = getattr(d, "daytrade_tradable_quota", None)
            pre_s   = getattr(d, "precollect_single",       None)
            pre_a   = getattr(d, "precollect_accumulate",   None)

            # 記錄完整回傳，供第一次觀察值域用
            logger.info(
                f"[DayTrader] 當沖資格 {code}"
                f"  status={status}  orig_quota={orig_q}  tradable_quota={trade_q}"
                f"  precollect_single={pre_s}  precollect_accumulate={pre_a}"
            )

            # status=0 通常代表「不可當沖」；其他值或 None 先放行
            # 待觀察真實值後再設精確門檻
            eligible = (status != 0)

            self._daytrade_cache[code] = {"date": today, "eligible": eligible,
                                          "status": status, "quota": trade_q}
            if not eligible:
                logger.info(f"[DayTrader] ⛔ {code} status={status} 不可現股當沖，跳過")
            return eligible

        except Exception as e:
            logger.warning(f"[DayTrader] 當沖資格查詢例外 {code}: {e}，預設允許")
            return True

    # ── 富邦庫存同步 ──────────────────────────────────────────────────────────

    def _sync_day_holdings_from_fubon(self):
        """
        每個 run_cycle 呼叫：用富邦 inventories + unrealized_gains 校正
        DayTrader 的 is_real 持倉數量與成本價，確保 Telegram 數字跟 App 一致。
        只同步 is_real=True 的持倉，不碰 paper 持倉，也不新增隔日沖部位。
        """
        if not self._inventories_fn:
            return
        try:
            inv = self._inventories_fn()
            if not inv.is_success or inv.data is None:
                return

            # 富邦庫存：code -> qty
            fubon_qty: dict[str, int] = {}
            for item in inv.data:
                code = str(getattr(item, "stock_no", None) or "").strip()
                odd  = getattr(item, "odd", None)
                qty  = int((getattr(odd, "today_qty", 0) if odd else 0)
                           or getattr(item, "today_qty", 0) or getattr(item, "tradable_qty", 0) or 0)
                if code and qty > 0:
                    fubon_qty[code] = qty

            # 富邦成本價：code -> cost_price
            cost_map: dict[str, float] = {}
            if self._unrealized_fn:
                try:
                    unreal = self._unrealized_fn()
                    if unreal.is_success and unreal.data:
                        for u in unreal.data:
                            c  = str(getattr(u, "stock_no", "") or "").strip()
                            cp = float(getattr(u, "cost_price", 0) or 0)
                            if c and cp > 0:
                                cost_map[c] = cp
                except Exception:
                    pass

            with self._lock:
                holdings = self._state["holdings"]
                for code in list(holdings):
                    h = holdings[code]
                    if not h.get("is_real") or h.get("direction") == "short":
                        continue   # 先賣部位不會出現在現股庫存，不能拿庫存校正

                    # 富邦已無庫存 → 移除假持倉（可能已被其他路徑成交）
                    if code not in fubon_qty:
                        # 成交後庫存可能延遲出現：建倉 3 分鐘內不刪，之後連續 2 次查不到才刪
                        if time.time() - h.get("entry_ts", 0) < 180:
                            continue
                        h["inv_miss"] = h.get("inv_miss", 0) + 1
                        if h["inv_miss"] < 2:
                            continue
                        logger.warning(f"[DayTrader] ⚠️ 移除假持倉 {code}（富邦庫存連續 2 次為 0）")
                        self._alert(f"⚠️ <b>當沖持倉已移除</b> {code}\n富邦庫存連續 2 次查無此股，"
                                    f"本地持倉已清除（停損停利不再監控）", key=f"inv_gone:{code}")
                        del holdings[code]
                        continue
                    h.pop("inv_miss", None)

                    # 數量不符 → 以富邦為準
                    if h["shares"] != fubon_qty[code]:
                        logger.info(
                            f"[DayTrader] 📋 數量修正 {code}"
                            f"  本地={h['shares']} → 富邦={fubon_qty[code]}"
                        )
                        h["shares"] = fubon_qty[code]

                    # 成本價不符 → 以富邦為準，同步更新 SL/TP
                    if code in cost_map and abs(cost_map[code] - h["entry_price"]) > 0.05:
                        old_ep = h["entry_price"]
                        h["entry_price"] = cost_map[code]
                        h["stop_loss"]   = round(cost_map[code] * (1 + _fetch_user_config()["stop_loss_pct"]), 2)
                        h["take_profit"] = round(cost_map[code] * (1 + _fetch_user_config()["take_profit_pct"]), 2)
                        logger.info(
                            f"[DayTrader] 📋 成本修正 {code}"
                            f"  {old_ep:.2f} → {cost_map[code]:.2f}"
                            f"  SL={h['stop_loss']:.2f}  TP={h['take_profit']:.2f}"
                        )
        except Exception as e:
            logger.warning(f"[DayTrader] 富邦庫存同步失敗: {e}")

    # ── 持倉檢查 ─────────────────────────────────────────────────────────────

    def _update_trailing_stop(self, code: str, price: float) -> bool:
        """移動停利（必須在 _lock 內呼叫）。達 +1.5% 後以 1% trailing 上移 SL，SL 只升不降。"""
        h = self._state["holdings"].get(code)
        if h is None:
            return False
        entry = h["entry_price"]
        pct = (price - entry) / entry
        if pct < DAY_TRAIL_ACTIVATE_PCT:
            return False
        new_sl = round(price * (1 - DAY_TRAIL_DISTANCE_PCT), 2)
        if new_sl > h["stop_loss"]:
            old_sl = h["stop_loss"]
            h["stop_loss"] = new_sl
            logger.info(
                f"[DayTrader] 📈 移動停利 {code}  SL {old_sl:.2f} → {new_sl:.2f}"
                f"  現價 {price:.2f} ({pct:+.2%})"
            )
            return True
        return False

    def _check_holdings(self):
        if not self._state["holdings"]:
            return
        force_close = self._is_force_close_time()
        for key in list(self._state["holdings"]):
            h = self._state["holdings"].get(key)
            if h is None:
                continue

            # 空方持倉（key = "SHORT_{code}"）
            if h.get("direction") == "short":
                code = h["code"]
                df = self._bars(code)
                price = float(df["Close"].iloc[-1]) if df is not None and not df.empty else None
                if self.real:
                    price = self._px(code) or price     # 真實空單用富邦即時價
                if price is None:
                    continue
                entry_ts = h.get("entry_ts")
                pct = (h["entry_price"] - price) / h["entry_price"]  # 空方：跌=正收益

                if force_close:
                    self._paper_cover(code, price, "強制平倉 13:20")
                    continue
                if h.get("force_exit"):
                    self._paper_cover(code, price, str(h["force_exit"]))
                    continue
                if price >= h["stop_loss"]:
                    self._paper_cover(code, price, f"停損 {h['stop_loss']:.2f}")
                    continue
                if price <= h["take_profit"]:
                    self._paper_cover(code, price, f"停利 {h['take_profit']:.2f}")
                    continue
                if DAY_SHORT_TIME_DECAY and entry_ts and (time.time() - entry_ts) >= DAY_TIME_DECAY_MIN * 60:
                    if abs(pct) < DAY_TIME_DECAY_BAND:
                        self._paper_cover(code, price, f"時間衰退 {DAY_TIME_DECAY_MIN}分鐘橫盤")
                        continue
                # 理由消失：進場條件是 VWAP 下方；突破 VWAP 且已持倉 > 5 分鐘 → 出場
                if (DAY_VWAP_EXIT and df is not None and not df.empty
                        and entry_ts and (time.time() - entry_ts) > 300):
                    vwap_ser = _vwap(df)
                    vwap_val = float(vwap_ser.iloc[-1]) if not np.isnan(vwap_ser.iloc[-1]) else None
                    if vwap_val and price > vwap_val and pct > _fetch_user_config()["stop_loss_pct"]:
                        self._paper_cover(code, price, f"突破VWAP {vwap_val:.2f}")
                continue

            # 多方持倉（key = code）
            code = key
            df = self._bars(code)
            price = float(df["Close"].iloc[-1]) if df is not None and not df.empty else None
            if self.real:
                price = self._px(code) or price     # 真實持倉用富邦即時價判斷停損停利
            if price is None:
                continue

            # 移動停利（每分鐘更新一次 SL）
            with self._lock:
                self._update_trailing_stop(code, price)

            h = self._state["holdings"].get(code)
            if h is None:
                continue
            entry = h["entry_price"]
            pct   = (price - entry) / entry

            if force_close:
                self._paper_sell(code, price, "強制平倉 13:20")
                continue
            if h.get("force_exit"):
                self._paper_sell(code, price, str(h["force_exit"]))
                continue
            if price <= h["stop_loss"]:
                self._paper_sell(code, price, f"停損 {h['stop_loss']:.2f}")
                continue
            elif price >= h["take_profit"]:
                self._paper_sell(code, price, f"停利 {h['take_profit']:.2f}")
                continue

            # 時間衰退：持倉超過 N 分鐘仍橫盤 → 換股
            entry_ts = h.get("entry_ts")
            if entry_ts and (time.time() - entry_ts) >= DAY_TIME_DECAY_MIN * 60:
                if abs(pct) < DAY_TIME_DECAY_BAND:
                    self._paper_sell(code, price, f"時間衰退 {DAY_TIME_DECAY_MIN}分鐘橫盤")
                    continue

            # 理由消失：進場條件是 VWAP 上方；跌破 VWAP 且已持倉 > 5 分鐘 → 出場
            if (DAY_VWAP_EXIT and df is not None and not df.empty
                    and entry_ts and (time.time() - entry_ts) > 300):
                vwap_ser = _vwap(df)
                vwap_val = float(vwap_ser.iloc[-1]) if not np.isnan(vwap_ser.iloc[-1]) else None
                if vwap_val and price < vwap_val and pct > _fetch_user_config()["stop_loss_pct"]:
                    self._paper_sell(code, price, f"跌破VWAP {vwap_val:.2f}")

    # ── 盤況記錄（持續盯盤）──────────────────────────────────────────────────

    def _update_watch_log(self, code: str, analysis: dict):
        self._state["watch_log"][code] = {
            "time":  self._now_tw().strftime("%H:%M"),
            **{k: analysis[k] for k in
               ("price","vwap","above_vwap","vol_delta_signal",
                "last_volume","vol_surge","breakout","pattern","score")
               if k in analysis},
        }

    # ── 掃描新倉位 ────────────────────────────────────────────────────────────

    def _scan_entries(self):
        if not self._is_buy_window():
            return

        if self.real and not self._real_ready():
            return     # 真實帳戶：伺服器/富邦/App 自動下單任一沒開 → 不掃描
        real_full = self._n_positions() >= self._max_pos()
        shadows   = self._state.get("shadows", {})
        all_shadow_full = (
            bool(shadows)
            and all(len(acc["holdings"]) >= DAY_MAX_POSITIONS for acc in shadows.values())
        )

        if real_full and (not shadows or all_shadow_full):
            return

        # 大盤方向加成：依 TWII 漲跌幅 + 盤中走勢 + 美股隔夜方向
        mkt_dir, mkt_gap, intraday_sig = _fetch_mkt_direction()
        us_dir, us_spx, us_ndx = _fetch_us_overnight()
        mkt_long_bonus, mkt_short_bonus = _mkt_score(mkt_gap, us_dir, intraday_sig)

        # 市場制動器：大盤強彈且尚未明顯回落 → 暫停新開空單
        # 條件：gap > +1.5% 且非 FADE（即 intraday_sig in PUSH/NONE）
        short_blocked_by_market = (mkt_gap > 0.015 and intraday_sig != "FADE")

        if mkt_dir != "FLAT" or us_dir != "NEUTRAL":
            logger.info(
                f"[DayTrader] 大盤 {mkt_dir}({intraday_sig})  gap={mkt_gap*100:+.2f}%"
                f"  美股 {us_dir}(SPX={us_spx*100:+.2f}% NDX={us_ndx*100:+.2f}%)"
                f"  多方加成={mkt_long_bonus:+d}  空方加成={mkt_short_bonus:+d}"
                + ("  🛑空單暫停" if short_blocked_by_market else "")
            )

        _ucfg = _fetch_user_config()
        if self.real:
            # 真實帳戶用 App「真實交易」區的開關
            allow_long  = _ucfg["real_enable_day"]
            allow_short = ENABLE_SHORT_TRADING and _ucfg["real_enable_short"]
        else:
            allow_long  = _ucfg["enable_day"]
            allow_short = ENABLE_SHORT_TRADING and _ucfg["enable_short"]
        if not allow_long and not allow_short and not shadows:
            return

        long_real    = []
        short_real   = []
        long_shadow  = []
        short_shadow = []

        live_n = live_miss = 0
        for code in WATCH_STOCKS:
            holdings = self._state["holdings"]
            real_has = code in holdings or f"SHORT_{code}" in holdings
            need_real = not real_full and not real_has

            # 只要有任一影子帳戶還可入場就需要掃描
            need_shadow = any(
                code not in acc["holdings"]
                and f"SHORT_{code}" not in acc["holdings"]
                and len(acc["holdings"]) < DAY_MAX_POSITIONS
                for acc in shadows.values()
            )

            if not need_real and not need_shadow:
                continue

            df = _fetch_intraday(code)
            if df is None or len(df) < 5:
                continue
            analysis = _analyze_bars(df)
            if not analysis:
                continue
            self._update_watch_log(code, analysis)
            avg_vol   = analysis.get("avg_volume", 0)
            last_vol  = analysis.get("last_volume", 0)
            vol_ratio = (last_vol / avg_vol) if avg_vol > 0 else 0

            if avg_vol < DAY_MIN_AVG_VOLUME:
                continue     # 流動性篩選（yfinance 延遲不影響）

            if self._live_on():
                # 訊號改用富邦即時 1 分 K 重算；拿不到即時 K 就不做（真實絕不用延遲資料下單；模擬與真實一致）
                live_df = self._live_bars(code)
                live = _analyze_bars(live_df) if live_df is not None and len(live_df) >= 5 else {}
                live_n += 1
                if not live:
                    live_miss += 1
                    continue
                analysis  = live
                avg_vol   = live.get("avg_volume", 0)
                last_vol  = live.get("last_volume", 0)
                vol_ratio = (last_vol / avg_vol) if avg_vol > 0 else 0

            if last_vol < avg_vol * DAY_MIN_ENTRY_VOL_PCT:
                continue

            # 加入大盤加成後的有效分數（用於進場判斷與排序）
            eff_long  = analysis["score"] + mkt_long_bonus
            eff_short = analysis["score"] + mkt_short_bonus

            # 門檻：爆量時降 1 分（大量訊號本身已納入評分）
            long_thr  = 2 if vol_ratio >= VOL_SURGE_ALERT_X else 3
            short_thr = -(2 if vol_ratio >= VOL_SURGE_ALERT_X else 3)

            # 空單冷卻：同支股票 COVER 後 60 分鐘內不再進場
            _SHORT_COOLDOWN_SECS = 3600
            cooldown_ts = self._state.get("short_cooldown", {}).get(code, 0)
            short_in_cooldown = (time.time() - cooldown_ts) < _SHORT_COOLDOWN_SECS

            if need_real:
                if allow_long and eff_long >= long_thr:
                    if self._check_daytrade_eligible(code):
                        long_real.append((code, eff_long, analysis))
                if allow_short and not short_blocked_by_market:
                    if short_in_cooldown:
                        logger.debug(f"[DayTrader] {code} 空單冷卻中（{int((cooldown_ts+_SHORT_COOLDOWN_SECS-time.time())/60)}分鐘後恢復），略過")
                    elif (eff_short <= short_thr
                            and not analysis["above_vwap"]
                            and analysis.get("vol_delta_signal") == "sell"):
                        if self._check_daytrade_eligible(code):
                            short_real.append((code, eff_short, analysis))

            if need_shadow:
                if allow_long and eff_long >= long_thr:
                    long_shadow.append((code, eff_long, analysis))
                if allow_short and not short_blocked_by_market:
                    if not short_in_cooldown:
                        if (eff_short <= short_thr
                                and not analysis["above_vwap"]
                                and analysis.get("vol_delta_signal") == "sell"):
                            short_shadow.append((code, eff_short, analysis))

        if live_miss:
            logger.info(f"[DayTrader{'-真實' if self.real else ''}] 富邦即時K {live_n} 檔中 {live_miss} 檔拿不到（限流/無資料），本輪略過")

        # ── 真實多方進場 ──────────────────────────────────────────────────────
        long_real.sort(key=lambda x: x[1], reverse=True)
        for code, score, analysis in long_real:
            if self._n_positions() >= self._max_pos():
                break
            price = analysis["price"]
            predicted_gain: float | None = None
            if self._model is not None:
                df_for_model = _fetch_intraday(code)
                if df_for_model is not None:
                    go, predicted_gain = self._model.is_buy_signal(df_for_model, analysis)
                    if not go:
                        logger.info(
                            f"[DayTrader] ⛔ {code} score={score} "
                            f"model_pred={predicted_gain*100:.2f}% < threshold, skip"
                        )
                        continue
            logger.info(
                f"[DayTrader] 📊 {code} score={score}"
                f"  vwap={'↑' if analysis['above_vwap'] else '↓'}"
                f"  delta={analysis['vol_delta_signal']}"
                f"  surge={'✓' if analysis['vol_surge'] else '✗'}"
                f"  breakout={'✓' if analysis['breakout'] else '✗'}"
                f"  pattern={analysis['pattern']}"
                + (f"  model={predicted_gain*100:.2f}%" if predicted_gain is not None else "")
                + f"  @{price:.2f}"
            )
            self._paper_buy(code, price, analysis, predicted_gain)
            try:
                if self.real:
                    raise RuntimeError("訊號只由模擬帳戶廣播")
                from utils.platform_signal import broadcast as _bcast
                reason = (f"score={score} delta={analysis.get('vol_delta_signal')}"
                          + (f" model={predicted_gain*100:.2f}%" if predicted_gain else ""))
                _bcast(code, "BUY", score, price, reason)
            except Exception:
                pass

        # ── 真實空方進場 ──────────────────────────────────────────────────────
        if ENABLE_SHORT_TRADING:
            short_real.sort(key=lambda x: x[1])
            for code, score, analysis in short_real:
                if self._n_positions() >= self._max_pos():
                    break
                price = analysis["price"]
                logger.info(
                    f"[DayTrader] 📊反沖 {code} score={score}"
                    f"  vwap={'↑' if analysis['above_vwap'] else '↓'}"
                    f"  delta={analysis['vol_delta_signal']}"
                    f"  surge={'✓' if analysis['vol_surge'] else '✗'}"
                    f"  @{price:.2f}"
                )
                self._paper_short(code, price, analysis)
                try:
                    if self.real:
                        raise RuntimeError("訊號只由模擬帳戶廣播")
                    from utils.platform_signal import broadcast as _bcast
                    reason = f"score={score} delta={analysis.get('vol_delta_signal')} 反沖空頭"
                    _bcast(code, "SHORT", score, price, reason)
                except Exception:
                    pass

        # ── 影子帳戶獨立進場（不依賴真實帳戶，所有資本層同時嘗試）──────────
        if shadows:
            long_shadow.sort(key=lambda x: x[1], reverse=True)
            # 與主帳戶相同的模型過濾（網路 I/O 在鎖外）
            passed = []
            for code, score, analysis in long_shadow:
                if self._model is not None:
                    df_m = _fetch_intraday(code)
                    if df_m is None or not self._model.is_buy_signal(df_m, analysis)[0]:
                        continue
                passed.append((code, analysis))
            with self._lock:
                for code, analysis in passed:
                    self.__create_shadow_long(code, analysis["price"], analysis)

            if ENABLE_SHORT_TRADING:
                short_shadow.sort(key=lambda x: x[1])
                if SHORT_RESTRICT_MODE != "off":
                    for code, _, _ in short_shadow:
                        _prev_day(code)                 # 前收先在鎖外查好（網路 I/O）
                with self._lock:
                    for code, score, analysis in short_shadow:
                        self.__create_shadow_short(code, analysis["price"], analysis)

    # ── 只盯盤不交易（ENABLE_DAY_TRADING=false 時）────────────────────────────

    def _watch_only(self):
        """盤中持續記錄所有候選股票的量能狀態，不下單。"""
        updated = 0
        for code in WATCH_STOCKS:
            df = _fetch_intraday(code)
            if df is None or len(df) < 5:
                continue
            analysis = _analyze_bars(df)
            if not analysis:
                continue
            self._update_watch_log(code, analysis)
            updated += 1

        # 每輪印出高分候選
        tops = sorted(
            [(c, w) for c, w in self._state["watch_log"].items() if w.get("score", 0) >= 2],
            key=lambda x: x[1].get("score", 0),
            reverse=True
        )[:5]
        if tops:
            logger.info(
                "[DayTrader] 盯盤 Top5: " +
                "  ".join(
                    f"{c}({w.get('score')}) @{w.get('price'):.2f}"
                    f" delta={w.get('vol_delta_signal')}"
                    for c, w in tops
                )
            )

    # ── 主迴圈 ───────────────────────────────────────────────────────────────

    def _alert_volume_surges(self):
        """掃描大量股票並推播 Telegram（不受 ENABLE_DAY_TRADING 限制，純告警）。"""
        try:
            from utils.telegram_notify import notify_volume_surge
        except ImportError:
            return
        for code in WATCH_STOCKS:
            try:
                df = _fetch_intraday(code)
                if df is None or len(df) < 10:
                    continue
                vol = df["Volume"]
                avg_vol = float(vol.iloc[-21:-1].mean()) if len(vol) >= 21 else float(vol.mean())
                last_vol = float(vol.iloc[-1])
                if avg_vol <= 0:
                    continue
                ratio = last_vol / avg_vol
                if ratio >= VOL_SURGE_ALERT_X:
                    price = float(df["Close"].iloc[-1])
                    analysis = _analyze_bars(df) or {}
                    score = analysis.get("score", 0)
                    action = "⚡進場候選" if score >= 3 else "觀察"
                    notify_volume_surge(code, price, ratio, score, action)
                    logger.info(f"[DayTrader] 📢 大量 {code} vol_ratio={ratio:.1f}x price={price:.2f} score={score}")
            except Exception:
                pass

    def run_cycle(self):
        # 只在 reset/is_open 短暫持鎖，避免長時間佔鎖卡住 10 秒盯盤執行緒
        with self._lock:
            self._reset_if_new_day()
            if not self._is_market_open():
                after_close = self.real and self._is_after_close()
                if not after_close:
                    return
        if not self._is_market_open():
            self._after_close_check()
            with self._lock:
                self._save_state()
            return

        # 網路 I/O（下載 K 棒）在鎖外執行；大量告警只由模擬帳戶發，避免重複推播
        if not self.real:
            self._alert_volume_surges()

        if ENABLE_DAY_TRADING:
            self._confirm_pending_orders()        # 確認上一輪委託是否成交
            self._sync_day_holdings_from_fubon()  # 以富邦庫存校正數量與成本價
            self._check_holdings()
            with self._lock:
                self._sync_shadows()
            self._check_shadow_holdings()         # 影子帳戶獨立監控
            self._scan_entries()
            self._log_portfolio_status()
        else:
            self._watch_only()

        with self._lock:
            self._save_state()

    def _log_portfolio_status(self):
        holdings = self._state["holdings"]
        if holdings:
            lines = []
            for key, h in holdings.items():
                is_short  = h.get("direction") == "short"
                real_code = h.get("code", key) if is_short else key
                df  = _fetch_intraday(real_code)
                cur = float(df["Close"].iloc[-1]) if df is not None else h["entry_price"]
                pnl = ((h["entry_price"] - cur) if is_short else (cur - h["entry_price"])) * h["shares"]
                label    = f"S:{real_code}" if is_short else real_code
                is_real  = h.get("is_real", False)
                lines.append(f"{'[真]' if is_real else '[紙]'}{label} {cur:.2f}({pnl:+,.0f})")
            realized = self._state.get("daily_pnl", 0.0)
            logger.info(f"[DayTrader] 持倉: {', '.join(lines)}  已實現={realized:+,.0f}  現金={self._state['cash']:,.0f}")
        else:
            logger.info(
                f"[DayTrader] 無持倉  現金={self._state['cash']:,.0f}"
                f"  今日損益={self._state['daily_pnl']:+,.0f}"
            )

        if self._state.get("shadows"):
            shadows = self._state.get("shadows", {})
            for cap_key, acc in shadows.items():
                cap = acc["initial"]
                sh  = acc["holdings"]
                sh_lines = []
                for key, h in sh.items():
                    is_short  = h.get("direction") == "short"
                    real_code = h.get("code", key) if is_short else key
                    df  = _fetch_intraday(real_code)
                    cur = float(df["Close"].iloc[-1]) if df is not None else h["entry_price"]
                    pnl = ((h["entry_price"] - cur) if is_short else (cur - h["entry_price"])) * h["shares"]
                    label = f"S:{real_code}" if is_short else real_code
                    sh_lines.append(f"{label} {cur:.2f}({pnl:+,.0f})")
                if sh_lines:
                    logger.info(
                        f"[Shadow-{cap//10000}萬] 持倉: {', '.join(sh_lines)}"
                        f"  現金={acc['cash']:,.0f}  損益={acc['pnl']:+,.0f}"
                    )
                else:
                    logger.debug(
                        f"[Shadow-{cap//10000}萬] 無持倉"
                        f"  現金={acc['cash']:,.0f}  損益={acc['pnl']:+,.0f}"
                    )

        self._send_monitoring_telegram()

    def _send_monitoring_telegram(self):
        """每次盯盤週期發送一則包含所有帳戶的 Telegram 匯總（15 分鐘冷卻）。"""
        now = time.time()
        if now - self._last_monitoring_tg_ts < 15 * 60:
            return
        try:
            from utils.telegram_notify import send as tg_send
            tw = self._now_tw()
            lines = [f"📊 當沖盤況 {tw.strftime('%H:%M')}"]

            # 真實帳戶
            real_pnl  = self._state.get("daily_pnl", 0.0)
            real_cash = self._state.get("cash", 0.0)
            real_pos  = len(self._state.get("holdings", {}))
            lines.append(
                f"[{'真' if DAY_REAL_TRADING else '紙'} {int(self._state.get('initial', DAY_INITIAL_CAPITAL))//10000}萬]"
                f" 損益={real_pnl:+,.0f}"
                f" 現金={real_cash:,.0f} | {real_pos}倉"
            )

            # 各影子帳戶
            if self._state.get("shadows"):
                for cap_key, acc in self._state.get("shadows", {}).items():
                    cap = acc["initial"]
                    lines.append(
                        f"[紙{cap//10000:3d}萬]"
                        f" 損益={acc['pnl']:+,.0f}"
                        f" 現金={acc['cash']:,.0f}"
                        f" | {len(acc['holdings'])}倉"
                    )

            msg = "\n".join(lines)
            tg_send(msg, key="day_monitoring", cooldown=1)
            self._last_monitoring_tg_ts = now
        except Exception as e:
            logger.debug(f"[DayTrader] 盯盤 Telegram 發送失敗: {e}")

    # ── 外部查詢 ─────────────────────────────────────────────────────────────

    def get_summary(self) -> dict:
        with self._lock:
            s = self._state
            shadow_summary = {
                cap_key: {
                    "initial":   acc["initial"],
                    "cash":      acc["cash"],
                    "pnl":       acc["pnl"],
                    "positions": len(acc["holdings"]),
                }
                for cap_key, acc in s.get("shadows", {}).items()
            }
            return {
                "date":          s.get("date"),
                "cash":          s.get("cash", 0.0),
                "daily_pnl":     s.get("daily_pnl", 0.0),
                "positions":     len(s.get("holdings", {})),
                "holdings":      dict(s.get("holdings", {})),
                "trades_today":  len(s.get("trade_log", [])),
                "watch_count":   len(s.get("watch_log", {})),
                "mode":          "paper_day_trade" if ENABLE_DAY_TRADING else "watch_only",
                "shadows":       shadow_summary,
            }
