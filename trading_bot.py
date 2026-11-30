"""
自動交易排程主程式
==================
時間表 (Asia/Taipei, UTC+8):
  08:30  週一~週五  → 開盤前選股發現（PTT/三大法人掃描，動態更新清單）
  09:10  週一~週五  → 掃描選股、開新倉位
  每15分 09:10~13:25 → 監控停損/停利
  13:30               → 收盤掃描（最後一次）
  14:35               → AI 模型重新訓練 + 儲存

啟動方式:
  source venv/bin/activate
  python trading_bot.py

背景執行 (nohup):
  nohup venv/bin/python trading_bot.py > trading_bot.log 2>&1 &
"""

import logging
import sys
import warnings
from datetime import datetime
from pathlib import Path

# 抑制 yfinance/pandas 的第三方 warnings（Pandas4Warning 等無法修復的警告）
warnings.filterwarnings("ignore", module=r"yfinance.*")
warnings.filterwarnings("ignore", module=r"pandas.*")
warnings.filterwarnings("ignore", message=r".*inplace.*")
warnings.filterwarnings("ignore", message=r".*Pandas4Warning.*")

import pytz
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from dotenv import load_dotenv

load_dotenv()

# Fubon SDK (Rust) 預設會輸出大量 DEBUG tungstenite/ws_connector 訊息，只留 WARN 以上
import os as _os
_os.environ.setdefault("RUST_LOG", "warn")

# ── Logging ───────────────────────────────────────────────────────────────────
import os
DATA_DIR = Path(os.getenv("DATA_DIR", Path(__file__).parent))
DATA_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = DATA_DIR / "trading.log"
_handlers = [logging.FileHandler(LOG_FILE, encoding="utf-8")]
# 只在互動終端（非 systemd/nohup）加控制台輸出，避免 systemd append: 重複寫入
if sys.stdout.isatty():
    _handlers.append(logging.StreamHandler(sys.stdout))
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=_handlers,
)
logger = logging.getLogger("bot")

TZ = pytz.timezone("Asia/Taipei")

# ── Trading Bot Instance ──────────────────────────────────────────────────────
from trader.bot import TradingBot
from trader.day_trader import DayTrader
from trader.overnight_trader import OvernightTrader

# yfinance.__init__ 在 import 時插入 'default' filter 覆蓋 PYTHONWARNINGS，
# 在所有模組 import 後再次加回 ignore，讓它排在最前面覆蓋 yfinance 的 filter
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"^yfinance")
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"^pandas")

bot           = TradingBot()
day_bot       = DayTrader()            # 模擬帳戶（永遠只做紙上交易）
real_day_bot  = DayTrader(real=True)   # 真實帳戶（只送富邦委託；開關與額度由 App 設定）
from trader.fade_trader import FadeTrader
fade_bot      = FadeTrader()
from trader.dip_trader import DipTrader
from trader.swing_trader import SwingTrader
dip_bot       = DipTrader()
swing_bot     = SwingTrader()
from trader.trend_trader import TrendTrader
trend_bot     = TrendTrader()   # 順勢當沖（紙上，富邦即時報價）
overnight_bot = OvernightTrader()


# ── Market Day Check ──────────────────────────────────────────────────────────

def is_trading_day() -> bool:
    """台股是否開盤（排除週末與國定假日）。"""
    try:
        import pandas_market_calendars as mcal
        cal = mcal.get_calendar("XTAI")
        today = datetime.now(TZ).date()
        schedule = cal.schedule(start_date=str(today), end_date=str(today))
        return not schedule.empty
    except Exception:
        # fallback: 週一~週五
        return datetime.now(TZ).weekday() < 5


def within_market_hours() -> bool:
    """是否在盤中時間 09:00 ~ 13:30。"""
    now = datetime.now(TZ)
    open_time  = now.replace(hour=9,  minute=0,  second=0, microsecond=0)
    close_time = now.replace(hour=13, minute=30, second=0, microsecond=0)
    return open_time <= now <= close_time


# ── Job Definitions ───────────────────────────────────────────────────────────

def job_day_trader():
    """每 2 分鐘盤中 — 當沖盯盤 / 紙上交易。"""
    if not is_trading_day():
        return
    try:
        day_bot.run_cycle()
    except Exception as e:
        logger.error(f"當沖週期失敗: {e}", exc_info=True)
        try:
            from utils.telegram_notify import send
            send(f"🚨 <b>當沖週期例外</b>\n{type(e).__name__}: {str(e)[:200]}", key="day_cycle_exc", cooldown=600)
        except Exception:
            pass
    try:
        from utils.bot_status import report_status
        report_status(bot, real_day_bot, min_interval=300)
    except Exception:
        pass
    try:
        real_day_bot.run_cycle()
    except Exception as e:
        logger.error(f"當沖真實帳戶週期失敗: {e}", exc_info=True)
        try:
            from utils.telegram_notify import send
            send(f"🚨 <b>當沖真實帳戶例外</b>\n{type(e).__name__}: {str(e)[:200]}", key="real_cycle_exc", cooldown=600)
        except Exception:
            pass
    try:
        fade_bot.run_cycle()
    except Exception as e:
        logger.error(f"過熱放空週期失敗: {e}", exc_info=True)
    try:
        dip_bot.run_cycle()
    except Exception as e:
        logger.error(f"超跌做多週期失敗: {e}", exc_info=True)
    try:
        swing_bot.run_cycle()
    except Exception as e:
        logger.error(f"回檔波段週期失敗: {e}", exc_info=True)


def job_trend_trader():
    """順勢當沖（紙上）：獨立排程，避免被其他策略的 yfinance 下載拖慢 09:30 進場。"""
    if not is_trading_day():
        return
    try:
        trend_bot.run_cycle()
    except Exception as e:
        logger.error(f"順勢當沖週期失敗: {e}", exc_info=True)


def job_overnight_trader():
    """每 2 分鐘 — 隔日沖尾盤佈局 + 隔日早盤出場。"""
    if not is_trading_day():
        return
    try:
        overnight_bot.run_cycle()
    except Exception as e:
        logger.error(f"隔日沖週期失敗: {e}", exc_info=True)


def job_stock_discovery():
    """
    08:30 — 開盤前選股發現任務：
    掃描 PTT/三大法人，自動新增或暫停科技股交易清單。
    """
    if not is_trading_day():
        logger.info("非交易日，跳過選股發現")
        return
    logger.info("=== 開盤前選股發現任務 ===")
    try:
        from utils.stock_discovery import run_discovery, print_dynamic_status
        summary = run_discovery()
        if summary["added"]:
            for item in summary["added"]:
                logger.info(f"  ✅ 新增交易標的: {item['code']} {item['name']} — {item['reason']}")
        if summary["suspended"]:
            for item in summary["suspended"]:
                logger.warning(f"  ⏸️  暫停交易標的: {item['code']} {item['name']} — {item['reason']}")
        logger.info(
            f"  目前有效清單: {summary['total_effective']} 支 "
            f"(新增 {len(summary['added'])}，暫停 {len(summary['suspended'])})"
        )
    except Exception as e:
        logger.error(f"選股發現任務失敗: {e}", exc_info=True)


def job_open_scan():
    """09:10 — 夜盤門控 → 登入 → 掃描全市場、開新倉位。"""
    if not is_trading_day():
        logger.info("非交易日，跳過開盤掃描")
        return
    if not within_market_hours():
        logger.warning("開盤掃描: 已超出市場時間，跳過（可能是服務重啟補跑）")
        return

    # ── 夜盤方向門控 ──────────────────────────────────────────────────────
    _thresh_orig: float | None = None
    try:
        from utils.night_futures import night_gate_ok
        import ai.model as _ai_model
        gate_open, extra_thresh = night_gate_ok()
        if not gate_open:
            logger.warning("🚫 夜盤門控關閉，今日跳過開盤買入掃描（持倉監控仍正常運行）")
            bot._check_holdings()
            bot._save_state()
            return
        if extra_thresh > 0:
            _thresh_orig = _ai_model.BUY_THRESHOLD
            _ai_model.BUY_THRESHOLD = min(_thresh_orig + extra_thresh, 0.90)
            logger.info(f"⚠️  夜盤下跌：買入門檻暫提至 {_ai_model.BUY_THRESHOLD:.2f}（原 {_thresh_orig:.2f}）")
    except Exception as e:
        logger.warning(f"夜盤門控判斷失敗（放行）: {e}")

    logger.info("=== 開盤掃描開始 ===")
    try:
        # 已在啟動時登入 → 不重複登入，避免覆蓋 SDK 實例
        if bot.sdk is None and not bot.login():
            logger.error("富邦登入失敗，跳過掃描")
            return
        bot.run_cycle()
    except Exception as e:
        logger.error(f"開盤掃描失敗: {e}", exc_info=True)
    finally:
        # 恢復原始買入門檻（若有暫時調整）
        if _thresh_orig is not None:
            try:
                import ai.model as _ai_model
                _ai_model.BUY_THRESHOLD = _thresh_orig
            except Exception:
                pass


def job_monitor():
    """每3分鐘盤中 — 監控持倉 + 檢查緊急重訓條件。"""
    if not is_trading_day() or not within_market_hours():
        return
    logger.info("--- 持倉監控 ---")
    try:
        bot._check_holdings()
        bot._save_state()
    except Exception as e:
        logger.error(f"持倉監控失敗: {e}", exc_info=True)

    # ── 檢查是否需要緊急重訓 ─────────────────────────────────────────────────
    try:
        needed, reason = bot.should_retrain()
        if needed:
            logger.warning(f"⚠️  觸發緊急重訓: {reason}")
            job_retrain(reason=reason)
    except Exception as e:
        logger.error(f"重訓條件檢查失敗: {e}", exc_info=True)


def job_intraday_scan():
    """每15分鐘盤中 — 日間補掃，抓住盤中新機會。"""
    if not is_trading_day() or not within_market_hours():
        return
    logger.info("--- 日間補掃 ---")
    try:
        bot._sync_account_balance()
        bot._sync_holdings_from_fubon()
        bot._scan_and_buy()
        bot._save_state()
    except Exception as e:
        logger.error(f"日間補掃失敗: {e}", exc_info=True)


def job_close_scan():
    """13:30 — 收盤前最後一次掃描與監控。"""
    if not is_trading_day():
        return
    if not within_market_hours():
        logger.warning("收盤掃描: 已超出市場時間，跳過（可能是服務重啟補跑）")
        return
    logger.info("=== 收盤掃描 ===")
    try:
        bot._check_holdings()
        bot._scan_and_buy()
        bot._save_state()
    except Exception as e:
        logger.error(f"收盤掃描失敗: {e}", exc_info=True)


def job_daily_summary():
    """13:35 — 收盤後記錄當天交易成果到 daily_report.json。"""
    if not is_trading_day():
        return
    today = datetime.now(TZ).strftime("%Y-%m-%d")
    today_trades = [t for t in bot.trade_log if t.get("date") == today]
    buys  = [t for t in today_trades if t["action"] == "BUY"]
    sells = [t for t in today_trades if t["action"] == "SELL"]

    realized_pnl = sum(t.get("pnl", 0) for t in sells)

    # 持倉市值
    holding_value = 0.0
    positions = []
    for code, h in bot.holdings.items():
        price = bot._get_latest_price(code)
        val = h["shares"] * price
        holding_value += val
        _, pct = __import__("trader.risk", fromlist=["pnl"]).pnl(h["entry_price"], price, h["shares"])
        positions.append({"ticker": code, "shares": h["shares"],
                          "entry": h["entry_price"], "close": price, "pnl_pct": round(pct, 4)})

    total_value = bot.cash + holding_value
    paper = bot.paper_trading
    report = {
        "date": today,
        "paper_trading": paper,
        "cash": round(bot.cash, 0),
        "holding_value": round(holding_value, 0),
        "total_value": round(total_value, 0),
        "realized_pnl": round(realized_pnl, 0),
        "buys": buys,
        "sells": sells,
        "positions": positions,
        "model_version": bot.model.version,
    }

    import os as _os, json as _json
    # paper trading 存到獨立檔案，避免與實盤記錄混淆
    filename = "paper_daily_report.json" if paper else "daily_report.json"
    report_path = Path(_os.getenv("DATA_DIR", Path(__file__).parent)) / filename
    history = []
    if report_path.exists():
        try:
            with open(report_path) as f:
                history = _json.load(f)
        except Exception:
            history = []
    history = [r for r in history if r.get("date") != today]
    history.append(report)
    with open(report_path, "w") as f:
        _json.dump(history, f, ensure_ascii=False, indent=2, default=str)

    mode_tag = "📄[紙上交易]" if paper else "📊"
    logger.info("=" * 55)
    logger.info(f"{mode_tag} 每日結算 {today}")
    logger.info(f"   現金:         {bot.cash:,.0f} 元")
    logger.info(f"   持倉市值:     {holding_value:,.0f} 元")
    logger.info(f"   總資產:       {total_value:,.0f} 元")
    logger.info(f"   今日實現損益: {realized_pnl:+.0f} 元")
    logger.info(f"   今日買入:     {len(buys)} 筆  賣出: {len(sells)} 筆")
    for p in positions:
        logger.info(f"   持倉 {p['ticker']}: {p['shares']}股 損益 {p['pnl_pct']:+.1%}")
    if paper:
        logger.info("   ⚠️  以上為模擬交易，未產生真實損益")
    logger.info("=" * 55)

    # ── Telegram 每日戰報 ────────────────────────────────────────────────────
    try:
        from utils.telegram_notify import send
        from utils.constants import STOCK_DB  # 提前 import，避免 day_holdings 段 NameError

        # 實盤部分
        real_mode = "🔴 實盤" if not paper else "📄 紙上"
        pos_lines = ""
        for p in positions:
            name = STOCK_DB.get(p["ticker"], p["ticker"]).split()[0]
            pos_lines += f"  {p['ticker']} {name} {p['pnl_pct']:+.1%}\n"

        real_msg = (
            f"📊 <b>台股每日戰報 {today}</b>  {real_mode}\n"
            f"{'─'*28}\n"
            f"💰 現金: {bot.cash:,.0f}\n"
            f"📦 持倉市值: {holding_value:,.0f}\n"
            f"🏦 總資產: {total_value:,.0f}\n"
            f"{'─'*28}\n"
            f"今日實現損益: <b>{realized_pnl:+,.0f}</b> 元\n"
            f"買入 {len(buys)} 筆  賣出 {len(sells)} 筆"
            + (f"\n持倉:\n{pos_lines}" if pos_lines else "\n（無持倉）")
        )

        # 當沖紙上部分
        day_summary = day_bot.get_summary()
        day_holdings = day_summary.get("holdings", {})
        day_pnl      = day_summary.get("daily_pnl", 0.0)
        day_cash     = day_summary.get("cash", 0.0)
        day_trades   = day_summary.get("trades_today", 0)
        day_pos_lines = ""
        for c, h in day_holdings.items():
            name = STOCK_DB.get(c, c).split()[0]
            day_pos_lines += f"  {c} {name} 未平倉\n"

        day_msg = (
            f"\n📄 <b>當沖紙上</b>\n"
            f"{'─'*28}\n"
            f"💵 現金: {day_cash:,.0f}\n"
            f"今日損益: <b>{day_pnl:+,.0f}</b> 元\n"
            f"成交: {day_trades} 筆"
            + (f"\n持倉:\n{day_pos_lines}" if day_pos_lines else "\n（全部平倉）")
        )

        send(real_msg + day_msg, key=f"daily:{today}", cooldown=0)
    except Exception as e:
        logger.warning(f"Telegram 每日戰報發送失敗: {e}")

    # 當沖每日績效（含各影子帳戶 2% 目標追蹤）
    day_report_path = None
    try:
        day_summary   = day_bot.get_summary()
        day_real_pnl  = day_summary.get("daily_pnl", 0.0)
        day_real_cash = day_summary.get("cash", 0.0)
        day_shadows   = day_summary.get("shadows", {})

        TARGET_PCT = 0.02  # 2% 每日目標

        shadow_rows = []
        for cap_key, acc in day_shadows.items():
            initial = acc.get("initial", int(cap_key))
            pnl     = acc.get("pnl", 0.0)
            pnl_pct = pnl / initial if initial > 0 else 0.0
            shadow_rows.append({
                "capital":    initial,
                "pnl":        round(pnl, 0),
                "pnl_pct":    round(pnl_pct, 4),
                "target_pnl": round(initial * TARGET_PCT, 0),
                "hit_target": pnl_pct >= TARGET_PCT,
            })

        real_budget  = float(_os.getenv("DAY_MAX_BUDGET", "50000"))
        real_pnl_pct = day_real_pnl / real_budget if real_budget > 0 else 0.0
        day_report = {
            "date":        today,
            "target_pct":  TARGET_PCT,
            "real": {
                "budget":    real_budget,
                "pnl":       round(day_real_pnl, 0),
                "pnl_pct":   round(real_pnl_pct, 4),
                "hit_target": real_pnl_pct >= TARGET_PCT,
            },
            "shadows":     shadow_rows,
            "trades_today": day_summary.get("trades_today", 0),
        }

        day_report_path = Path(_os.getenv("DATA_DIR", Path(__file__).parent)) / "day_daily_report.json"
        day_history = []
        if day_report_path.exists():
            try:
                with open(day_report_path) as f:
                    day_history = _json.load(f)
            except Exception:
                day_history = []
        day_history = [r for r in day_history if r.get("date") != today]
        day_history.append(day_report)
        with open(day_report_path, "w") as f:
            _json.dump(day_history, f, ensure_ascii=False, indent=2)

        # 統計影子帳戶達標率
        hit_count = sum(1 for r in shadow_rows if r["hit_target"])
        logger.info(
            f"📊 當沖日報 {today}  真實損益={day_real_pnl:+,.0f}"
            f"  影子達標={hit_count}/{len(shadow_rows)}"
        )
    except Exception as e:
        logger.warning(f"當沖日報儲存失敗: {e}")

    # 自動 commit 績效報告至 git，供 cloud agent 每週分析
    try:
        import subprocess as _sp
        repo_root = Path(__file__).parent
        _sp.run(["git", "add", str(report_path)], cwd=repo_root, check=True)
        if day_report_path and day_report_path.exists():
            _sp.run(["git", "add", str(day_report_path)], cwd=repo_root, check=True)
        result = _sp.run(
            ["git", "diff", "--cached", "--quiet"],
            cwd=repo_root
        )
        if result.returncode != 0:
            _sp.run([
                "git", "commit", "-m",
                f"perf: 每日績效報告 {today} (總資產={total_value:,.0f}, 損益={realized_pnl:+.0f})"
            ], cwd=repo_root, check=True)
            _sp.run(["git", "push"], cwd=repo_root, check=True)
            logger.info(f"📤 績效報告已推送至 GitHub: {today}")
    except Exception as e:
        logger.warning(f"績效報告 git push 失敗（不影響交易）: {e}")


def job_retrain(reason: str = "每日排程"):
    """14:35 或條件觸發 — 重新訓練 AI 模型。"""
    if not is_trading_day() and reason == "每日排程":
        logger.info("非交易日，跳過重訓")
        return
    logger.info(f"=== 開始重新訓練 AI 模型 (原因: {reason}) ===")
    try:
        bot.retrain(reason=reason)
        if reason != "每日排程":
            now_tz = datetime.now(TZ)
            bot._last_emergency_retrain = now_tz.strftime("%Y-%m-%d")
            bot._last_emergency_retrain_dt = now_tz  # 2小時冷卻用
        logger.info("=== 模型重訓完成 ===")
    except Exception as e:
        logger.error(f"模型重訓失敗: {e}", exc_info=True)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    paper = bot.paper_trading
    mode_label = "📄 紙上交易（模擬）" if paper else "🔴 實盤交易"
    logger.info("=" * 55)
    logger.info(f"  AI 自動交易機器人 啟動  [{mode_label}]")
    logger.info(f"  時區: Asia/Taipei (UTC+8)")
    logger.info(f"  資金: NT${bot.cash:,.0f} | 最大持倉: 5 支")
    if paper:
        logger.info("  ⚠️  所有買賣均為模擬，不會送出真實委託")
        logger.info("  ⚠️  切換實盤請在 .env 設定 PAPER_TRADING=false")
    logger.info("=" * 55)

    # 啟動時先載入模型
    if bot.model.is_trained():
        bot.model.load()
        logger.info(f"已載入模型版本: {bot.model.version}")
        # 隔日沖共用同一個日線 model
        overnight_bot.set_model(bot.model)
    else:
        logger.warning("尚無訓練好的模型，建議先執行 run_backtest.py")

    # 當沖真實帳戶：DAY_REAL_TRADING=true 就登入富邦（不需要 PAPER_TRADING=false，
    # 日線 AI 機器人仍維持紙上）。實際是否下單由 App 的自動下單 / 真實當沖開關決定。
    from trader.day_trader import DAY_REAL_TRADING
    real_model = getattr(day_bot, "_model", None)
    if real_model is not None:
        real_day_bot._model = real_model           # 共用同一個當沖模型，避免重複載入
    _wired = {"done": False}

    def ensure_fubon(source: str = "排程") -> bool:
        """登入富邦並把下單/即時報價接到各策略。
        啟動時登入可能失敗（例如週末券商維護），所以盤前每隔幾分鐘重試；
        其他地方（開盤掃描、session 過期）重新登入後也會在這裡補接上。"""
        if not (DAY_REAL_TRADING or not paper):
            return False
        if bot.sdk is None:
            if not bot.login(for_day_trading=DAY_REAL_TRADING):
                logger.error(f"❌ 富邦登入失敗（{source}），真實當沖/順勢當沖暫不可用，稍後重試")
                now = datetime.now(TZ)
                if now.weekday() < 5 and (8, 30) <= (now.hour, now.minute) <= (13, 30):
                    try:
                        from utils.telegram_notify import send
                        send(f"🚨 <b>富邦登入失敗</b>（{source}）\n真實當沖與順勢當沖暫停，"
                             f"系統每 5 分鐘重試；若持續失敗請確認憑證/券商系統",
                             key="fubon_login_fail", cooldown=1800)
                    except Exception:
                        pass
                return False
            logger.info(f"✅ 富邦登入成功（{source}）")
        if _wired["done"]:
            return True
        if DAY_REAL_TRADING:
            real_day_bot.set_real_trading(
                place_order_fn    = bot._place_order,
                check_filled_fn   = bot._check_filled,
                cancel_order_fn   = lambda code, order_no: bot._cancel_order(order_no, code),
                inventories_fn    = lambda: bot._call_with_relogin(
                    lambda: bot.sdk.accounting.inventories(bot.account)),
                unrealized_fn     = lambda: bot._call_with_relogin(
                    lambda: bot.sdk.accounting.unrealized_gains_and_loses(bot.account)),
                daytrade_info_fn  = lambda code: bot._call_with_relogin(
                    lambda: bot.sdk.stock.daytrade_and_stock_info(bot.account, code)),
                quote_fn          = bot.live_quote,
                candles_fn        = bot.live_candles,
            )
        trend_bot.set_quote_fn(bot.live_quote)
        day_bot.set_live_bars(lambda code: bot.live_candles(code, low_priority=True))
        _wired["done"] = True
        logger.info(f"🔌 富邦已接上真實當沖、順勢當沖與模擬即時K（{source}）")
        try:
            from utils.bot_status import report_status as _rs
            _rs(bot, real_day_bot)
        except Exception:
            pass
        return True

    ensure_fubon("啟動時")
    from utils.bot_status import report_status
    report_status(bot, real_day_bot)

    scheduler = BlockingScheduler(timezone=TZ)

    # misfire_grace_time=60: 若 job 超過 60 秒才啟動則直接跳過，避免重啟後補跑過期 job
    GRACE = 60

    # 每 1 分鐘 09:00~13:30 — 當沖盯盤 / 紙上交易（1min K棒，更敏銳）
    scheduler.add_job(
        job_day_trader,
        CronTrigger(
            minute="*",
            hour="9,10,11,12,13",
            day_of_week="mon-fri",
            timezone=TZ,
        ),
        id="day_trader", name="當沖盯盤",
        max_instances=1, coalesce=True, misfire_grace_time=30,
    )

    # 盤前與盤中前段：確認富邦已登入並接上（啟動時登入失敗也能自動補上）
    def job_ensure_fubon():
        if not is_trading_day():
            return
        try:
            ensure_fubon("盤前檢查")
        except Exception as e:
            logger.error(f"富邦登入檢查失敗: {e}", exc_info=True)

    scheduler.add_job(
        job_ensure_fubon,
        CronTrigger(minute="*/5", hour="8,9", day_of_week="mon-fri", timezone=TZ),
        id="ensure_fubon", name="富邦登入檢查",
        max_instances=1, coalesce=True, misfire_grace_time=GRACE,
    )

    scheduler.add_job(
        job_trend_trader,
        CronTrigger(minute="*", hour="9,13", day_of_week="mon-fri", timezone=TZ),
        id="trend_trader", name="順勢當沖(紙)",
        max_instances=1, coalesce=True, misfire_grace_time=30,
    )

    # 每 2 分鐘 09:00~14:30 — 隔日沖（早盤出場 + 尾盤佈局）
    scheduler.add_job(
        job_overnight_trader,
        CronTrigger(
            minute="*/2",
            hour="9,10,11,13,14",
            day_of_week="mon-fri",
            timezone=TZ,
        ),
        id="overnight_trader", name="隔日沖",
        max_instances=1, coalesce=True, misfire_grace_time=30,
    )

    # 08:30 — 開盤前選股發現（社群掃描 + 三大法人）
    scheduler.add_job(
        job_stock_discovery,
        CronTrigger(hour=8, minute=30, day_of_week="mon-fri", timezone=TZ),
        id="stock_discovery", name="開盤前選股發現",
        max_instances=1, coalesce=True, misfire_grace_time=GRACE,
    )

    # 09:10 — 開盤掃描
    scheduler.add_job(
        job_open_scan,
        CronTrigger(hour=9, minute=10, day_of_week="mon-fri", timezone=TZ),
        id="open_scan", name="開盤掃描",
        max_instances=1, coalesce=True, misfire_grace_time=GRACE,
    )

    # 每3分鐘 09:00~13:30 — 持倉監控
    scheduler.add_job(
        job_monitor,
        CronTrigger(
            minute="*/3",
            hour="9,10,11,12,13",
            day_of_week="mon-fri",
            timezone=TZ,
        ),
        id="monitor", name="持倉監控",
        max_instances=1, coalesce=True, misfire_grace_time=GRACE,
    )

    # 每15分鐘 09:25~13:05 — 日間補掃（抓盤中新機會；TA 有 8h 快取不會重複呼叫 LLM）
    scheduler.add_job(
        job_intraday_scan,
        CronTrigger(
            minute="*/15",
            hour="9,10,11,12,13",
            day_of_week="mon-fri",
            timezone=TZ,
        ),
        id="intraday_scan", name="日間補掃",
        max_instances=1, coalesce=True, misfire_grace_time=GRACE,
    )

    # 13:20 — 收盤掃描（提前10分鐘，確保盤中零股來得及成交）
    scheduler.add_job(
        job_close_scan,
        CronTrigger(hour=13, minute=20, day_of_week="mon-fri", timezone=TZ),
        id="close_scan", name="收盤掃描",
        max_instances=1, coalesce=True, misfire_grace_time=GRACE,
    )

    # 13:45 — 當日 1 分 K 存檔（供回測累積樣本）
    def archive_bars():
        try:
            from utils.bar_archive import archive_today
            archive_today()
        except Exception as e:
            logger.warning(f"1分K存檔失敗: {e}")

    scheduler.add_job(
        archive_bars,
        CronTrigger(hour=13, minute=45, day_of_week="mon-fri", timezone=TZ),
        id="archive_bars", name="1分K存檔",
        misfire_grace_time=3600,
    )

    # 每 30 分鐘（每天 07:00~22:30，含週末）— 金管會/證交所公告追蹤（限空令等規則變動）
    def job_reg_watch():
        try:
            from utils.reg_watch import check
            check()
        except Exception as e:
            logger.warning(f"公告追蹤失敗: {e}")

    scheduler.add_job(
        job_reg_watch,
        CronTrigger(minute="0,30", hour="7-22", timezone=TZ),
        id="reg_watch", name="法規公告追蹤",
        max_instances=1, coalesce=True, misfire_grace_time=GRACE,
    )

    # 13:32 — 每日結算報告（收盤後立即 Telegram 戰報）
    scheduler.add_job(
        job_daily_summary,
        CronTrigger(hour=13, minute=32, day_of_week="mon-fri", timezone=TZ),
        id="daily_summary", name="每日結算",
        max_instances=1, coalesce=True, misfire_grace_time=GRACE,
    )

    # 14:35 週一 — 週度走步重訓（每週一次，使用最近 2 年資料）
    scheduler.add_job(
        job_retrain,
        CronTrigger(hour=14, minute=35, day_of_week="mon", timezone=TZ),
        id="retrain", name="AI週度重訓",
        max_instances=1, coalesce=True, misfire_grace_time=GRACE,
    )

    logger.info("排程設定完成:")
    logger.info("  08:30        → 開盤前選股發現（社群掃描 + 三大法人）")
    logger.info("  09:10        → 開盤掃描選股")
    logger.info("  每15分鐘     → 日間補掃（09:00~13:30，抓盤中新機會）")
    logger.info("  每1分鐘      → 當沖盯盤 / 大量告警 / 紙上交易 (09:00~13:30)")
    logger.info("  每2分鐘      → 隔日沖 早盤出場+尾盤佈局 (09:00~14:30)")
    logger.info("  每3分鐘      → 監控停損/停利 (09:00~13:30)")
    logger.info("  13:30        → 收盤最後掃描")
    logger.info("  14:35 (週一) → AI 週度重訓（walk-forward）")
    logger.info("按 Ctrl+C 停止")

    try:
        scheduler.start()
    except KeyboardInterrupt:
        logger.info("機器人已手動停止")
        scheduler.shutdown()


if __name__ == "__main__":
    main()
