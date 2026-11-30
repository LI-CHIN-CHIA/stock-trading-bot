"""模擬帳戶改用富邦即時 1 分 K、富邦行情流量控制。不連富邦。"""
import os, tempfile, threading
os.environ.setdefault("DATA_DIR", tempfile.mkdtemp())
os.environ["TRADING_USER_ID"] = "0"
import pytest
import trader.day_trader as d
from trader.bot import _MarketDataLimiter


def _resp(closes):
    return {"data": [{"date": f"2026-11-30T09:{i:02d}:00+08:00", "open": c, "high": c, "low": c,
                      "close": c, "volume": 1000} for i, c in enumerate(closes)]}


def _paper(fn=None):
    t = d.DayTrader.__new__(d.DayTrader)
    t.real = False
    t._quote_fn = None
    t._candles_fn = fn
    return t


@pytest.fixture(autouse=True)
def clear_cache():
    d._live_cache.clear(); yield; d._live_cache.clear()


def test_paper_without_fubon_falls_back_to_yfinance(monkeypatch):
    monkeypatch.setattr(d, "_fast_price", lambda c: 11.0)
    t = _paper()
    assert not t._live_on() and t._px("2330") == 11.0


def test_paper_uses_live_bars_for_price_and_bars(monkeypatch):
    monkeypatch.setattr(d, "_fast_price", lambda c: 11.0)
    t = _paper(lambda c: _resp([10, 10.5, 12.3]))
    assert t._live_on()
    assert t._px("2330") == 12.3
    assert float(t._bars("2330")["Close"].iloc[-1]) == 12.3


def test_paper_live_disabled_by_env(monkeypatch):
    monkeypatch.setattr(d, "DAY_PAPER_LIVE_BARS", False)
    assert not _paper(lambda c: _resp([1, 2]))._live_on()


def test_live_cache_shared_and_failure_short_ttl(monkeypatch):
    calls = []
    fn = lambda c: calls.append(c) or _resp([1, 2, 3])
    d._live_bars_cached(fn, "A"); d._live_bars_cached(fn, "A")
    assert calls == ["A"]                                  # 30 秒內同一檔只抓一次
    none_calls = []
    d._live_bars_cached(lambda c: none_calls.append(c), "B")
    assert d._live_cache["B"][1] is None and d._live_cache["B"][0] < d.time.time() - 20  # 失敗只擋 5 秒


def test_set_live_bars_refuses_real():
    t = _paper(); t.real = True
    with pytest.raises(RuntimeError):
        t.set_live_bars(lambda c: None)


def test_limiter_reserves_for_high_priority():
    lim = _MarketDataLimiter(per_min=10, reserve=4)
    got_low = sum(lim.acquire(low_priority=True) for _ in range(10))
    assert got_low == 6                                    # 留 4 次給真實/順勢
    assert sum(lim.acquire() for _ in range(10)) == 4


def test_limiter_backs_off_low_priority_on_429():
    lim = _MarketDataLimiter(per_min=100, reserve=0)
    lim.on_error(Exception("HTTP 429 Too Many Requests"))
    assert not lim.acquire(low_priority=True)
    lim.on_error(Exception("timeout"))                     # 非限流錯誤不影響
