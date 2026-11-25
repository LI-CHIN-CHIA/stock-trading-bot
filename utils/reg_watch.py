"""法規公告追蹤：金管會新聞稿、證交所新聞，標題含放空/當沖等關鍵字就發 Telegram。

限空令這類規定會直接影響策略（例如 2026-11-23 起全面平盤下禁空），
但規定的解讀需要人看 → 這裡只「通知 + 存檔」，不自動改策略參數。
策略端的開關是環境變數 SHORT_RESTRICT_MODE（all / drop / off，見 trader/day_trader.py）。
"""
from __future__ import annotations

import html
import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path

import pytz
import requests

logger = logging.getLogger(__name__)
TZ = pytz.timezone("Asia/Taipei")

FSC_RSS = "https://www.fsc.gov.tw/RSS/Messages?serno=201202290009&language=chinese"
TWSE_NEWS = "https://www.twse.com.tw/rwd/zh/news/newsList?response=json"
TWSE_NEWS_PAGE = "https://www.twse.com.tw/zh/about/news/news/list.html"

KEYWORDS = ("放空", "禁空", "限空", "融券", "借券", "當沖", "平盤", "漲跌幅", "穩定措施", "穩市",
            "交易制度", "保證金", "認售權證", "撮合", "暫停交易", "熔斷")
# 個股層級的例行公告（某檔可融資融券、某 ETF 掛牌、某公司暫停交易…）不是規則變動 → 不通知
EXCLUDE = ("得為融資融券", "恢復融資融券", "停止融資融券", "暫停融資融券", "掛牌上市", "募集發行",
           "財務報告", "公司代號", "證券代號", "存託憑證(")
MAX_AGE_DAYS = 14         # 只通知最近兩週發布的
_MAX_SEEN = 5000          # 證交所新聞清單一次回傳 >1000 則，存的 id 要比這多，否則舊的會被當成新的重發


def _dir() -> Path:
    return Path(os.getenv("DATA_DIR", Path(__file__).parent.parent))


def _load(name: str, default):
    try:
        return json.loads((_dir() / name).read_text(encoding="utf-8"))
    except Exception:
        return default


def _dump(name: str, obj) -> None:
    try:
        (_dir() / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception as e:
        logger.warning(f"[RegWatch] 存檔失敗 {name}: {e}")


def parse_fsc_rss(xml: str) -> list[dict]:
    items = []
    for it in re.findall(r"<item>(.*?)</item>", xml, flags=re.S):
        title = re.search(r"<title>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</title>", it, flags=re.S)
        link = re.search(r"<link>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</link>", it, flags=re.S)
        date = re.search(r"<pubDate>(.*?)</pubDate>", it, flags=re.S)
        if not title:
            continue
        url = html.unescape(link.group(1).strip()) if link else ""
        serno = re.search(r"dataserno=(\d+)", url)
        items.append({"src": "金管會", "id": "fsc-" + (serno.group(1) if serno else title.group(1).strip()),
                      "title": html.unescape(title.group(1).strip()), "url": url,
                      "date": date.group(1).strip() if date else ""})
    return items


def parse_twse(js: dict) -> list[dict]:
    out = []
    for row in (js or {}).get("data", []) or []:
        if len(row) >= 4:
            out.append({"src": "證交所", "id": f"twse-{row[3]}", "title": str(row[1]).strip(),
                        "url": TWSE_NEWS_PAGE, "date": str(row[2])})
    return out


def relevant(title: str) -> bool:
    return any(k in title for k in KEYWORDS) and not any(x in title for x in EXCLUDE)


def item_date(it: dict):
    """'Sat, 21 Nov 2026 00:00:00 GMT' 或民國 '115年11月20日' → date；解析不了回 None。"""
    d = it.get("date") or ""
    m = re.search(r"(\d{2,3})年(\d{1,2})月(\d{1,2})日", d)
    try:
        if m:
            return datetime(int(m.group(1)) + 1911, int(m.group(2)), int(m.group(3))).date()
        return datetime.strptime(d[5:16], "%d %b %Y").date()
    except Exception:
        return None


def recent(it: dict, today=None) -> bool:
    d = item_date(it)
    today = today or datetime.now(TZ).date()
    return d is None or (today - d).days <= MAX_AGE_DAYS


def _fetch() -> list[dict]:
    items = []
    hdr = {"User-Agent": "Mozilla/5.0"}
    try:
        r = requests.get(FSC_RSS, headers=hdr, timeout=15)
        r.encoding = "utf-8"
        items += parse_fsc_rss(r.text)
    except Exception as e:
        logger.warning(f"[RegWatch] 金管會 RSS 失敗: {e}")
    try:
        items += parse_twse(requests.get(TWSE_NEWS, headers=hdr, timeout=15).json())
    except Exception as e:
        logger.warning(f"[RegWatch] 證交所新聞失敗: {e}")
    return items


def check(items: list[dict] | None = None, notify=None) -> list[dict]:
    """抓公告 → 新且相關的發通知並存檔。回傳這次的新相關公告。"""
    items = _fetch() if items is None else items
    if not items:
        return []
    raw = _load("reg_watch_seen.json", None)
    # 舊格式（list，上限 500 會重發舊公告）→ 這次只記錄不通知，之後用新格式
    bootstrap = not isinstance(raw, dict)
    seen_list = list(raw.get("ids", [])) if isinstance(raw, dict) else []
    seen = set(seen_list)
    new = [it for it in items if it["id"] not in seen]
    hits = [] if bootstrap else [it for it in new if relevant(it["title"]) and recent(it)]
    if notify is None:
        from utils.telegram_notify import send
        notify = lambda m, k: send(m, key=k, cooldown=86400)
    from trader.day_trader import SHORT_RESTRICT_MODE
    for it in hits:
        logger.warning(f"[RegWatch] 📢 {it['src']} {it['date']} {it['title']}")
        notify(f"📢 <b>{it['src']}公告（可能影響交易規則）</b>\n{html.escape(it['title'])}\n{it['date']}\n"
               f"{html.escape(it['url'])}\n目前限空設定 SHORT_RESTRICT_MODE={SHORT_RESTRICT_MODE}", it["id"])
    if hits:
        log = _load("reg_watch_log.json", [])
        stamp = datetime.now(TZ).isoformat(timespec="seconds")
        log += [{**it, "seen_at": stamp} for it in hits]
        _dump("reg_watch_log.json", log[-_MAX_SEEN:])
    _dump("reg_watch_seen.json", {"v": 2, "ids": (seen_list + [it["id"] for it in new])[-_MAX_SEEN:]})
    return hits
