"""法規公告追蹤：解析、關鍵字、排除個股例行公告、去重、首次啟動不洗版。"""
import json
from datetime import date
import utils.reg_watch as rw

RSS = """<rss><channel><item><title><![CDATA[為維護市場交易秩序，金管會宣布「全面禁止平盤以下放空」等5項措施]]></title>
<pubDate>Sat, 21 Nov 2026 00:00:00 GMT</pubDate>
<link><![CDATA[https://www.fsc.gov.tw/ch/home.jsp?id=96&amp;dataserno=202611210001&amp;dtable=News]]></link></item>
<item><title><![CDATA[金管會表揚公平待客績優業者]]></title><pubDate>Fri, 20 Nov 2026 00:00:00 GMT</pubDate><link>https://x?dataserno=202611200002</link></item>
</channel></rss>"""
TW = {"data": [[1, "證交所調整當沖交易制度", "115年11月22日", "abc", ""],
               [2, "大東電業廠股份有限公司上市股票自本(115)年11月20日起得為融資融券交易", "115年11月20日", "x1", ""],
               [3, "證交所調整融券制度", "115年06月05日", "old", ""]]}


def _items():
    return rw.parse_fsc_rss(RSS) + rw.parse_twse(TW)


def test_parse_dates():
    it = _items()
    assert it[0]["id"] == "fsc-202611210001" and "&amp;" not in it[0]["url"]
    assert rw.item_date(it[0]) == date(2026, 11, 21) and rw.item_date(it[2]) == date(2026, 11, 22)


def test_bootstrap_silent_then_only_new_relevant(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setattr(rw, "recent", lambda it, today=None: rw.item_date(it) >= date(2026, 11, 10))
    sent = []
    assert rw.check(_items()[:1], notify=lambda m, k: sent.append(k)) == [] and sent == []   # 首次：只記錄
    hits = rw.check(_items(), notify=lambda m, k: sent.append(k))
    assert [h["id"] for h in hits] == ["twse-abc"]      # 不相關/個股例行/太舊 都不通知
    assert rw.check(_items(), notify=lambda m, k: sent.append(k)) == []
    assert sent == ["twse-abc"]


def test_old_list_format_bootstraps(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    (tmp_path / "reg_watch_seen.json").write_text(json.dumps(["fsc-1"]))
    assert rw.check(_items(), notify=lambda m, k: None) == []
    assert json.loads((tmp_path / "reg_watch_seen.json").read_text())["v"] == 2
