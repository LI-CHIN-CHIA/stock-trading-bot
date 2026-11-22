"""法規公告追蹤：解析、關鍵字、去重。"""
import utils.reg_watch as rw

RSS = """<rss><channel><item><title><![CDATA[為維護市場交易秩序，金管會宣布「全面禁止平盤以下放空」等5項措施]]></title>
<pubDate>Sat, 21 Nov 2026 00:00:00 GMT</pubDate>
<link><![CDATA[https://www.fsc.gov.tw/ch/home.jsp?id=96&amp;dataserno=202611210001&amp;dtable=News]]></link></item>
<item><title><![CDATA[金管會表揚公平待客績優業者]]></title><pubDate>x</pubDate><link>https://x?dataserno=202611200002</link></item>
</channel></rss>"""


def test_parse_and_filter_and_dedup(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    items = rw.parse_fsc_rss(RSS) + rw.parse_twse({"data": [[1, "證交所調整當沖交易制度", "115年11月22日", "abc", ""]]})
    assert items[0]["id"] == "fsc-202611210001" and "&amp;" not in items[0]["url"]
    sent = []
    hits = rw.check(items, notify=lambda m, k: sent.append(k))
    assert [h["id"] for h in hits] == ["fsc-202611210001", "twse-abc"]     # 表揚那則不相關
    assert rw.check(items, notify=lambda m, k: sent.append(k)) == []        # 已看過不重發
    assert len(sent) == 2
