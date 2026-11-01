"""可行性验证：能否从中文维基拉到干净的北京地铁线路/车站结构。

只做读取与解析，不生成任何数据。目的是确认「北京城市知识 SFT」有可靠数据源，
而不是靠我编。
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request

API = "https://zh.wikipedia.org/w/api.php"
UA = {"User-Agent": "dsh-corpus-research/1.0 (project research; contact: local)"}


def get(params: dict) -> dict:
    q = urllib.parse.urlencode({**params, "format": "json"})
    req = urllib.request.Request(f"{API}?{q}", headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    #: 1) 列出「北京地铁」相关条目标题
    d = get({"action": "query", "list": "search", "srsearch": "北京地铁 线路 车站",
             "srlimit": 15})
    hits = d.get("query", {}).get("search", [])
    print(f"搜索结果 {len(hits)} 条：")
    for h in hits[:10]:
        print(f"  {h['title']}")

    #: 2) 取主条目的纯文本，看结构是否可解析
    title = hits[0]["title"] if hits else "北京地铁"
    d2 = get({"action": "query", "prop": "extracts", "explaintext": 1,
              "titles": title, "redirects": 1})
    pages = d2.get("query", {}).get("pages", {})
    text = next(iter(pages.values())).get("extract", "") if pages else ""
    print(f"\n条目《{title}》正文 {len(text):,} 字")
    #: 找线路与车站线索
    lines = re.findall(r"(\d+号线|[\u4e00-\u9fff]{1,4}线)", text)
    from collections import Counter
    print("线路名出现频次（前 12）：", Counter(lines).most_common(12))
    m = re.search(r"共有?(\d+)座车站", text) or re.search(r"(\d+)座车站", text)
    print("车站总数线索：", m.group(0) if m else "未找到")
    print("\n正文前 300 字：")
    print("  " + text[:300].replace("\n", " "))

    #: 3) 取一条具体线路的站点表（试 2 号线，条目通常有列表）
    d3 = get({"action": "query", "prop": "extracts", "explaintext": 1,
              "titles": "北京地铁2号线", "redirects": 1})
    p3 = d3.get("query", {}).get("pages", {})
    t3 = next(iter(p3.values())).get("extract", "") if p3 else ""
    print(f"\n《北京地铁2号线》{len(t3):,} 字")
    st = re.findall(r"[\u4e00-\u9fff]{2,6}站", t3)
    print(f"  能抽到「XX站」{len(st)} 次，前 15 个：{st[:15]}")


if __name__ == "__main__":
    main()
