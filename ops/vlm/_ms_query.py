# -*- coding: utf-8 -*-
"""魔塔数据集搜索（可用接口：/api/v1/dolphin/datasets?Query=<kw>）

用法：python ops/vlm/_ms_query.py "关键词" [more keywords...]
"""
import json
import sys
import urllib.parse
import urllib.request

API = "https://modelscope.cn/api/v1/dolphin/datasets"
UA = "Mozilla/5.0 Chrome/124"


def search(kw, page_size=15):
    q = urllib.parse.urlencode({"Query": kw, "PageSize": page_size, "PageNumber": 1})
    req = urllib.request.Request(f"{API}?{q}", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        d = json.loads(r.read().decode())
    data = d.get("Data") or []
    if isinstance(data, dict):
        data = data.get("Datasets") or data.get("Items") or []
    return data, d.get("TotalCount")


def main(kws):
    for kw in kws:
        try:
            items, total = search(kw)
        except Exception as e:                   # noqa: BLE001
            print(f"=== {kw}: ERR {type(e).__name__} {str(e)[:80]}")
            continue
        print(f"\n=== {kw}  (总 {total:,}) ===")
        for it in items:
            rid = f"{it.get('Namespace')}/{it.get('Name')}"
            desc = str(it.get("Description") or "")[:60].replace("\n", " ")
            size = (it.get("FileSize") or 0) / 2**30
            print(f"  {size:8.1f}GiB  {str(it.get('License'))[:12]:12s} DL:{it.get('Downloads', 0):>8}  {rid}  {desc}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["llava"])
