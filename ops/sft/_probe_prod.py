# -*- coding: utf-8 -*-
"""只读探测生产版 SFT: 结构 / 条数 / tag 分布 / 完整性"""
import json
import hashlib
import sys
from collections import Counter

PATH = sys.argv[1]


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


print("path:", PATH)
print("md5:", md5(PATH))
raw = open(PATH, "rb").read()
print("bytes:", len(raw))
print("head:", raw[:120])
print("tail:", raw[-120:])
try:
    d = json.loads(raw.decode("utf-8"))
    ok = True
except Exception as e:
    ok = False
    print("JSON ERROR:", type(e).__name__, e)
print("valid_json:", ok)
if ok:
    print("top_keys:", list(d.keys()))
    rows = d["sft"]
    print("rows:", len(rows))
    keys = Counter(tuple(sorted(r.keys())) for r in rows)
    print("row_keys:", keys.most_common(5))
    tags = Counter(r.get("tag") for r in rows)
    print("n_tags:", len(tags))
    for k, v in tags.most_common(40):
        print("  %-22s %7d %5.2f%%" % (k, v, 100.0 * v / len(rows)))
    bad = [i for i, r in enumerate(rows)
           if not isinstance(r.get("prompt"), str) or not isinstance(r.get("answer"), str)
           or not r.get("prompt", "").strip() or not r.get("answer", "").strip()]
    print("bad_or_empty_rows:", len(bad), bad[:10])
