# -*- coding: utf-8 -*-
"""量一下 books_v5 / dl_wiki_zh 的掩码错位有多严重。"""
import json
import pathlib

import numpy as np

MASKS = pathlib.Path("/root/v21/masks")
NEW = pathlib.Path("/root/autodl-tmp/corpus-v21")
V20 = pathlib.Path("/root/autodl-tmp/corpus-v20")


def shards(p):
    for root in (NEW, V20):
        d = root / p
        if d.is_dir():
            ss = [b for b in sorted(d.glob("*.bin")) if b.stat().st_size > (1 << 20)]
            if ss:
                return d, ss
    return None, []


for prof in ("books_v5", "dl_wiki_zh"):
    d, ss = shards(prof)
    print("=" * 70)
    print("%s · 分片 %d · 目录 %s" % (prof, len(ss), d))
    for name in ("keep.npy", "dedup_keep.npy"):
        f = MASKS / prof / name
        if not f.is_file():
            continue
        m = np.load(f)
        print("  %-14s 长度 %d · 保留 %.2f%%（%d）" % (name, len(m), 100 * m.mean(), m.sum()))
    off = MASKS / prof / "offsets.json"
    if off.is_file():
        o = json.loads(off.read_text(encoding="utf-8"))
        print("  offsets.json mode = %s" % o.get("mode"))
        tot = 0
        for k, v in list(o.get("shards", {}).items())[:3]:
            print("     例: %s docs=%s offset=%s" % (k, v.get("docs"), v.get("offset")))
        tot = sum(v.get("docs", 0) for v in o.get("shards", {}).values())
        print("     分片篇数合计 = %d" % tot)
    else:
        print("  offsets.json 缺失")
