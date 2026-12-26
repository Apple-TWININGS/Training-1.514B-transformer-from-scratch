# -*- coding: utf-8 -*-
"""把 bench_patch_v1.json 应用到原始卷，生成 *.v2.json（原始卷不动，历史分数可比）。

用法：
  python ops/eval/_apply_bench_patch.py [--dry]
输出：
  docs/bench/bench300-v3.v2.json
  docs/bench/bench_final.v2.json
"""
import json
import pathlib
import sys

ROOT = pathlib.Path("<HOME>/repo")
PATCH = ROOT / "ops/eval/bench_patch_v1.json"
BENCH = ROOT / "docs/bench"
DRY = "--dry" in sys.argv

patch = json.loads(PATCH.read_text(encoding="utf-8"))
meta = patch.pop("_meta", {})

for name, repl in patch.items():
    if not repl:
        continue
    src = BENCH / (name + ".json")
    d = json.loads(src.read_text(encoding="utf-8"))
    by_id = {str(it.get("id")): it for it in d}
    hit, miss = [], []
    for k, new in repl.items():
        if k in by_id:
            old = by_id[k]
            idx = d.index(old)
            d[idx] = new
            hit.append(k)
        else:
            miss.append(k)
    print("%-14s 替换 %d 道：%s" % (name, len(hit), ",".join(hit)))
    if miss:
        print("  ⚠️ 原卷里没找到：%s" % ",".join(miss))
    out = BENCH / (name + ".v2.json")
    if DRY:
        print("  (dry) 应写出 %s" % out)
    else:
        out.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        print("  写出 %s（%d 条）" % (out, len(d)))

print("\n改了什么：")
for c in meta.get("changes", []):
    print("  ·", c)
