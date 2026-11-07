# -*- coding: utf-8 -*-
"""看历史 SFT 的 kind / source / subject 分类，判断有没有"非虚构"部分可用。"""
import json
import pathlib
import random
from collections import Counter

SRC = pathlib.Path(r"E:\模型权重备份\语料")
OUT = pathlib.Path("D:/_work/hist_sft_kinds.md")

#: 取最新/最大的两份：sft-qa5-v7（最新序号）与 sft-merged（合并版）
cands = [SRC / "sft-qa5-v7.json", SRC / "sft-merged.json", SRC / "sft-qa5-r23.json"]
out = ["# 历史 SFT 分类体检\n"]

for p in cands:
    if not p.is_file():
        continue
    d = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
    arr = d["sft"] if isinstance(d, dict) else d
    out.append("\n## %s（%d 条）\n" % (p.name, len(arr)))
    for f in ("kind", "source", "subject"):
        c = Counter(str(x.get(f, "?"))[:26] for x in arr)
        out.append("- `%s` 取值 %d 种 · 前 10：%s"
                   % (f, len(c), dict(c.most_common(10))))
    #: 每个 kind 抽一条
    bykind = {}
    for x in arr:
        k = str(x.get("kind", "?"))
        if k not in bykind:
            bykind[k] = x
        if len(bykind) >= 8:
            break
    out.append("\n### 各 kind 抽样\n")
    for k, x in list(bykind.items())[:8]:
        pr = str(x.get("prompt", "")).replace("\n", " ")[:110]
        an = str(x.get("answer", "")).replace("\n", " ")[:150]
        out.append("**%s**\n- P：%s\n- A：%s\n" % (k, pr, an))

OUT.write_text("\n".join(out), encoding="utf-8")
print("写出", OUT)
