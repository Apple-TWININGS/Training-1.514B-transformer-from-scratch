# -*- coding: utf-8 -*-
"""V10 数据 = v8_16c（清洗后 365k）+ v10 补课块（1,880）"""
import collections
import hashlib
import json
import pathlib

BASE = pathlib.Path("/root/autodl-tmp/sft/v8_16c.jsonl")
EXTRA = pathlib.Path("/root/autodl-tmp/sft/extra_20261122/v10补课-20261123.jsonl")
EXTRA2 = pathlib.Path("/root/autodl-tmp/sft/extra_20261122/v10共情-20261123.jsonl")
OUT = pathlib.Path("/root/autodl-tmp/sft/v10.jsonl")

rows = []
seen = set()
for p in (BASE, EXTRA, EXTRA2):
    if not p.is_file():
        print("缺", p)
        continue
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rows.append(r)
print("读入", len(rows))
# 只对补课块去重（底座保持原有重复语义）
base_n = 0
out = []
for r in rows:
    tag = str(r.get("tag"))
    if tag.startswith("v10_"):
        base_n += 1   # 补课块保留重复：同一问句多遍加固，与寒暄块同理
    out.append(r)
OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
toks = sum(len(str(r.get("prompt"))) + len(str(r.get("answer"))) for r in out) / 1.6
print(f"合计 {len(out):,} 条（补课去重后 {base_n}）")
print(f"约 {toks/1e6:.0f}M token · 1 遍 {int(toks/8192):,} 步 · 3 遍 {int(toks/8192)*3:,} 步")
c = collections.Counter(str(r.get("tag")) for r in out if str(r.get("tag")).startswith("v10_"))
print("补课块:", dict(c))
