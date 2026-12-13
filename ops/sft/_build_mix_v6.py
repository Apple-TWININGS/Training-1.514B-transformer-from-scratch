# -*- coding: utf-8 -*-
"""构建 mix_v6：长答为主、短答降权（2026-12-13）

- 基础：mix_v5.factfix.jsonl（已事实修复）
- 把事实型短答（<=200 字）重打 tag=short_know（训练时降权）
- 追加 long_regen（新造结构化长答）
"""
from __future__ import annotations
import json, pathlib, collections

S = pathlib.Path("/root/autodl-tmp/sft")
FACT_TAGS = {"knowledge", "know", "wikidata", "k12", "domain_oss", "domain_policy"}
rows = []
for line in (S / "mix_v5.factfix.jsonl").read_text(encoding="utf-8", errors="ignore").splitlines():
    if not line.strip():
        continue
    d = json.loads(line)
    if d.get("tag") in FACT_TAGS and len(str(d.get("answer") or "")) <= 200:
        d["tag"] = "short_know"
    rows.append(d)
base_n = len(rows)

regen = 0
p = S / "long_regen_5k.jsonl"
if p.exists():
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.strip():
            rows.append(json.loads(line)); regen += 1

out = S / "mix_v6.jsonl"
with out.open("w", encoding="utf-8") as f:
    for d in rows:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
cnt = collections.Counter(d.get("tag") for d in rows)
print("rows", len(rows), "| base", base_n, "| regen", regen)
for k, v in cnt.most_common(15):
    print(f"  {k:16s} {v}")
