# -*- coding: utf-8 -*-
"""V10 重配比：以 v8_15 为底座（保住知识/领域），只加需要的。

  · 底座 v8_15（329,933，知识/领域未被稀释）
  · english ×2
  · tool 专项 +5,000
  · v10 补课块（书信/创作/抗幻觉/格式/安全）
  · v10 共情块 300
  · 蒸馏暂不混（等质检）
  · code_exec **不再 ×2**
"""
import collections
import hashlib
import json
import pathlib
import random

BASE = pathlib.Path("/root/autodl-tmp/sft/v8_15.jsonl")
EXTRA = [pathlib.Path("/root/autodl-tmp/sft/extra_20261122/v10补课-20261123.jsonl"),
         pathlib.Path("/root/autodl-tmp/sft/extra_20261122/v10共情-20261123.jsonl")]
TECH = pathlib.Path("/root/autodl-tmp/sft/_tech")
OUT = pathlib.Path("/root/autodl-tmp/sft/v10.jsonl")
RND = random.Random(20261123)

rows = []
seen = set()
for line in BASE.open(encoding="utf-8"):
    if not line.strip():
        continue
    r = json.loads(line)
    tag = str(r.get("tag") or "")
    h = hashlib.sha1((str(r.get("prompt")) + "\x00" + str(r.get("answer"))).encode()).hexdigest()
    if h in seen:
        continue
    seen.add(h)
    rows.append(r)
    if tag.startswith("english"):
        rows.append(r)          # 英语 ×2
print("底座（去重后）", len(rows))

# tool 专项 +5k
tool = []
for f in ("tool_args.jsonl", "tool_multistep.jsonl", "tool_seq.jsonl",
          "tool_state.jsonl", "tool_no_call.jsonl", "tool_refuse.jsonl"):
    p = TECH / f
    if p.is_file():
        tool += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
RND.shuffle(tool)
n_tool = 0
for r in tool:
    if n_tool >= 5000:
        break
    h = hashlib.sha1((str(r.get("prompt")) + "\x00" + str(r.get("answer"))).encode()).hexdigest()
    if h in seen:
        continue
    seen.add(h)
    rows.append({"prompt": r.get("prompt"), "answer": r.get("answer"), "tag": "v10_tool_boost"})
    n_tool += 1
print("tool +", n_tool)

# 补课块（保留重复）
n_extra = 0
for p in EXTRA:
    if not p.is_file():
        continue
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
            n_extra += 1
print("补课块 +", n_extra)

OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
toks = sum(len(str(r.get("prompt"))) + len(str(r.get("answer"))) for r in rows) / 1.6
print(f"合计 {len(rows):,} 条 · {toks/1e6:.0f}M token · 1 遍 {int(toks/8192):,} 步 · 2 遍 {int(toks/8192)*2:,} 步")
