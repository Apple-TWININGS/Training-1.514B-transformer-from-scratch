# -*- coding: utf-8 -*-
"""用 Dolly-15k（部分下载）造英文 QA，格式对齐 v7 的 english_qa（2026-11-21）"""
import collections
import json
import os
import pathlib
import random

SRC = pathlib.Path(os.environ.get("DOLLY", "/root/autodl-tmp/sft/dolly15k_full.jsonl"))
OUT = pathlib.Path("/root/autodl-tmp/sft/english_qa_dolly.jsonl")
V7 = pathlib.Path("/root/autodl-tmp/sft/v7.jsonl")

# ① 看现有 english_qa 用什么格式
shown = 0
with V7.open(encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r.get("tag") == "english_qa":
            print("现有格式 prompt:", str(r.get("prompt"))[:80].replace("\n", " | "))
            print("           answer:", str(r.get("answer"))[:60].replace("\n", " "))
            shown += 1
            if shown >= 3:
                break

# ② 读 dolly（跳过最后一行不完整的）
rows, bad = [], 0
for line in SRC.read_text(encoding="utf-8", errors="replace").splitlines():
    try:
        rows.append(json.loads(line))
    except Exception:
        bad += 1
print(f"\ndolly 可用 {len(rows)} 条（坏行 {bad}）")
print("类别:", collections.Counter(r.get("category") for r in rows).most_common())

# ③ 按类别抽样，控制答案长度
CAP = {"open_qa": 900, "general_qa": 850, "closed_qa": 550, "brainstorming": 450,
       "classification": 350, "information_extraction": 280, "summarization": 220,
       "creative_writing": 150}
picked = collections.defaultdict(list)
for r in rows:
    c = r.get("category")
    if c not in CAP:
        continue
    q = (r.get("instruction") or "").strip()
    a = (r.get("response") or r.get("answer") or "").strip()
    ctx = (r.get("context") or "").strip()
    if not q or not a or len(a) < 2 or len(a) > 500:
        continue
    if c == "closed_qa" and not ctx:
        continue
    if len(picked[c]) >= CAP[c]:
        continue
    if c == "closed_qa":
        prompt = f"{q}\nContext: {ctx}"
    else:
        prompt = q
    picked[c].append({"prompt": prompt, "answer": a, "tag": "english_qa", "src": "dolly15k"})

final = []
for c, rs in picked.items():
    random.Random(hash(c) % 1000).shuffle(rs)
    final += rs
random.Random(20261121).shuffle(final)
OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in final), encoding="utf-8")
print(f"\n产出 {len(final)} 条 → {OUT}")
for c, rs in picked.items():
    print(f"  {c}: {len(rs)}")
