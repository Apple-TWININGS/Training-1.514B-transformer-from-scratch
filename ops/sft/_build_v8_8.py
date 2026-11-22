# -*- coding: utf-8 -*-
"""v8.8（2026-11-22）：删掉关务（含印尼贸易线）+ 补「北京生活 300 / 城市 / 公司 / 商场 / 美食」。
两块手写语料：docs/sft/北京与通识-20261122.jsonl、docs/sft/城市公司美食-20261122.jsonl
"""
from __future__ import annotations

import collections
import json
import pathlib
import re

BASE = pathlib.Path("/root/autodl-tmp/sft/v8_7.jsonl")
OUT = pathlib.Path("/root/autodl-tmp/sft/v8_8.jsonl")
BLOCKS = [pathlib.Path("/root/autodl-tmp/sft/beijing_extra.jsonl"),
          pathlib.Path("/root/autodl-tmp/sft/city_company_extra.jsonl")]
TARGET_ADD = 1550  #: 补齐被删的关务条数


def fix_prompt(q: str) -> str:
    """把坏格式（'\\n答' / '\\n答:' ）统一成 '问：…\\n答：'"""
    q = str(q or "").strip()
    q = re.sub(r"\n答[:：]?$", "", q)
    q = re.sub(r"\n答[:：]?", "", q)
    if not q.startswith("问："):
        q = "问：" + q
    return q + "\n答："


extra, bad = [], 0
seen = set()
for p in BLOCKS:
    if not p.exists():
        print("缺", p)
        continue
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            bad += 1
            continue
        r["prompt"] = fix_prompt(r.get("prompt"))
        k = (r["prompt"] + r["answer"])[:180]
        if k in seen or not r.get("answer"):
            continue
        seen.add(k)
        extra.append(r)
print(f"手写块 {len(extra)} 条（坏行 {bad}）· 按 tag 分布: {dict(collections.Counter(r['tag'] for r in extra).most_common(8))}")

rows = []
drop_customs = 0
for line in BASE.open(encoding="utf-8"):
    line = line.strip()
    if not line:
        continue
    r = json.loads(line)
    if "customs_trade" in str(r.get("tag") or ""):
        drop_customs += 1
        continue
    rows.append(r)
print(f"v8.7 {len(rows):,} 条（删关务 {drop_customs:,}）")

rep = max(1, TARGET_ADD // max(1, len(extra)))
add = extra * rep
print(f"补 {len(extra)} 条 ×{rep} = {len(add)} 条")
out = rows + add
import random  # noqa: E402
random.Random(20261122).shuffle(out)

L = sorted(len(str(r.get("answer") or "")) for r in out)
toks = sum(len(str(r.get("prompt") or r.get("answer") or "")) for r in out) / 1.6
steps = int(toks * 1.2 / (8 * 1024))
print(f"合计 {len(out):,} · 答案中位 {L[len(L)//2]} 字 · 估算 {toks/1e6:.0f}M token · 步数 {steps:,}")
OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
print(f"→ {OUT}（{OUT.stat().st_size/1e6:.0f} MB）")
