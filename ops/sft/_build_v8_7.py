# -*- coding: utf-8 -*-
"""v8.7 = v8.6（去掉镍铁/象屿/印尼/公司制度）+ 北京生活与通识块（×10）"""
import collections
import json
import pathlib

SRC = pathlib.Path("/root/autodl-tmp/sft/v8_6.jsonl")
EXTRA = pathlib.Path("/root/autodl-tmp/sft/beijing_extra.jsonl")
OUT = pathlib.Path("/root/autodl-tmp/sft/v8_7.jsonl")
REP = 10

rows = [json.loads(x) for x in SRC.read_text(encoding="utf-8").splitlines() if x.strip()]
extra = [json.loads(x) for x in EXTRA.read_text(encoding="utf-8").splitlines() if x.strip()]
print(f"v8.6 {len(rows):,} 条 · 北京/通识 {len(extra):,} 条 ×{REP}")

out = rows + extra * REP
import random  # noqa: E402
random.Random(20261122).shuffle(out)

L = sorted(len(str(r.get("answer") or "")) for r in out)
toks = sum(len(str(r.get("prompt") or r.get("answer") or "")) for r in out) / 1.6
steps = int(toks * 1.2 / (8 * 1024))
print(f"合计 {len(out):,} · 答案中位 {L[len(L)//2]} 字 · 估算 {toks/1e6:.0f}M token · 步数 {steps:,}")
tags = collections.Counter(str(r.get("tag") or "?") for r in out)
for t in ("beijing_food", "beijing_transport", "beijing_univ", "beijing_culture",
          "beijing_life", "recipe", "llm", "hardware", "physics", "astronomy"):
    print(f"  {t:<18}{tags.get(t, 0):>7,}")
OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
print(f"→ {OUT}（{OUT.stat().st_size/1e6:.0f} MB）")
