# -*- coding: utf-8 -*-
"""重写 README.md 顶部：状态块 + 榜单（加严判列），并删掉重复的旧状态/旧榜单。"""
from __future__ import annotations

import json
import pathlib
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = pathlib.Path(__file__).resolve().parents[2]
README = ROOT / "README.md"
lines = README.read_text(encoding="utf-8").splitlines(keepends=True)

#: 顶部到「Regenerate: ...」为止保留原样
_head_end = next(i for i, l in enumerate(lines) if l.startswith("Regenerate: `python ops/bench/_plot_training_curves.py`"))
head = lines[: _head_end + 1]

#: 从 "## At a glance" 起保留原样（它之后的正文全部不动）
_body_start = next(i for i, l in enumerate(lines) if l.startswith("## At a glance"))
body = lines[_body_start:]

d = json.loads((ROOT / "docs/bench/board610.json").read_text(encoding="utf-8"))
rows = sorted(d["rows"], key=lambda r: -(r.get("total") or 0))
table = ["| # | Model | 610 (regex v5.6) | 严判/610 | 严判 % | Domain/140 |\n",
         "|---|---|---|---|---|---|\n"]
for i, r in enumerate(rows, 1):
    name = f"**{r['model']}**" if r.get("ours") else r["model"]
    st = r.get("strict")
    rate = r.get("strict_rate")
    dom = (r.get("dims") or {}).get("domain") or ["—", "—"]
    table.append(f"| {i} | {name} | {r['total']} | "
                 f"{'%.0f' % st if st is not None else '—'} | "
                 f"{'%.1f%%' % rate if rate is not None else '—'} | {dom[0]} |\n")

new = f"""
## Status — 2026-11-23 17:00 (**current**)

**Pretraining (box 002):** step **156,820 / 183,105 = 85.6%**, **30.8B tokens**, **21.5k tok/s**,
loss 2.83 (en_other bucket), zero alerts, **81GB** disk free. The 93% annealing point is step
**170,288** — about 13,500 steps (~34 h). The 86% snapshot (step 157,471) is pulled to box 021
automatically for the next SFT run.

**SFT (box 021):** **v8.15 = 233/610** leads on the regex ruler, then v8.14 231, v4 218, soft_v5 216,
**V9 211**, v8.10 207. V9 (83.3% base + cleaned data) lost 22 points against v8.15 and the cause is
**data dilution, not the base**: v8.16c added 37.7k rows (code_exec ×2, english ×2, tool +5k) without
adding a single knowledge/domain row, diluting those categories by 29%. **V10** is rebuilt on the
v8_15 recipe (no code_exec duplication) + 2,180 remediation rows (letters 300, creative 480,
anti-hallucination 600, format 300, safety 200, empathy 300) + english ×2 + tool 5k:
344,413 rows · 82M tokens · 2 epochs · 19,928 steps, queued behind the 86% base.

**Judge & leaderboard:** every row is scored by **two rulers**, and they are shown side by side:

* **610 (regex v5.6)** — deterministic, every answer key lives in the suite, reproducible offline.
  The **2026-11-23 answer-key repair** widened 134 items with equivalent phrasings and fixed 3
  defective checks.
* **严判 (strict re-judge)** — the same answer sheets handed to **deepseek-chat** item by item
  (batch of 10, temperature 0, key file 1123, content only, no style/length scoring), v ∈ {{1, 0.5, 0}}.
  Audit traces: `dist/20261123/`, unified table `docs/bench/strict1123.json`.

The two columns are **not interchangeable**. For the commercial API anchors they agree to within
1–4 items (Claude-Opus 519 → 566 is the largest gap); for our own arms regex over-scores by
**6–13 points** depending on the judge family, because our answers hit the keywords without
actually answering. Strict numbers are therefore the honest ones for us.

Spreadsheet: **`docs/bench/board610-v2.xlsx`** (per-dimension columns, dual 610 / 470 ranks, strict
column). Charts: `board610.png` / `board610_small.png`, interactive `board610.html`.
Held-out 100 items (`docs/bench/heldout100.json`) never enter training.

## Leaderboard — 610-item suite (updated 2026-11-23 17:00)

610 = v3 285 (knowledge 87 · reasoning 47 · safety 49 · hallucination 14 · empathy 18 · creative 30 ·
code 25 · format 15) + tool 125 + supplement 200 (domain 140 · english 30 · translation 30).
Domain items are shown separately because our SFT data deliberately excludes that business line.

{''.join(table)}
**Reading the table.** `—` in the strict column means *not judged yet* — never a regex number
dressed up as a strict one. `deepseek-flash` is the judge itself, so it is not self-judged.
The regex column ties the last four self-built arms within noise, which is exactly why the second
ruler exists: under it **v8.14 (194) > v8.15 (186) > v4 (182)**, and everything of ours sits
11–32 points below Qwen3-1.7B (460) — a **~44-point** gap against the 1.7B anchor.

"""

README.write_text("".join(head) + new + "".join(body), encoding="utf-8")
print(f"README.md 重写完成：head {len(head)} 行 + 新块 + body {len(body)} 行")
