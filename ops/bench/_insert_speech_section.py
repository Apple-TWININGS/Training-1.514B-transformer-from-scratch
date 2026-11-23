# -*- coding: utf-8 -*-
"""往 README.md 插一节「说话 + 书信」子表（不属 610，单独一把尺子）。"""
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
d = json.loads((ROOT / "docs/bench/speech1123.json").read_text(encoding="utf-8"))


def pretty(n: str) -> str:
    return (n.replace("_cpu", "").replace("_s16recipe", " (s16 recipe)")
            .replace("_chatpatch", " + chatpatch").replace("_patch", " + patch"))


rows = d["rows"]
table = ["| Arm | Empathy | Off-topic | Robotic | Orality 0–1 | Letters |",
         "|---|---|---|---|---|---|"]
for k, v in sorted(rows.items(),
                   key=lambda kv: (-((kv[1].get("chat37") or {}).get("empathy") or 0),
                                   -((kv[1].get("letter30") or {}).get("ok") or 0))):
    c = v.get("chat37") or {}
    l = v.get("letter30") or {}
    letters = f"{l['ok']}/{l['n']}" if l else "—"
    table.append(f"| {pretty(k)} | {c.get('empathy', '—')}% | {c.get('off_topic', '—')}% | "
                 f"{c.get('bot', '—')}% | {c.get('oral', '—')} | {letters} |")

section = """
## Speech & letters — the other two rulers (not part of the 610)

Score on the 610 suite says nothing about whether the model *talks like a person*. Two small,
separate rulers cover that, and they are deliberately **not** folded into the 610:

* **Chat 37 (heuristic)** — greetings / emotional disclosure / follow-ups / vague requests /
  boundaries. Four numbers: **empathy hit-rate** (higher better), **off-topic** and **robotic
  phrasing** (lower better), **orality 0–1** (colloquial density, higher better).
* **Letters 30 (structural)** — leave requests, apologies, complaints, recommendations.
  Checked mechanically: salutation · sign-off · required elements · length · no invented private data.
  Fraction passed out of 30.

""" + "\n".join(table) + """

**What moved.** Empathy went **16.7% (v8.15) → 50.0% (V9)** after removing 167 "laughing at bad
news" pairs and 2,819 filler "haha" lines — the biggest behavioural win of the week, and it went
*up* while the knowledge score went down, so it is a real trade, not noise. **Letters did not move
at all: 0–2 out of 30 everywhere.** The model either refuses ("请假属于违法") or writes a paragraph
with no salutation and no sign-off. That is why V10 adds 300 hard-structured letters — before, no
amount of "be more human" data could teach a fixed layout.

Neither column converts into 610 points, and neither is judged by an LLM: the chat numbers are
regex heuristics (they reward colloquial filler), the letter numbers are structural checks.
Regenerate with `python ops/bench/_build_speech.py`.

"""

txt = README.read_text(encoding="utf-8")
anchor = "## At a glance"
i = txt.index(anchor)
txt = txt[:i] + section + txt[i:]
README.write_text(txt, encoding="utf-8")
print("README 说话/书信节已插入")
