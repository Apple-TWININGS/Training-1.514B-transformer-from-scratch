# -*- coding: utf-8 -*-
"""清掉 README 里 610 榜的两大节（§6.1 跨模型尺、§6.2 500M 消融），换成一段指引。"""
from __future__ import annotations

import pathlib
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = pathlib.Path(__file__).resolve().parents[2]
p = ROOT / "README.md"
t = p.read_text(encoding="utf-8")

STUB = """### 6.1 Model comparison — archived (2026-11-23)

The former cross-model ruler (610 items: v3 285 + tool 125 + supplement 200) and the 500M
post-training ablation that was measured on it have been **retired and archived** under
`docs/_archive-610-20261123/`. They are kept for provenance only: across three rubrics the same
answers moved by 10+ points, so the ranking was measuring the judge, not the model.

What replaced them: the behavioural pair in the "Speech & letters" section above — chat-37
(empathy / off-topic / robotic / orality) and letters-30 (structural checks).

"""

a = t.index("### 6.1 Cross-model capability ruler")
b = t.index("### 6.3 English corpus")
t = t[:a] + STUB + t[b:]
p.write_text(t, encoding="utf-8")

# 中文版同样处理（若存在对应节）
pz = ROOT / "README.zh.md"
if pz.is_file():
    tz = pz.read_text(encoding="utf-8")
    import re
    m = re.search(r"^#+ .*?(跨模型|610).*?$", tz, re.M)
    print("zh 里第一个 610 相关标题:", m.group(0)[:60] if m else "无")

print("README.md 已删 §6.1/§6.2；剩余 610 提及:", t.count("610"))
for i, l in enumerate(t.splitlines(), 1):
    if "610" in l:
        print(i, "|", l[:100])
