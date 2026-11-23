# -*- coding: utf-8 -*-
"""往 README.zh.md 插一节「说话 37 + 书信 30」。"""
from __future__ import annotations

import pathlib
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = pathlib.Path(__file__).resolve().parents[2]
p = ROOT / "README.zh.md"
txt = p.read_text(encoding="utf-8")

add = """## 说话 37 + 书信 30（不进 610，单独两把尺子）

| 臂 | 共情 | 答非所问 | 机器人腔 | 口语度 | 书信 |
|---|---|---|---|---|---|
| v4 +chatpatch | 66.7% | 18.9% | 2.7% | 0.32 | — |
| v7b | 66.7% | 5.4% | 8.1% | 0.21 | — |
| v4plus | 50.0% | 5.4% | 2.7% | 0.16 | — |
| v8.14 | 50.0% | 16.2% | 8.1% | 0.44 | 1/30 |
| V9 | 50.0% | 21.6% | 2.7% | 0.29 | 1/30 |
| v8.13 | 33.3% | 21.6% | 8.1% | 0.45 | 0/30 |
| v8.15 | 16.7% | 27.0% | 5.4% | 0.43 | 0/30 |
| v8.9 | 0.0% | 35.1% | 5.4% | 0.26 | 2/30 |

**共情从 16.7% 涨到 50%**（v8.15 → V9），靠的是删掉 167 条「对坏消息笑」和 2,819 条填充式「哈哈」；
**书信全线 0–2/30**，要么拒答（「请假属于违法」）、要么没称谓没落款 —— V10 加的 300 封硬结构书信就是冲这个。
两列都不折算成 610 分，完整 16 个臂见英文版 [`README.md`](README.md)。

"""

i = txt.index("## 一眼看全")
p.write_text(txt[:i] + add + txt[i:], encoding="utf-8")
print("README.zh.md 说话节已插入")
