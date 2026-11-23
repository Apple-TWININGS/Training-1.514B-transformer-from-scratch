# -*- coding: utf-8 -*-
"""刷新 README.zh.md 顶部的状态块（时间与分数对齐英文版）。"""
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

new = """## 2026-11-23 17:00 状态（**最新**）

**预训练（002）**：step **156,820 / 183,105 = 85.6%**，已看 **30.8B token**，**21.5k tok/s**，
loss 2.83（en_other 桶），告警 0，磁盘 **81GB 空闲**。距 93% 退火点（step 170,288）约 13,500 步 ≈ 34 小时。
86% 快照（step 157,471）会在 002 上自动拉到 021，供下一轮 SFT 用。

**SFT（021）**：**v8.15 = 233/610** 领先，其后 v8.14 231、v4 218、soft_v5 216、**V9 211**、v8.10 207。
**V9 掉了 22 分，原因是配比稀释、不是基座**：v8.16c 净增 3.77 万条（code_exec ×2、english ×2、tool +5k），
知识与领域一条没加，被稀释 29%。**V10 已换回 v8_15 配方**（code_exec 不再 ×2）＋ 2,180 条补课
（书信 300 / 创作 480 / 抗幻觉 600 / 格式 300 / 安全 200 / 共情 300）＋ english ×2 ＋ tool 5k：
344,413 条 · 82M token · 2 遍 · 19,928 步，排在 86% 基座之后。

**判据与榜单：两把尺子并排显示。**

* **610（regex v5.6）** — 确定性、答案键在卷里、离线可复现；含 2026-11-23 的答案键修订（134 题扩等价说法、修 3 道坏题）。
* **严判** — 同一批答卷交 **deepseek-chat** 逐题重判（一次 10 题、温度 0、键 1123、**只判内容不判格式**），v ∈ {1, 0.5, 0}。逐题裁决在 `dist/20261123/`，汇总 `docs/bench/strict1123.json`，口径与审核见 [`docs/bench/严判-20261123.md`](docs/bench/严判-20261123.md)。

**两列不可互换，而且差值随家族翻转**：对商业 API，严判比 regex **松 8–52 题**（答案键原来要原词）；
对我方自训臂，严判比 regex **紧 20–50 题**（我们的答案命中关键词但没回答问题）。对外一律报严判。

榜单 `docs/bench/board610-v2.xlsx`（含严判列）；图 `board610.png` / `board610_small.png`；
网页 `board610.html`。完整表格与说明见英文版 [`README.md`](README.md)。留出集不进训练。

"""

start = txt.index("## 2026-11-23 状态（**最新**）")
end = txt.index("## 一眼看全")
p.write_text(txt[:start] + new + txt[end:], encoding="utf-8")
print("README.zh.md 状态块已刷新")
