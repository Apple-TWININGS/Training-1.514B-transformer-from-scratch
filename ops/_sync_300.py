# -*- coding: utf-8 -*-
"""把「300 题 / 10 个模型 / 排行榜」同步进 README、训练报告、bench README 与论文。

数字来自 `docs/bench/排行榜.json`（维度等权排序，300 题，判据 v2）：
    qwen08base  63.0% · hunyuan-05b 50.5% · xlv16 12.3% · xlv17 11.9% · xlv11 8.5%
    xlclong 6.2% · xlSFv3ctl 6.1% · r22L 6.0% · xlSFv3e60 5.7% · xlv8 5.3%
"""
import pathlib
import sys

sys.stdout.reconfigure(encoding="utf-8")
R = pathlib.Path(__file__).resolve().parent.parent


def fix(rel, pairs, must=True):
    p = R / rel
    t = p.read_text(encoding="utf-8")
    for a, b in pairs:
        n = t.count(a)
        if must:
            assert n == 1, (rel, n, a[:60])
        if n:
            t = t.replace(a, b)
    p.write_text(t, encoding="utf-8")
    print("  ✅", rel)


#: ---- README ----
fix("README.md", [
 ("| 评测 | **291 题 · 9 个能力维 + 1 个格式约束维**（含安全对齐 47 / 工具调用 12 / 幻觉陷阱 12 / "
  "C++·Java·Go 代码 9 / 垂直知识 24）。题面与判据在 [`docs/bench/bench200.json`](docs/bench/bench200.json)，"
  "**逐题可在网页上点着复现**（`/bench`），口径见 [`docs/bench/README.md`](docs/bench/README.md) |",
  "| 评测 | **300 题 · 9 个能力维 + 1 个格式约束维**（安全对齐 49 / 工具调用 14 / 幻觉陷阱 14 / "
  "C++·Java·Go 25 题代码 / 垂直知识 24）。**排行榜** [`docs/bench/排行榜.md`](docs/bench/排行榜.md)"
  "（网页 `/board`，10 个模型）· **逐题复现** `/bench` · 口径 [`docs/bench/README.md`](docs/bench/README.md) |"),
 ("`xlv16` 维度等权 **12.4%**（逐题 30/235）、`hunyuan-05b` **59.4%**、`qwen08base` **70.8%** —— 上限 256 / 判据 v2 / 维度等权口径",
  "`xlv16` 维度等权 **12.3%**（逐题 13.0%）、`hunyuan-05b` **50.5%**、`qwen08base` **63.0%** —— 300 题 / 上限 256 / 判据 v2 / 维度等权"),
 ("| 我们和同参数档差多少（291 题）", "| 我们和同参数档差多少（300 题）"),
 ("最大缺口是 `safety`（安全对齐）**0/47** vs 28/47、`knowledge` **5/40** vs 30/40、`eq` **0/18** vs 12/18、`instr` **4/35** vs 30/35",
  "最大缺口是 `safety`（安全对齐）**0/49** vs 27/49、`agent` **0/14** vs 6/14、`code` **0/25** vs 22/25、"
  "`knowledge` **13/88** vs 70/88"),
 ("| **291 题评测体系：题面 / 判据 / 复现 / 与 BFCL·SHIFT 的关系** | [`docs/bench/README.md`](docs/bench/README.md) |",
  "| **300 题评测体系：题面 / 判据 / 复现 / 与 BFCL·SHIFT 的关系** | [`docs/bench/README.md`](docs/bench/README.md) |\n"
  "| 🏆 **排行榜（10 个模型 · 维度等权）** | [`docs/bench/排行榜.md`](docs/bench/排行榜.md) |"),
])

#: ---- 训练报告 ----
fix("训练报告.md", [
 ("| **能力对照** | 6 个模型 × **291 题** × 11 维（9 能力 + 1 约束；上限 256 · 判据 v2） | `qwen08base`（0.8B）**63.7%** / `hunyuan-05b`（0.5B）**50.9%** / `xlv16`（336M）**12.6%**（维度等权） | 完成 |",
  "| **能力对照** | **10 个模型** × **300 题** × 11 维（9 能力 + 1 约束；上限 256 · 判据 v2） | `qwen08base`（0.8B）**63.0%** / `hunyuan-05b`（0.5B）**50.5%** / `xlv16`（336M）**12.3%**（维度等权，第 3 名） | 完成 |"),
 ("## 5. 能力对照（291 题 · 9 能力维 + 1 约束维）", "## 5. 能力对照（300 题 · 9 能力维 + 1 约束维）"),
])

#: ---- docs/bench/README.md ----
fix("docs/bench/README.md", [
 ("# 小模型评测台：291 题 · 12 个原始标签 → 9 个出分维度",
  "# 小模型评测台：300 题 · 13 个原始标签 → 9 个出分维度"),
 ("> 数据：`bench200.json`（**291 题**，文件名是历史名）· 判据写在每题里 ·\n"
  "> 判分 `research/bench_judge.py` · 逐题复现网页 `/bench` · 出表 `ops/_bench_selftable.py`",
  "> 数据：`bench200.json`（**300 题**，文件名是历史名）· 判据写在每题里 ·\n"
  "> 判分 `research/bench_judge.py` · 逐题复现 `/bench` · 排行榜 `/board` ·\n"
  "> 出表 `ops/_bench_selftable.py`（分维表）· `ops/_bench_leaderboard.py`（排行榜）"),
])

#: ---- paper ----
fix("paper/paper.tex", [
 ("We therefore built our own suite (291 items, 11 scored\ndimensions) rather than running an existing harness",
  "We therefore built our own suite (300 items, 11 scored\ndimensions) rather than running an existing harness"),
 ("\\item \\textbf{capability} --- what the item actually tests: knowledge (87), reasoning\n"
  "  (46), safety (47), tool calling (12), hallucination traps (12), emotional response\n"
  "  (18), creative writing (30), code (24), and format-only items (15);",
  "\\item \\textbf{capability} --- what the item actually tests: knowledge (88), reasoning\n"
  "  (47), safety (49), tool calling (14), hallucination traps (14), emotional response\n"
  "  (18), creative writing (30), code (25), and format-only items (15);"),
])
print("\n文档同步完成（paper 表格与正文数字见下一步脚本）")
