# -*- coding: utf-8 -*-
"""文档一致性检查（分「现行文档」与「历史快照」两类）。

现行文档 = 会被当成"现在的事实"读的（README、docs 顶层的口径/操作/对照、docs/gpu-training 里的主线文档）。
历史快照 = 某次实验的记录（results/、archive/、逐题原话、旧台账、人设稿…）——**不回溯改写**，
          只在体检报告里列出来，说明它们记录的是当时的事实。

用法：python ops/doc_lint.py [--write]
"""
from __future__ import annotations

import argparse
import collections
import pathlib
import re

R = pathlib.Path(__file__).resolve().parent.parent
CURRENT_FILES = {
    "README.md", "训练报告.md",
    "docs/事实基线与口径.md", "docs/操作约定.md", "docs/待办-当前任务.md",
    "docs/三代对照-老336-新336-500M.md", "docs/engineering-traps.md",
    "docs/bench/README.md", "docs/bench/排行榜.md", "docs/bench/排行榜-统一卷.md",
    "docs/gpu-training/README.md", "docs/gpu-training/N336S-判据.md",
    "docs/gpu-training/1B-预训练.md", "docs/gpu-training/1B-配方调研.md",
    "docs/gpu-training/现代架构-SFT与评测.md", "docs/gpu-training/语料配比表.md",
    "docs/gpu-training/臂台账.md", "docs/补课方案-数据规格.md",
}
CHECKS = {
    "题数 300": r"300\s*题",
    "12 维": r"12\s*维",
    "语料 14.79B": r"14\.79B",
    "语料 19.40B": r"19\.40B|19\.4B",
    "25B 目标": r"25B",
    "旧最好 15.0%": r"15\.0%",
    "旧最好 11.9%": r"11\.9%",
    "xlv16/xlv17": r"xlv16|xlv17",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    mds = [p for p in R.rglob("*.md")
           if not ({".git", "node_modules", ".venv"} & set(p.parts))]
    cur, hist = [], []
    for p in mds:
        rel = p.relative_to(R).as_posix()
        try:
            t = p.read_text(encoding="utf-8")
        except Exception:                                  # noqa: BLE001
            continue
        hits = [(n, len(re.findall(pat, t))) for n, pat in CHECKS.items() if re.search(pat, t)]
        if not hits:
            continue
        (cur if rel in CURRENT_FILES else hist).append((rel, hits))

    L = ["# 文档一致性报告", "",
         "> 事实源：[事实基线与口径.md](事实基线与口径.md)。**带日期的历史快照不回溯改写**。", "",
         f"> 扫了 {len(mds)} 份 MD：现行文档里仍有旧表述的 {len(cur)} 份，历史快照 {len(hist)} 份（不改）。", "",
         "## 一、现行文档（需要对齐）", "",
         "| 文件 | 命中 | 处理 |", "|---|---|---|"]
    for rel, hits in sorted(cur):
        if rel in ("README.md", "docs/bench/README.md"):
            handled = "已加「事实基线」块 / 口径说明"
        elif rel.startswith("docs/bench/排行榜"):
            handled = "**自动生成**（`ops/_board_*.py`）：旧臂名是真实跑过的历史行，保留"
        elif rel == "训练报告.md":
            handled = "待人工：把「300 题」注明为旧口径"
        else:
            handled = "待人工确认"
        L.append(f"| `{rel}` | " + " · ".join(f"{n}×{c}" for n, c in hits) + f" | {handled} |")

    L += ["", "## 二、历史快照（有意保留原文）", "",
          "> 这些是某次实验当时的记录：改数字会让「当时到底看到什么」失真。", "",
          "| 文件 | 命中 |", "|---|---|"]
    for rel, hits in sorted(hist):
        L.append(f"| `{rel}` | " + " · ".join(f"{n}×{c}" for n, c in hits) + " |")

    L += ["", "## 三、还剩的真问题", "",
          "1. `docs/gpu-training/1B-预训练.md` 里仍写「25B 目标」——现在是 **22.775B**，"
          "差的 2.2B 卡在 HF gated 数据集，主跑应改按 22.8B 预算；",
          "2. `训练报告.md` 的「300 题」应注明是**旧口径**（现行 337 题 / 9 维）；",
          "3. 旧语料配比表已标「已过时」，现行版本是 [语料配比表.md](gpu-training/语料配比表.md)。"]

    text = "\n".join(L) + "\n"
    print("\n".join(L[:14]))
    if a.write:
        out = R / "docs" / "文档一致性报告.md"
        out.write_text(text, encoding="utf-8")
        print(f"\n→ {out.relative_to(R)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
