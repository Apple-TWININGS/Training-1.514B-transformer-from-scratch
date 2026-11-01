#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""更新 paper.tex：双尺子表述 + arm11 行 + 2026-11 新增节。"""
from __future__ import annotations

import pathlib

P = pathlib.Path("paper/paper.tex")
t = P.read_text(encoding="utf-8", errors="ignore")

OLD_ABS = (
    "On the capability ruler our best 500M arm reaches \\textbf{34.5\\%}\n"
    "dimension-equal on the 118-item final paper against 29.8\\% for an external 0.8B base"
)
NEW_ABS = (
    "On the capability ruler we must now report two rulers. On the 118-item final paper\n"
    "(historical, partially seen during training) our 500M \\texttt{M500L\\_S11} reaches\n"
    "\\textbf{34.5\\%} dimension-equal against 29.8\\% for an external 0.8B base; on a newly\n"
    "built 299-item zero-leak benchmark our latest arm \\texttt{arm11} reaches \\textbf{19.7\\%}\n"
    "versus 10.7\\% for the same S11, i.e.\\ the ranking reverses once memorised items are\n"
    "removed. We therefore treat the zero-leak ruler as primary and keep the final paper as a\n"
    "secondary, historical ruler"
)
assert OLD_ABS in t, "摘要锚点没找到"
t = t.replace(OLD_ABS, NEW_ABS)

OLD_ROW = "ours \\texttt{M500L\\_S11}    & 500M & \\textbf{34.5\\%} & 26.2\\% & \\textbf{9} & 4 & 2 \\\\"
NEW_ROW = (
    "ours \\texttt{arm11} (zero-leak) & 500M & (19.7\\% on 299) & --- & 3 & 7 & 1 \\\\\n"
    "ours \\texttt{M500L\\_S11}    & 500M & \\textbf{34.5\\%} & 26.2\\% & \\textbf{9} & 4 & 2 \\\\"
)
assert OLD_ROW in t, "表格锚点没找到"
t = t.replace(OLD_ROW, NEW_ROW)

ANCHOR = "\\subsection{Efficiency axis}"
ADD = (
    "\\subsection{Post-training update (November 2026)}\n"
    "\\label{sec:update-nov}\n\n"
    "Three changes supersede parts of the earlier tables, all reproducible from the\n"
    "repository. (i)~\\emph{Benchmark.} We rebuilt the capability ruler as a 299-item,\n"
    "per-item-judgeable set (\\texttt{bench300-v3}) verified to be disjoint from the training\n"
    "corpus by 5-gram overlap, because 81 of the 300 legacy items were later found to be part\n"
    "of a fine-tuning mix. On it \\texttt{arm11} reaches 19.7\\% (17.2\\% dimension-equal)\n"
    "against 10.7\\% for \\texttt{M500L\\_S11}, while on the 118-item final paper the ordering\n"
    "is reversed (30.5\\% vs.\\ 34.5\\%). We treat the zero-leak ruler as primary.\n"
    "(ii)~\\emph{Deduplication.} A MinHash/LSH pass over the 30\\,B-token corpus shows heavy\n"
    "near-duplication in several sources: 66.0\\% of \\texttt{md\\_code}, 98.2\\% of\n"
    "\\texttt{jihu\\_java}, 83.8\\% of \\texttt{cpp\\_plus\\_dd} and 83.6\\% of \\texttt{md\\_law}\n"
    "were duplicates; all are removed before the 30\\,B quota is re-balanced. We consider this\n"
    "the most likely cause of the degenerate repetition observed in an earlier checkpoint.\n"
    "(iii)~\\emph{Scaling run.} The 1B trunk is fixed at 1.171B parameters\n"
    "($d{=}2048$, $L{=}23$, 16 heads, 2 KV heads, 65k vocab). On one A800 we measure\n"
    "13{,}474 tok/s at batch 2 and 20{,}319 tok/s at batch 6; two-way DDP on one node gives\n"
    "30{,}361 tok/s (75\\% efficiency), i.e.\\ about 11.4 days for 30\\,B tokens. We additionally\n"
    "seed 0.7\\% of the pretraining stream with instruction-formatted data to shorten the\n"
    "post-training phase.\n\n"
)
assert ANCHOR in t, "插入锚点没找到"
t = t.replace(ANCHOR, ADD + ANCHOR, 1)

P.write_text(t, encoding="utf-8")
print("paper.tex 已更新：")
print("  · 摘要改为双尺子表述")
print("  · tab:current 增加 arm11 行")
print("  · 新增 §Post-training update (November 2026)")
print(f"  文件现在 {len(t):,} 字符")
