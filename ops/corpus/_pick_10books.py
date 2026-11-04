#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""挑「今天这 10 本」——按**主题去重**，同一本书的不同版本/题库只留一本。

上一版只按文件名去重，结果 10 本里 5 本都是「严蔚敏《数据结构》的不同题库/精讲」
（`配套题库`、`笔记和习题`、`精讲+真题`…），等于白扫。
这一版：
    1. 抽「核心书名」：去掉数字、页数、`第N版`、`题库/详解/精讲/笔记/真题/习题/答案/卷/册` 等修饰；
    2. 每个核心书名只留页数最多的一本（最全）；
    3. 同一个主题（数据结构/操作系统/网络/编译/体系结构/数据库/算法/ML/图形学/汇编/离散）
       最多 2 本，保证 10 本覆盖 6 个以上主题。
"""
from __future__ import annotations

import pathlib
import re

TODO = pathlib.Path(r"D:\_ocr_todo_cs_phys.tsv")
OUT_T = pathlib.Path(r"D:\_ocr_10books.tsv")
OUT_PS1 = pathlib.Path(r"D:\_ocr_10books.ps1")

TOPICS = [
    ("数据结构", r"数据结构"),
    ("操作系统", r"操作系统"),
    ("计算机网络", r"计算机网络|网络原理|TCP/IP"),
    ("编译原理", r"编译原理|编译器|编译技术"),
    ("体系结构", r"体系结构|组成原理|计算机组成"),
    ("数据库", r"数据库|SQL"),
    ("算法", r"算法导论|算法设计与分析|算法"),
    ("机器学习", r"机器学习|模式识别|深度学习"),
    ("图形学/视觉", r"图形学|计算机视觉|数字图像|图像处理"),
    ("汇编/底层", r"汇编|微机原理|计算机原理"),
    ("离散数学", r"离散数学"),
]

STRIP = re.compile(r"\d+\.?\d*\s*页|第\s*\d+\s*版|（\s*第\s*\d+\s*版\s*）|题库|详解|精讲|笔记|真题|"
                   r"习题|答案|辅导|解析|讲义|大纲|教程|册|\s+")


def topic_of(s: str) -> tuple[str, int]:
    for i, (name, pat) in enumerate(TOPICS):
        if re.search(pat, s):
            return name, i
    return "其它", 99


def core_title(name: str) -> str:
    n = re.sub(r"\.pdf$", "", name, flags=re.I)
    n = re.sub(r"[【】\[\]（）()《》_\-\s]+", "", n)
    n = STRIP.sub("", n)
    n = re.sub(r"[，,。.、:：]+", "", n)
    return n[:24]


def main() -> int:
    cands = []
    for ln in TODO.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rel, pages, cat = ln.split("\t")
        if cat != "计算机":
            continue
        pages = int(pages)
        if not (120 <= pages <= 700):
            continue
        tname, tord = topic_of(rel)
        cands.append({"rel": rel, "pages": pages, "topic": tname, "ord": tord,
                      "core": core_title(pathlib.Path(rel).name)})

    # 同一核心书名只留页数最多的一本
    best: dict[str, dict] = {}
    for c in cands:
        k = c["core"]
        if k not in best or c["pages"] > best[k]["pages"]:
            best[k] = c
    uniq = sorted(best.values(), key=lambda c: (c["ord"], -c["pages"]))

    per_topic: dict[str, int] = {}
    picked = []
    for c in uniq:
        if per_topic.get(c["topic"], 0) >= 2:
            continue
        picked.append(c)
        per_topic[c["topic"]] = per_topic.get(c["topic"], 0) + 1
        if len(picked) >= 10:
            break

    with open(OUT_T, "w", encoding="utf-8", newline="") as f:
        for c in picked:
            f.write(f"{c['rel']}\t{c['pages']}\t计算机\n")

    print(f"{'#':<3}{'主题':<10}{'页数':>5}  文件")
    for i, c in enumerate(picked, 1):
        print(f"{i:<3}{c['topic']:<10}{c['pages']:>5}  {c['rel'][-64:]}")

    base = r"E:\BaiduNetdiskDownload\_语料_20261027"
    lines = [
        "$ErrorActionPreference = 'Continue'",
        "$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'",
        "$env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'",
        f"$base = '{base}'",
        "$out  = 'D:\\_ocr\\out10'",
        "New-Item -ItemType Directory -Force -Path $out | Out-Null",
        "$books = @(",
    ]
    for c in picked:
        lines.append(f"  '{c['rel']}',")
    lines += [
        ")",
        "$i = 0",
        "foreach ($b in $books) {",
        "  $i++",
        "  $pdf = Join-Path $base $b",
        "  if (-not (Test-Path $pdf)) { Write-Output \"[$i] 缺 $b\"; continue }",
        "  Write-Output \"[$i/10] $b\"",
        "  python -u D:\\_ocr\\_ocr_pages.py --pdf $pdf --out-dir $out --workers 6",
        "}",
        "Write-Output '10 本全部结束'",
    ]
    OUT_PS1.write_text("\n".join(lines), encoding="utf-8")

    total = sum(c["pages"] for c in picked)
    print(f"\n共 {total:,} 页 · 覆盖主题 {len(per_topic)} 个")
    print(f"清单 {OUT_T} · 脚本 {OUT_PS1}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
