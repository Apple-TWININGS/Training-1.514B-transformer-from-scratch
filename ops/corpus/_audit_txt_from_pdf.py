#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""体检 `_txt_from_pdf/` 里那 506 份从 PDF 抽出来的文本，找出噪声与「用不上」的类目。

用户 2026-10-31：「很多 txt from pdf 有很多噪声…比如 MBA 和经管相关的 用不了？不如去找网上洗好的语料」

判据（每份 txt 一行）
--------------------
* chars           去空白后字符数
* cjk_ratio       汉字占比（<0.25 基本是表格/英文目录/乱码）
* dup_line_ratio  完全重复行的比例（目录页/页眉页脚会刷满）
* toc_like        出现 ≥5 次「…」「......」「第 N 章」→ 目录页
* ad_like         命中广告/公众号/资源导航词
* digit_ratio     数字占比（>0.5 说明是表格/页码）

归因类目：用 `_pdf_split.csv` 的 path 前缀（04_经管、03_数学、02_物理…）。

产物
----
    E:\\_transfer\\_txt_from_pdf_audit.csv
"""
from __future__ import annotations

import csv
import pathlib
import re

TXTDIR = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027\_txt_from_pdf")
SPLIT = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027\_pdf_split.csv")
OUT = pathlib.Path(r"E:\_transfer\_txt_from_pdf_audit.csv")

CJK = re.compile(r"[\u4e00-\u9fff]")
AD = re.compile(r"公众号|微信|扫码|资源导航|知识星球|加群|QQ群|关注我|淘宝|版权归|下载后")
TOC = re.compile(r"(\.{4,}|…{3,}|第\s*\d+\s*[章节])")


def main() -> int:
    path_of = {}
    if SPLIT.is_file():
        for r in csv.DictReader(open(SPLIT, encoding="utf-8-sig", errors="replace")):
            p = r.get("path") or ""
            path_of[pathlib.Path(p).stem] = p.split("/")[0] if "/" in p else ""

    rows = []
    for t in sorted(TXTDIR.glob("*.txt")):
        txt = t.read_text(encoding="utf-8", errors="replace")
        flat = "".join(txt.split())
        n = len(flat) or 1
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        uniq = len(set(lines)) or 1
        rec = {
            "book": t.stem[:60],
            "cat": path_of.get(t.stem, "?"),
            "chars": len(flat),
            "cjk_ratio": round(len(CJK.findall(flat)) / n, 3),
            "dup_line_ratio": round(1 - uniq / len(lines), 3) if lines else 0,
            "toc_like": int(bool(TOC.search(txt))),
            "ad_like": int(bool(AD.search(txt))),
            "digit_ratio": round(sum(ch.isdigit() for ch in flat) / n, 3),
        }
        bad = []
        if rec["chars"] < 3000:
            bad.append("太短")
        if rec["cjk_ratio"] < 0.25:
            bad.append("中文占比低")
        if rec["dup_line_ratio"] > 0.6:
            bad.append("整页重复")
        if rec["toc_like"]:
            bad.append("目录页")
        if rec["ad_like"]:
            bad.append("广告")
        if rec["digit_ratio"] > 0.5:
            bad.append("表格/页码")
        rec["verdict"] = "drop" if bad else "keep"
        rec["why"] = "、".join(bad)
        rows.append(rec)

    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    from collections import Counter
    print(f"共 {len(rows)} 份 · 判定 {dict(Counter(r['verdict'] for r in rows))}")
    print("\n== 按类目 ==")
    by = {}
    for r in rows:
        d = by.setdefault(r["cat"], [0, 0])
        d[0] += 1
        d[1] += r["verdict"] == "drop"
    for k, (n, d) in sorted(by.items(), key=lambda kv: -kv[1][0]):
        print(f"  {k or '?':<16}{n:>5} 份 · 建议删 {d}")
    print("\n== 噪声原因分布 ==")
    c = Counter()
    for r in rows:
        for w in r["why"].split("、"):
            if w:
                c[w] += 1
    for k, v in c.most_common():
        print(f"  {k:<12}{v}")
    print(f"\n明细 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
