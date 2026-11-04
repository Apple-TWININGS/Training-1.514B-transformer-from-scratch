#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""OCR 质量核查：公式页/插图页识别 + 逐本报告。

为什么需要
----------
扫描版数学/物理/计算机教材里，**公式几乎必然被 OCR 毁掉**（`∫` 变 `f`、上下标丢、矩阵变成乱码）。
与其假装扫出来的都是正文，不如把「疑似公式/插图页」标出来：这些页可以只保留文字说明部分，
或者人工/LaTeX 重排，别直接当预训练语料喂进去。

判据（逐页，全部可解释）
    chars        去空白后字符数（< 20 判为空页/图页）
    math_ratio   数学符号占非空白字符的比例（∫∑√±×÷≤≥≈∞∂∇∈∪∩ 等）
    digit_ratio  数字+运算符比例
    garble       乱码字符比例（U+FFFD、私用区、不可打印）
    cjk_ratio    汉字比例（教材正文应 > 0.3）

分档
    text    正常正文
    sparse  稀疏（可能是插图页/表格）
    formula 公式密集（math_ratio > 0.06 或 digit_ratio > 0.35）
    garble  乱码（garble > 0.05）
用法
----
    python ops/corpus/_ocr_quality_check.py --dir "D:\\_ocr\\handoff\\out"
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
from collections import Counter

MATH = set("∫∑√±×÷≤≥≈≠∞∂∇∈∉∪∩⊂⊃∀∃⇒⇔→←↔°′″½¼¾αβγδεζηθλμνξπρστφχψωΓΔΘΛΞΠΣΦΨΩ")
CJK = re.compile(r"[\u4e00-\u9fff]")
BAD = re.compile(r"[\ufffd\ue000-\uf8ff\u0000-\u0008\u000b\u000c\u000e-\u001f]")


def score_page(txt: str) -> dict:
    s = "".join(txt.split())
    n = max(len(s), 1)
    math = sum(1 for c in s if c in MATH)
    digits = sum(1 for c in s if c.isdigit() or c in "+-*/=<>^_%")
    cjk = len(CJK.findall(s))
    bad = len(BAD.findall(txt))
    return {"chars": len(s), "math_ratio": math / n, "digit_ratio": digits / n,
            "cjk_ratio": cjk / n, "garble": bad / max(len(txt), 1)}


def kind_of(m: dict) -> str:
    if m["garble"] > 0.05:
        return "garble"
    if m["chars"] < 20:
        return "sparse"
    if m["math_ratio"] > 0.06 or m["digit_ratio"] > 0.35:
        return "formula"
    if m["chars"] < 80:
        return "sparse"
    return "text"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    d = pathlib.Path(args.dir)
    txts = sorted(d.glob("*.txt"))
    if not txts:
        print(f"{d} 下没有 .txt")
        return 2
    rows = []
    for p in txts:
        text = p.read_text(encoding="utf-8", errors="replace")
        pages = [x for x in text.split("\n\n") if x.strip()]
        kinds = Counter()
        for pg in pages:
            kinds[kind_of(score_page(pg))] += 1
        total = max(len(pages), 1)
        rows.append({"book": p.stem, "pages": len(pages),
                     "chars": sum(len(x) for x in pages),
                     **{k: kinds.get(k, 0) for k in ("text", "sparse", "formula", "garble")},
                     "formula_pct": round(kinds.get("formula", 0) / total, 3),
                     "sparse_pct": round(kinds.get("sparse", 0) / total, 3)})

    rows.sort(key=lambda r: -r["formula_pct"])
    rep = pathlib.Path(args.report) if args.report else d / "_quality.md"
    lines = ["# OCR 质量核查", "",
             f"目录 `{d}` · {len(rows)} 本", "",
             "| 书 | 页 | 字 | 正文 | 稀疏 | **公式** | 乱码 | 公式占比 |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['book'][:40]} | {r['pages']} | {r['chars']:,} | {r['text']} | "
                     f"{r['sparse']} | {r['formula']} | {r['garble']} | {r['formula_pct']:.1%} |")
    lines += ["", "> 公式占比 > 20% 的书，正文里公式基本不可用；"
              "建议只取文字段落，或按页裁掉公式页后再入库。"]
    rep.write_text("\n".join(lines), encoding="utf-8")
    (d / "_quality.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    print(f"{len(rows)} 本 → {rep}")
    for r in rows[:8]:
        print(f"  {r['book'][:34]:<36} {r['pages']:>4}页 公式 {r['formula_pct']:>6.1%} "
              f"稀疏 {r['sparse_pct']:>6.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
