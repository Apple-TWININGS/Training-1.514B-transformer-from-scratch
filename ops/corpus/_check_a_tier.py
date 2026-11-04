"""核对 worker 上 A 档核心书是否齐全（清理后必查）。

A 档 = 公式密集、需要 100% 全扫的那 36 本，那个 Agent 正在逐本转。
比较用「归一化标题包含」而不是精确相等（书名带 Z-Library 后缀/版本号）。
"""
from __future__ import annotations

import csv
import pathlib
import re

BOOKS = pathlib.Path(r"D:\from-laptop\books")


def norm(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[\[\]【】()（）]", "", s)
    s = re.sub(r"第\s*\d+\s*版|\d+版", "", s)
    s = re.sub(r"[^\w\u4e00-\u9fff]", "", s)
    return s


def main():
    wl = list(csv.DictReader(open(BOOKS / "_ocr_worklist.csv",
                                  encoding="utf-8-sig", errors="replace")))
    a_tier = [r for r in wl if r.get("tier") == "A"]
    print(f"A 档 {len(a_tier)} 本 · 合计 {sum(int(r['pages']) for r in a_tier):,} 页\n")

    pdfs = [p for p in BOOKS.rglob("*.pdf")]
    idx = [(norm(p.stem), p) for p in pdfs]

    missing, ok = [], 0
    for r in a_tier:
        stem = pathlib.Path(r["path"]).stem
        n = norm(stem)
        hit = None
        for pn, p in idx:
            if pn and (pn in n or n in pn):
                hit = p
                break
        if hit:
            ok += 1
        else:
            missing.append((r["title"], int(r["pages"])))

    print(f"✅ 在盘上 {ok} / {len(a_tier)} 本")
    if missing:
        print(f"❌ 缺 {len(missing)} 本：")
        for t, pg in missing:
            print(f"   {pg:5d} 页  {t[:70]}")


if __name__ == "__main__":
    main()
