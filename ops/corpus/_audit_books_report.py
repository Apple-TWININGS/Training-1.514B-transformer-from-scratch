#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""看一眼审计结果：判定分布、数据结构题库那几本、页数分布、被删里最大的几本。"""
from __future__ import annotations

import collections
import csv
import pathlib

AUDIT = pathlib.Path(r"E:\_transfer\books_audit.csv")


def main() -> int:
    rows = list(csv.DictReader(open(AUDIT, encoding="utf-8-sig")))
    print("总", len(rows))
    print("== 判定分布 ==", collections.Counter(r["verdict"] for r in rows))

    print("\n== 数据结构 / 严蔚敏 相关 ==")
    for r in rows:
        src = pathlib.Path(r["source"])
        if "数据结构" in src.name or "严蔚敏" in src.name:
            mb = src.stat().st_size / 1e6 if src.is_file() else 0
            print(f"  {r['verdict']:<12}{r['pages']:>5}页 {mb:7.1f} MB  {src.name[:52]}")

    print("\n== 页数分布 ==")
    pc = collections.Counter()
    for r in rows:
        try:
            n = int(r["pages"])
        except (TypeError, ValueError):
            n = -1
        key = ("<10" if 0 <= n < 10 else "10-19" if n < 20 else "20-49" if n < 50
               else "50-199" if n < 200 else "200+")
        pc[key] += 1
    for k in ("<10", "10-19", "20-49", "50-199", "200+"):
        print(f"  {k:<8}{pc[k]}")

    print("\n== 被删里页数最多的 5 本（看有没有误杀）==")
    drops = [r for r in rows if r["verdict"] == "drop_pages"]
    drops.sort(key=lambda r: -(int(r["pages"]) if r["pages"].isdigit() else 0))
    for r in drops[:5]:
        print(f"  {r['pages']:>5}页  {pathlib.Path(r['source']).name[:62]}")

    print("\n== 保留的书里最小的 8 本（按文件大小）==")
    keep = [r for r in rows if r["verdict"] in ("keep", "text_layer")]
    keep.sort(key=lambda r: pathlib.Path(r["source"]).stat().st_size)
    for r in keep[:8]:
        src = pathlib.Path(r["source"])
        print(f"  {src.stat().st_size / 1e6:7.1f} MB {r['pages']:>5}页 {r['verdict']:<10}{src.name[:50]}")
    total = sum(pathlib.Path(r["source"]).stat().st_size for r in keep)
    print(f"\n保留合计 {len(keep)} 本 · {total / 1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
