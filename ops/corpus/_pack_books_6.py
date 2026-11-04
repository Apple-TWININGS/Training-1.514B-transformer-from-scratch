#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把审计后剩下的书**平均切成 6 个 zip**（用户上传单个大会失败）。

为什么是 6 个
------------
362 本审计后剩 183 本、12.09 GB。单包 12 GB 在这条上行上必失败（之前 14 GB 那次就断在
一半且包损坏）。按**总字节均衡**切成 6 份 ⇒ 每份约 2.0 GB，单次上传失败重试成本低。

判据沿用 `books_audit.csv` 的 verdict：
    keep / text_layer  → 保留（text_layer 表示不需要 OCR，可直接抽文本）
    drop_*             → 不打包

产物
----
    E:\\_transfer\\pack6\\books_part1.zip ... books_part6.zip
    E:\\_transfer\\pack6\\manifest_partN.csv    每包一份清单（序号/包内名/原路径/页数/类别/判定）
    E:\\_transfer\\pack6\\_packs.md            6 个包的字节数汇总
"""
from __future__ import annotations

import csv
import pathlib
import time
import zipfile

AUDIT = pathlib.Path(r"E:\_transfer\books_audit.csv")
OUTDIR = pathlib.Path(r"E:\_transfer\pack6")
PARTS = 6


def main() -> int:
    #: 再剔掉「近似重复」（用户 2026-10-31：严蔚敏题库反复出现 5–6 次）
    neardup = pathlib.Path(r"E:\_transfer\books_neardup.csv")
    drop_src = set()
    if neardup.is_file():
        for r in csv.DictReader(open(neardup, encoding="utf-8-sig")):
            if r.get("action") == "删除":
                drop_src.add(r["source"])
        print(f"近似重复待剔 {len(drop_src)} 本")
    rows = [r for r in csv.DictReader(open(AUDIT, encoding="utf-8-sig"))
            if r["verdict"] in ("keep", "text_layer") and r["source"] not in drop_src]
    items = []
    for r in rows:
        p = pathlib.Path(r["source"])
        if p.is_file():
            items.append((p.stat().st_size, r, p))
    items.sort(key=lambda x: -x[0])
    print(f"待打包 {len(items)} 本 · {sum(i[0] for i in items) / 1e9:.2f} GB → {PARTS} 包")

    # 贪心均衡：大文件先放，每次放进当前最小的那一包
    bins: list[list[tuple[int, dict, pathlib.Path]]] = [[] for _ in range(PARTS)]
    sizes = [0] * PARTS
    for sz, r, p in items:
        k = sizes.index(min(sizes))
        bins[k].append((sz, r, p))
        sizes[k] += sz

    OUTDIR.mkdir(parents=True, exist_ok=True)
    summary = []
    for i, b in enumerate(bins, 1):
        zp = OUTDIR / f"books_part{i}.zip"
        if zp.exists():
            zp.unlink()
        t0 = time.time()
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
            for n, (sz, r, p) in enumerate(b, 1):
                z.write(p, arcname=f"{n:04d}_{p.name}")
        manifest = OUTDIR / f"manifest_part{i}.csv"
        with open(manifest, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["no", "zip_path", "source", "pages", "verdict"])
            for n, (sz, r, p) in enumerate(b, 1):
                w.writerow([n, f"{n:04d}_{p.name}", str(p), r["pages"], r["verdict"]])
        got = zp.stat().st_size
        summary.append((i, len(b), got))
        print(f"  part{i}: {len(b)} 本 · {got / 1e9:.2f} GB · {time.time() - t0:.0f}s", flush=True)

    md = ["# 书打包（6 份）", "",
          f"源：`books_audit.csv` 里 verdict ∈ (keep, text_layer) 的 {len(items)} 本", "",
          "| 包 | 本数 | 大小 |", "|---|---|---|"]
    for i, n, got in summary:
        md.append(f"| `books_part{i}.zip` | {n} | {got / 1e9:.2f} GB |")
    md += ["", f"合计 {sum(s[2] for s in summary) / 1e9:.2f} GB", "",
           "> `text_layer` 的书**不用 OCR**，直接 pymupdf 抽文本质量更高（公式不会被打成乱码）。"]
    (OUTDIR / "_packs.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\n合计 {sum(s[2] for s in summary) / 1e9:.2f} GB → {OUTDIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
