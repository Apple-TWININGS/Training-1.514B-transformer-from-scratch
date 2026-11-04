#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""物理/数学书：去重 → 打包成 books_part7 起的若干包（用户 2026-10-31）。

为什么自己跑：团队名额满了（8 个成员），`spawn_teammate` 直接报
`Team member limit 8 reached`，所以由 Lead 直接执行，判据与原本要派的任务一致。

规则
----
1. **精确重复**：md5 相同 → 留页数最多；
2. **近似重复**：归一化书名相同 且（页数相差 ≤15% 或体积相差 ≤25%）→ 留页数最多；
3. **排除**：已进 `books_part1..part6.zip` 的书（按 manifest 的 source 路径比对）；
4. **打包**：保留的书按字节均衡切成若干 ~2 GB 的 zip，从 `books_part7.zip` 起编号；
5. 判定为重复的原件**删除**（用户同意），删除清单写 `_deleted.csv`。

产物
----
    E:\\_transfer\\pack7\\books_partN.zip + manifest_partN.csv + _deleted.csv
    docs/books-phys-math-dedupe.md
"""
from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import re
import zipfile

ROOT = pathlib.Path(r"E:\BaiduNetdiskDownload")
OUT = pathlib.Path(r"E:\_transfer\pack7")
PACK6 = pathlib.Path(r"E:\_transfer\pack6")
REPORT = pathlib.Path("docs/books-phys-math-dedupe.md")
TARGET_BYTES = 2 * 1024 ** 3

SKIP_DIRS = {"_SFT_20261027", "_要转MD", "_要转OCR", "_要转_文字层", "_语料_20261027"}
STRIP = re.compile(r"(第\s*\d+\s*版|（\s*\d+\s*册\s*）|\(\s*\d+\s*册\s*\)|上\s*[下册]|"
                   r"[\d]+|[\s\.\-_,，、:：!！?？()（）\[\]【】《》<>\"'“”‘’]|影印版|扫描版)")


def md5_of(p: pathlib.Path, chunk: int = 1 << 20) -> str:
    h = hashlib.blake2b(digest_size=8)
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def norm_title(name: str) -> str:
    t = re.sub(r"\.pdf$", "", name, flags=re.I)
    return STRIP.sub("", t)[:30].lower()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    # 已打包的书（part1-6）
    packed = set()
    for m in PACK6.glob("manifest_part*.csv"):
        for r in csv.DictReader(open(m, encoding="utf-8-sig")):
            packed.add(str(r.get("source") or ""))
    print(f"part1-6 已打包 {len(packed)} 本，需排除")

    cands = []
    for d in sorted(ROOT.iterdir()):
        if not d.is_dir() or d.name in SKIP_DIRS:
            continue
        n = len(list(d.rglob("*.pdf")))
        if n == 0:
            continue
        print(f"  扫描 {d.name}（{n} 本）", flush=True)
        for p in d.rglob("*.pdf"):
            if str(p) in packed:
                continue
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            if sz < 100_000:
                continue
            cands.append({"path": p, "size": sz, "title": norm_title(p.name)})
    print(f"候选 {len(cands):,} 本")

    # 页数 + md5
    import pymupdf as fitz
    for i, c in enumerate(cands, 1):
        try:
            doc = fitz.open(c["path"])
            c["pages"] = doc.page_count
            doc.close()
        except Exception:  # noqa: BLE001
            c["pages"] = 0
        c["md5"] = md5_of(c["path"])
        if i % 200 == 0:
            print(f"  已算 {i}/{len(cands)}", flush=True)

    # 分组：md5 优先，其次书名+页数/体积
    drop: dict[str, str] = {}
    by_md5: dict[str, list[dict]] = {}
    for c in cands:
        by_md5.setdefault(c["md5"], []).append(c)
    for md5, g in by_md5.items():
        if len(g) < 2:
            continue
        g.sort(key=lambda x: (-x["pages"], -x["size"]))
        for o in g[1:]:
            drop[str(o["path"])] = f"md5 与 {g[0]['path'].name[:40]} 相同"

    by_title: dict[str, list[dict]] = {}
    for c in cands:
        if str(c["path"]) in drop:
            continue
        by_title.setdefault(c["title"], []).append(c)
    for t, g in by_title.items():
        if len(g) < 2 or len(t) < 6:
            continue
        g.sort(key=lambda x: (-x["pages"], -x["size"]))
        base = g[0]
        for o in g[1:]:
            dp = abs(o["pages"] - base["pages"]) / max(base["pages"], 1)
            ds = abs(o["size"] - base["size"]) / max(base["size"], 1)
            if dp <= 0.15 or ds <= 0.25:
                drop[str(o["path"])] = f"与 {base['path'].name[:40]} 同书（页差 {dp:.0%}/体积差 {ds:.0%}）"

    keep = [c for c in cands if str(c["path"]) not in drop]
    total = sum(c["size"] for c in keep)
    print(f"去重：{len(cands):,} → {len(keep):,} 本（删 {len(drop):,}）· {total / 1e9:.1f} GB")

    # 删除重复原件
    with open(OUT / "_deleted.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "reason"])
        for path, why in drop.items():
            w.writerow([path, why])
            try:
                pathlib.Path(path).unlink()
            except OSError:
                pass

    # 均衡切包
    keep.sort(key=lambda c: -c["size"])
    n_parts = max(1, int(total // TARGET_BYTES) + (1 if total % TARGET_BYTES else 0))
    bins = [[] for _ in range(n_parts)]
    sizes = [0] * n_parts
    for c in keep:
        k = sizes.index(min(sizes))
        bins[k].append(c)
        sizes[k] += c["size"]

    summary = []
    for i, b in enumerate(bins, 7):
        zp = OUT / f"books_part{i}.zip"
        if zp.exists():
            zp.unlink()
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
            for n, c in enumerate(b, 1):
                z.write(c["path"], arcname=f"{n:04d}_{c['path'].name}")
        with open(OUT / f"manifest_part{i}.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["no", "zip_path", "source", "pages", "verdict"])
            for n, c in enumerate(b, 1):
                w.writerow([n, f"{n:04d}_{c['path'].name}", str(c["path"]), c["pages"], "keep"])
        summary.append((i, len(b), zp.stat().st_size))
        print(f"  books_part{i}.zip: {len(b)} 本 · {zp.stat().st_size / 1e9:.2f} GB", flush=True)

    lines = ["# 物理/数学书去重与打包（2026-10-31）", "",
             f"候选 **{len(cands):,}** 本 → 精确+近似去重后 **{len(keep):,}** 本"
             f"（删 {len(drop):,}）· {total / 1e9:.1f} GB", "",
             "| 包 | 本数 | 大小 |", "|---|---|---|"]
    for i, n, sz in summary:
        lines.append(f"| `books_part{i}.zip` | {n} | {sz / 1e9:.2f} GB |")
    lines += ["", "## 规则", "",
              "* 精确重复：md5 相同，留页数最多；",
              "* 近似重复：归一化书名相同且（页数差 ≤15% 或体积差 ≤25%），留页数最多；",
              "* 已进 `books_part1..6` 的书已排除，不重复打包；",
              f"* 删除清单：`E:\\_transfer\\pack7\\_deleted.csv`（{len(drop):,} 本）。"]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"报告 {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
