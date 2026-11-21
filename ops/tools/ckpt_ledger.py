# -*- coding: utf-8 -*-
"""权重台账：扫描本地 checkpoint，关联 610 分数，给出「留/删」建议（2026-11-21）

用法：
  python ops/tools/ckpt_ledger.py --root E:\\checkpoints --plan   # 只看不删
  python ops/tools/ckpt_ledger.py --root E:\\checkpoints --apply  # 按建议删除（危险，先 --plan）
"""
from __future__ import annotations

import argparse
import json
import pathlib

R = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch")

#: 每个尺度保留几个（按分数从高到低）
KEEP = {"1p5b": 3, "armB": 2, "m500l": 2, "S16_arms": 2, "n336": 1,
        "XL336补课": 1, "Baseline": 1, "lesson": 1, "31b_vault": 0, "31b": 0}


def score_map() -> dict[str, int]:
    out = {}
    p = R / "docs/bench/board610.json"
    if p.exists():
        for row in json.loads(p.read_text(encoding="utf-8"))["rows"]:
            if row.get("total"):
                out[row["model"]] = row["total"]
    return out


def name_score(f: pathlib.Path, smap: dict[str, int]) -> int:
    stem = f.stem.lower()
    best = 0
    for k, v in smap.items():
        key = k.lower().replace("1.5b sft ", "").replace("(", "").replace(")", "")[:18]
        if key and key in stem:
            best = max(best, v)
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"E:\checkpoints")
    ap.add_argument("--min-mb", type=float, default=100)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    smap = score_map()
    root = pathlib.Path(a.root)
    groups: dict[str, list[pathlib.Path]] = {}
    for f in root.rglob("*"):
        if f.is_file() and f.suffix in (".pt", ".safetensors") and f.stat().st_size > a.min_mb * 1e6:
            groups.setdefault(f.relative_to(root).parts[0], []).append(f)

    total_keep = total_del = 0
    to_delete = []
    print(f"{'文件':<52}{'GB':>7}{'分':>5}  判定")
    for g, files in sorted(groups.items()):
        files.sort(key=lambda f: (-name_score(f, smap), -f.stat().st_size))
        keep_n = KEEP.get(g, 1)
        for i, f in enumerate(files):
            gb = f.stat().st_size / 1e9
            sc = name_score(f, smap)
            keep = i < keep_n
            print(f"{str(f.relative_to(root))[:50]:<52}{gb:7.2f}{sc:5d}  {'保留' if keep else '可删'}")
            if keep:
                total_keep += gb
            else:
                total_del += gb
                to_delete.append(f)
    print(f"\n合计：保留 {total_keep:.1f} GB · 可删 {total_del:.1f} GB（{len(to_delete)} 个文件）")

    if a.apply and to_delete:
        for f in to_delete:
            f.unlink()
        print(f"已删除 {len(to_delete)} 个文件，释放 {total_del:.1f} GB")
    elif a.plan:
        print("（--plan 模式，未删除任何文件）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
