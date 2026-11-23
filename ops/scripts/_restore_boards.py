# -*- coding: utf-8 -*-
"""把「全榜 + 小模型榜」搬回仓库（用户最终口径：只留必要的 ~20 个文件）。"""
from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = pathlib.Path(__file__).resolve().parents[2]
ARCH = ROOT / "docs/_archive-610-20261123"

RESTORE = [
    "docs/bench/board610.json",
    "docs/bench/board610.png",
    "docs/bench/board610.html",
    "docs/bench/board610-v2.xlsx",
    "docs/bench/board610.plot.json",
    "docs/bench/board610_small.png",
    "docs/bench/board610_small.html",
    "docs/bench/board610_small.plot.json",
    "ops/bench/_plot_board610.py",
    "ops/bench/_render_board610_html.py",
    "ops/bench/_rebuild_board_strict.py",
    "ops/bench/_apply_strict.py",
    "ops/bench/_build_strict_bin.py",
]

for rel in RESTORE:
    src, dst = ARCH / rel, ROOT / rel
    if not src.exists():
        print("  缺:", rel)
        continue
    dst.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["git", "mv", str(src.relative_to(ROOT)), rel],
                       cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        shutil.move(str(src), str(dst))
    print("  回:", rel)

print("\n=== 仓库里现有 610 相关文件 ===")
n = 0
for pat in ("docs/bench/board610*", "docs/bench/bench300-v3*", "docs/bench/strict*",
            "docs/bench/_rejudge_api.json", "ops/bench/_*board610*.py", "ops/bench/_*strict*.py",
            "ops/bench/_apply_strict.py", "ops/eval/_eval610*.py", "ops/eval/_judge_bin*.py",
            "dist/20261123/speech_1123.json"):
    for p in sorted(ROOT.glob(pat)):
        n += 1
        print("   ", p.relative_to(ROOT).as_posix())
print("合计", n)
