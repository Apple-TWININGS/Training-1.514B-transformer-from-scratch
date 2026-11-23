# -*- coding: utf-8 -*-
"""把 `ops/bench/bench/*` 拍平到 `ops/bench/`，只留「出两张榜 + 训练曲线 + 说话表」需要的脚本。"""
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
ARCH = ROOT / "docs/_archive-610-20261123/ops/bench_scripts"
NEST = ROOT / "ops/bench/bench"
DEST = ROOT / "ops/bench"

KEEP = {
    "_plot_board610.py", "_render_board610_html.py", "_rebuild_board_strict.py",
    "_apply_strict.py", "_build_strict_bin.py", "_build_speech.py",
    "_plot_training_curves.py", "_insert_speech_section.py", "_insert_speech_zh.py",
}

kept, arch = [], []
for p in sorted(NEST.iterdir()):
    if not p.is_file():
        continue
    if p.name in KEEP:
        dst = DEST / p.name
        r = subprocess.run(["git", "mv", str(p.relative_to(ROOT)), dst.relative_to(ROOT).as_posix()],
                           cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0:
            shutil.move(str(p), str(dst))
        kept.append(p.name)
    else:
        dst = ARCH / p.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(["git", "mv", str(p.relative_to(ROOT)), dst.relative_to(ROOT).as_posix()],
                           cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0:
            shutil.move(str(p), str(dst))
        arch.append(p.name)
try:
    NEST.rmdir()
except OSError:
    pass
print(f"✅ 拍平：留 {len(kept)} 个，其余 {len(arch)} 个进存档")
print("  留:", sorted(kept))
print("\n=== ops/bench 现在 ===")
for p in sorted(DEST.iterdir()):
    print("  ", p.name)
