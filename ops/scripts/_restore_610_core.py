# -*- coding: utf-8 -*-
"""把 610 的「机器」搬回来，只把「展示」留在档案里。

用户 2026-11-23 决定：别全清了，重头来太麻烦。
保留：题目+答案键、答卷（推理结果，最贵的那部分）、判分脚本、出榜脚本。
留在档案：榜单图/HTML/xlsx、严判说明文档、口径文档、旧 answers 目录、release 版、golden 测试。
"""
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
    "docs/bench/bench300-v3-1123.json",
    "docs/bench/bench300-v3.json",
    "ops/eval/_eval610.py",
    "ops/eval/_eval610_api.py",
    "ops/eval/_eval610_hf.py",
    "ops/eval/_eval610_local.py",
    "ops/eval/_judge_bin.py",
    "ops/eval/_judge_bin_local.py",
    "ops/eval/_judge_ds_api.py",
    "ops/eval/_judge_ds_audit.py",
    "ops/eval/_judge_ds_audit_local.py",
    "ops/eval/_judge_ds_hf.py",
    "ops/eval/_judge_ds_local.py",
    "ops/eval/_judge_ds_multi.py",
    "ops/eval/_judge_ds_multi2.py",
    "ops/eval/_rescore_all.py",
    "docs/bench/_rejudge_api.json",
    "docs/bench/strict_bin1123.json",
    "dist/sheets",
    "dist/20261123",
]

moved, miss = [], []
for rel in RESTORE:
    src = ARCH / rel
    dst = ROOT / rel
    if not src.exists():
        miss.append(rel)
        continue
    dst.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["git", "mv", str(src.relative_to(ROOT)), rel],
                       cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
            shutil.rmtree(src)
        else:
            shutil.move(str(src), str(dst))
    moved.append(rel)

print(f"✅ 搬回 {len(moved)} 项")
for m in moved:
    print("   ", m)
if miss:
    print("   缺（档案里没有）：", miss)
