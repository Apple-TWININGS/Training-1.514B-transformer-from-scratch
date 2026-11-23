# -*- coding: utf-8 -*-
"""最终口径（用户 2026-11-23）：仓库里只留 ~20 个「必要文件」——
全榜、小模型榜、题目+答案键、严判分、出榜脚本；**答过的卷子和判分产物全部进一个存档目录**。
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

#: 搬进存档：答卷、判分中间产物、旧答案目录、发布版、说明文档
TO_ARCHIVE = [
    "dist/sheets",
    "dist/20261123/bin",
    "dist/20261123/bin_local.json",
    "dist/20261123/bin_from021.json",
    "dist/20261123/bin_judge_now.json",
    "dist/20261123/ds_judge_api.json",
    "dist/20261123/ds_judge_hf.json",
    "dist/20261123/ds_judge_local.json",
    "dist/20261123/ds_judge_local2.json",
    "dist/20261123/ds_judge_local3.json",
    "dist/20261123/ds_judge_multi.json",
    "dist/20261123/ds_judge_multi2.json",
    "dist/20261123/gpt_judge_api_partial.json",
    "dist/20261123/gpt_audit_claude-opus-5-5.jsonl",
    "dist/20261123/rescore_1123b.json",
    "dist/20261123/answer_key_audit_134.json",
    "dist/20261123/answer_key_patch_merged.json",
    "dist/20261123/patch",
    "dist/20261123/_agent78_result.json",
    "dist/20261123/board_rows_1123.json",
    "dist/20261123/rescore_suites_1123.json",
    "dist/20261123/rescore_newkey_api.json",
    "dist/20261123/ledger.json",
    "dist/20261123/health_002.log",
    "dist/20261123/log_002.jsonl",
    "dist/20261123/val_002.csv",
    "dist/20261123/v815.log",
]

moved, miss = [], []
for rel in TO_ARCHIVE:
    p = ROOT / rel
    if not p.exists():
        miss.append(rel)
        continue
    dst = ARCH / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["git", "mv", rel, dst.relative_to(ROOT).as_posix()],
                       cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        if p.is_dir():
            shutil.move(str(p), str(dst))
        else:
            shutil.move(str(p), str(dst))
    moved.append(rel)
print(f"✅ 进存档 {len(moved)} 项")
for m in moved:
    print("   ", m)
if miss:
    print("   （不存在，跳过）", miss)

print("\n=== 留在仓库的 610 相关文件 ===")
keep = []
for pat in ("docs/bench/board610*", "docs/bench/bench300-v3*", "docs/bench/strict*",
            "docs/bench/_rejudge_api.json", "ops/bench/_plot_board610.py",
            "ops/bench/_render_board610_html.py", "ops/bench/_rebuild_board_strict.py",
            "ops/bench/_apply_strict.py", "ops/bench/_build_strict_bin.py",
            "ops/eval/_eval610*.py", "ops/eval/_judge_bin*.py", "dist/20261123/speech_1123.json"):
    for p in sorted(ROOT.glob(pat)):
        keep.append(p.relative_to(ROOT).as_posix())
for k in keep:
    print("   ", k)
print(f"合计 {len(keep)} 个")
