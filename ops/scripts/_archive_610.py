# -*- coding: utf-8 -*-
"""把 610 相关文件整体挪到 `docs/_archive-610-20261123/`（保留相对路径，git mv 保历史）。

范围（用户 2026-11-23 决定）：榜单/题目/答卷/严判结果 + 只为 610 服务的脚本。
**不动**：训练数据、模型权重、说话 37 / 书信 30 那套。
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = pathlib.Path(__file__).resolve().parents[2]
ARCH = ROOT / "docs/_archive-610-20261123"

GLOBS = [
    # 榜单与题目
    "docs/bench/board610*",
    "docs/bench/bench300-v3*",
    "docs/bench/_bench300v3*",
    "docs/bench/bench300v3-*",
    "docs/bench/strict*.json",
    "docs/bench/_rejudge_api.json",
    "docs/bench/_small_table.md",
    "docs/bench/榜-610-*.md",
    "docs/bench/严判-*.md",
    "docs/bench/口径-两把尺子-*.md",
    "docs/bench/traj610*",
    "docs/bench/answers",
    "docs/bench/archive",
    "docs/bench/20261113",
    "docs/bench/20261114",
    "docs/bench/nolen",
    "docs/bench/_archive_20261122",
    "docs/bench/sons50.jsonl",
    "docs/bench/sanity30.json",
    "docs/bench/screen60.json",
    # 公开发布版题目
    "release/bench610",
    # 答卷与判分产物
    "dist/api_runs",
    "dist/sheets",
    "dist/_sheets.tgz",
    "dist/20261121",
    "dist/20261122",
    "dist/20261123",
    # 只为 610 服务的脚本
    "ops/bench",
    "ops/_bench_leaderboard.py",
    "ops/_board_ladder.py",
    "ops/_board_merge.py",
    "ops/_board_merge_midterm.py",
    "ops/_board_rebuild.py",
    "ops/_board_two_exams.py",
    "ops/_board_unified.py",
    "ops/_board_unified2.py",
    "ops/_rebase_boards.py",
    "ops/eval/_eval610.py",
    "ops/eval/_eval610_api.py",
    "ops/eval/_eval610_hf.py",
    "ops/eval/_eval610_local.py",
    "ops/eval/_rejudge_610.py",
    "ops/eval/_rejudge_flash.py",
    "ops/eval/_rejudge_reasoning.py",
    "ops/eval/_rejudge_strict.py",
    "ops/eval/_build_bench300v3.py",
    "ops/eval/_dedupe_bench300v3.py",
    "ops/eval/_fix_bench300v3_checks.py",
    "ops/eval/_merge_bench300v3.py",
    "ops/eval/_sanitize_bench300v3.py",
    "ops/eval/_topup_bench300v3.py",
    "ops/eval/_rescore_all.py",
    "ops/eval/_rescore_ms8.py",
    "ops/eval/_judge_bin.py",
    "ops/eval/_judge_bin_local.py",
    "ops/eval/_judge_ds_api.py",
    "ops/eval/_judge_ds_audit.py",
    "ops/eval/_judge_ds_audit_local.py",
    "ops/eval/_judge_ds_hf.py",
    "ops/eval/_judge_ds_local.py",
    "ops/eval/_judge_ds_multi.py",
    "ops/eval/_judge_ds_multi2.py",
    "ops/eval/_judge_gpt_api.py",
    "ops/eval/_judge_gpt_full.py",
    "ops/eval/_judge_gpt_pilot.py",
    "ops/eval/_judge_gpt_v815.py",
]

#: 保留：说话 37 / 书信 30 用的东西
KEEP = {
    "docs/bench/speech1123.json", "docs/bench/chat_eval_37.json", "docs/bench/letter30.json",
    "dist/20261123/speech_1123.json",
}


def main() -> int:
    moved, missing = [], 0
    for pat in GLOBS:
        for p in sorted(ROOT.glob(pat)):
            rel = p.relative_to(ROOT).as_posix()
            if rel in KEEP:
                continue
            if not p.exists():
                continue
            dst = ARCH / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            r = subprocess.run(["git", "mv", rel, dst.relative_to(ROOT).as_posix()],
                               cwd=ROOT, capture_output=True, text=True)
            if r.returncode != 0:
                # 未跟踪文件：直接搬
                try:
                    dst.write_bytes(p.read_bytes()) if p.is_file() else None
                    if p.is_dir():
                        import shutil
                        shutil.copytree(p, dst, dirs_exist_ok=True)
                        shutil.rmtree(p)
                    else:
                        p.unlink()
                    moved.append(rel)
                except Exception as e:
                    print(f"  ! {rel}: {e}")
                continue
            moved.append(rel)
    print(f"✅ 搬走 {len(moved)} 项 → {ARCH.relative_to(ROOT)}")
    for m in moved:
        print("   ", m)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
