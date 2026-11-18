# -*- coding: utf-8 -*-
"""checkpoint 轨迹：把若干个 checkpoint 按训练量打分，产出可画图的 JSON（2026-11-18）

为什么需要：v1→v4 只有四个点，看不出「能力随训练时间怎么走」。把中间 checkpoint 也按
610 打分连成曲线，才是「评测在训练回路里」的直接证据。

用法（在 021 上跑，GPU）：
    /root/miniconda3/bin/python ops/eval/_traj_eval.py --jobs docs/bench/traj_jobs.json
每个 job：{"label": "...", "ckpt": "/path/x.pt", "kind": "base|sft",
          "tokens_b": 20.4, "step": 103720}
结果追加到 `docs/bench/traj610.json`（同 label 覆盖，不重复跑）。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
TRAJ = ROOT / "docs" / "bench" / "traj610.json"
EVAL = ROOT / "ops" / "eval" / "_eval610.py"


def load() -> dict:
    if TRAJ.is_file():
        return json.loads(TRAJ.read_text(encoding="utf-8"))
    return {"points": []}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out-dir", default="/root/autodl-tmp/traj")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    jobs = json.loads(pathlib.Path(a.jobs).read_text(encoding="utf-8"))
    if isinstance(jobs, dict):
        jobs = jobs["jobs"]
    traj = load()
    done = {p["label"] for p in traj["points"]}
    outdir = pathlib.Path(a.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    for j in jobs:
        label = j["label"]
        if label in done and not a.force:
            print(f"[skip] {label} 已有分数 {next(p['total'] for p in traj['points'] if p['label']==label)}")
            continue
        ck = pathlib.Path(j["ckpt"])
        if not ck.is_file():
            print(f"[miss] {label}: {ck} 不存在，跳过")
            continue
        out = outdir / f"{label.replace('/', '_')}_610.json"
        t0 = time.time()
        print(f"[eval] {label} ← {ck}  ({ck.stat().st_size/1e9:.2f} GB)", flush=True)
        r = subprocess.run([sys.executable, str(EVAL), "--ckpt", str(ck), "--out", str(out)],
                           cwd=str(ROOT), capture_output=True, text=True)
        if r.returncode != 0:
            print(f"  [fail] {r.stderr[-400:]}")
            continue
        summ = json.loads(out.read_text(encoding="utf-8"))["suites"]
        pt = {"label": label, "kind": j.get("kind", "base"),
              "tokens_b": j.get("tokens_b"), "step": j.get("step"),
              "sft_step": j.get("sft_step"),
              "ckpt": str(ck), "judge": "v5.6",
              "total": summ["total"]["ok"], "v3": summ["v3"]["ok"],
              "tool": summ["tool"]["ok"], "supp": summ["supp"]["ok"],
              "trick": (summ.get("trick") or {}).get("ok"),
              "minutes": round((time.time() - t0) / 60, 1)}
        traj["points"] = [p for p in traj["points"] if p["label"] != label] + [pt]
        traj["points"].sort(key=lambda p: (p.get("tokens_b") or 0, p.get("step") or 0))
        TRAJ.write_text(json.dumps(traj, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  → {pt['total']}/610  ({pt['minutes']} 分钟)")

    print(f"\n轨迹点共 {len(traj['points'])} 个 → {TRAJ}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
