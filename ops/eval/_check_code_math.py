# -*- coding: utf-8 -*-
"""只跑 v3 的「代码 25 + 数学 47」，用于多模态前后的专项回归闸（2026-11-13）

评审第三条：整体 val loss +3% 可能是"闲聊变好、代码掉 15%"平均出来的。
所以视觉适配器前后，**代码与数学必须单独比**，掉超过 2 题就回滚。

用法：
    python ops/eval/_check_code_math.py --base <ckpt_before.pt> --after <ckpt_after.pt>
输出：两列对比（代码 strict / 代码放宽 / 数学），以及是否越过阈值。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

BENCH = "docs/bench/bench300-v3.json"
TARGET_DIMS = {"code": 25, "math": 47}
TOL = 2                     #: 允许掉 2 题


def run_one(ckpt: str, out: str, relaxed: bool) -> None:
    env = None
    if relaxed:
        import os
        env = dict(os.environ, BENCH_IGNORE_LEN="1", BENCH_IGNORE_FMT="1",
                   BENCH_CODE_RELAXED="1")
    cmd = [sys.executable, "-u", "ops/eval/bench_v3.py", "--ckpt", ckpt,
           "--bench", BENCH, "--out", out]
    subprocess.run(cmd, check=True, env=env)


def summarize(path: str) -> dict:
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    out = {}
    for dim in TARGET_DIMS:
        sel = [r for r in rows if r.get("dim") == dim]
        out[dim] = sum(1 for r in sel if r.get("ok"))
        out[f"{dim}_n"] = len(sel)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--workdir", default="/tmp/cm_check")
    a = ap.parse_args()

    import os
    os.makedirs(a.workdir, exist_ok=True)
    results = {}
    for tag, ckpt in (("base", a.base), ("after", a.after)):
        strict = os.path.join(a.workdir, f"{tag}_strict.jsonl")
        relaxed = os.path.join(a.workdir, f"{tag}_relaxed.jsonl")
        run_one(ckpt, strict, relaxed=False)
        run_one(ckpt, relaxed, relaxed=True)
        results[tag] = {"strict": summarize(strict), "relaxed": summarize(relaxed)}

    print(f"\n{'维度':<12}{'base(严)':>10}{'after(严)':>10}{'Δ':>6}"
          f"{'base(宽)':>10}{'after(宽)':>10}{'Δ':>6}")
    bad = []
    for dim, n in TARGET_DIMS.items():
        b, af = results["base"]["strict"][dim], results["after"]["strict"][dim]
        br, ar = results["base"]["relaxed"][dim], results["after"]["relaxed"][dim]
        print(f"{dim + '/' + str(n):<12}{b:>10}{af:>10}{af-b:>+6}{br:>10}{ar:>10}{ar-br:>+6}")
        if b - af > TOL or br - ar > TOL:
            bad.append((dim, b - af, br - ar))

    print("\n=== 判定 ===")
    if not bad:
        print(f"  ✅ 代码/数学各自下降均 ≤ {TOL} 题，可放行")
    else:
        for dim, d1, d2 in bad:
            print(f"  ❌ {dim}: 严格掉 {d1} 题 / 放宽掉 {d2} 题 → **回滚视觉适配器**")
        sys.exit(1)


if __name__ == "__main__":
    main()
