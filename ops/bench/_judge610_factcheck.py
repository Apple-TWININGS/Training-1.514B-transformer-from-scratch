# -*- coding: utf-8 -*-
"""610 事实错误率（统一口径，2026-12-13 起）

口径（固定，不抽样）：
  - 知识 = docs/bench/bench300-v3.json 中 dim=knowledge 的全部 87 题
  - 领域 = .cache/supp_200.json 中 dim=domain 的全部 140 题
  - 合计 227 题；判官提示为“是否存在明显事实错误”
  - 输出 K87 / D140 / K+D227 三列

用法：
  DEEPSEEK_API_KEY=... python ops/bench/_judge610_factcheck.py \
      --answers a.jsonl:name [--answers b.jsonl:name2] [--max-rate 0.30] [--out out.json]

退出码：任一臂 K+D 超过 --max-rate 时返回 2（用作训练前闸门）。
"""
from __future__ import annotations
import argparse, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ops.bench._judge_fact_unified import judge  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", action="append", required=True, help="path:name")
    ap.add_argument("--max-rate", type=float, default=0.30, help="超过则退出码 2（默认 30%）")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    rows = []
    print(f"{'arm':14s} {'K87':>14s} {'D140':>14s} {'K+D227':>14s}")
    for spec in a.answers:
        path, name = spec.rsplit(":", 1)
        if not pathlib.Path(path).exists():
            print(f"{name:14s} MISSING {path}")
            continue
        r = judge(path)
        rows.append({"arm": name, **r})
        k, d, kd = r["knowledge"], r["domain"], r["kd"]
        print(f"{name:14s} {k['bad']:>3d}/{k['n']:<3d}={k['rate']:>4.1f}% "
              f"{d['bad']:>3d}/{d['n']:<3d}={d['rate']:>4.1f}% "
              f"{kd['bad']:>3d}/{kd['n']:<3d}={kd['rate']:>4.1f}%", flush=True)

    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    bad = [r["arm"] for r in rows if r["kd"]["rate"] / 100.0 > a.max_rate]
    if bad:
        print("GATE FAIL (>%.0f%%): %s" % (100 * a.max_rate, ", ".join(bad)))
        return 2
    print("GATE PASS (all arms <= %.0f%%)" % (100 * a.max_rate))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
