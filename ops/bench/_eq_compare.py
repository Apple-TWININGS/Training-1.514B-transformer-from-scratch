# -*- coding: utf-8 -*-
"""把 610「EQ 维度」的规则判据分数与 DeepSeek 重判分数并列，检查合并榜 EQ 是否虚高。

输出：
  · docs/bench/_rejudge_deepseek/eq_compare.json（每模型 eq 旧/新）
  · 终端表格：API 模型 / 外部 HF / 我们自己的 V11 臂的 eq 旧分 vs 重判分

用法（主重判跑完后）：
  python ops/bench/_eq_compare.py
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/bench/_rejudge_deepseek"
RAW = ROOT / "docs/_archive-610-20261123/dist/api_runs"
HF = RAW / "eval_hf"
V11 = ROOT / ".cache/v11eval"


def load_bench() -> dict:
    bench = {}
    for suite, p in [("v3", ROOT / "docs/bench/bench300-v3-1123.json"),
                     ("tool", ROOT / "docs/_archive-610-20261123/dist/20261122/bench/tool_125.json"),
                     ("supp", ROOT / "docs/_archive-610-20261123/dist/20261122/bench/supp_200.json")]:
        for it in json.loads(p.read_text(encoding="utf-8")):
            bench[(suite, int(it["id"]))] = it
    return bench


def dims_of(rows: list[dict]) -> dict:
    import collections
    c = collections.Counter()
    n = collections.Counter()
    for r in rows:
        n[r["dim"]] += 1
        if r["new_ok"]:
            c[r["dim"]] += 1
    return {k: (c[k], n[k]) for k in n}


def main() -> int:
    bench = load_bench()
    out = {}
    # 1) 重判产物
    for p in sorted(OUT.glob("*.jsonl")):
        rows = [json.loads(l) for l in p.open(encoding="utf-8")]
        out[p.stem] = {"src": "deepseek", "dims": dims_of(rows)}
    # 2) 我们自己的 V11 臂（本地答卷，规则判据旧分在 board_v11_partial）
    v11 = json.loads((ROOT / ".cache/board_v11_partial.json").read_text(encoding="utf-8"))
    for name, f in [("V11-v2", "sft_v11v2_610.jsonl"), ("V11-large", "sft_v11large_610.jsonl"),
                    ("V11-probe", "sft_v11probe_610.jsonl")]:
        p = V11 / f
        if not p.is_file():
            continue
        rows = [json.loads(l) for l in p.open(encoding="utf-8")]
        eq_old = v11.get(name, {}).get("dims", {}).get("eq", {})
        out[name] = {"src": "ours-sheet", "eq_old": eq_old, "n_rows": len(rows)}
    # 打印 EQ 对比
    print(f"{'model':24s} {'eq_old':>7s} {'eq_new':>7s} {'Δ':>4s}")
    for name, r in sorted(out.items()):
        dims = r.get("dims") or {}
        eq = dims.get("eq")
        old = r.get("eq_old", {}).get("ok")
        if eq or old is not None:
            newv = eq[0] if eq else None
            d = (newv - old) if (newv is not None and old is not None) else ""
            print(f"{name:24s} {str(old):>7s} {str(newv):>7s} {str(d):>4s}")
    (OUT / "eq_compare.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
