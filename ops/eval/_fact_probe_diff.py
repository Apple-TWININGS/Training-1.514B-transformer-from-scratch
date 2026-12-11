#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对比两份 `_fact_probe.py` 结果，输出「学会了 / 学丢了 / 一直不会」的逐题差异。

用法：
    python ops/eval/_fact_probe_diff.py --base y_base.json --pilot y_pilot.json
"""
from __future__ import annotations

import argparse
import json
import pathlib


def load(p):
    d = json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
    return d, {r["id"]: r for r in d["items"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--pilot", required=True)
    a = ap.parse_args()
    b, bi = load(a.base)
    p, pi = load(a.pilot)

    print(f"== {pathlib.Path(a.base).name} → {pathlib.Path(a.pilot).name} ==")
    print(f"总体  {b['ok']}/{b['n']} = {b['acc']:.1%}  →  {p['ok']}/{p['n']} = {p['acc']:.1%}"
          f"  （Δ {p['ok']-b['ok']:+d} 题 / {(p['acc']-b['acc'])*100:+.1f}pp）")
    for dim in sorted(set(b["by_dim"]) | set(p["by_dim"])):
        x, y = b["by_dim"].get(dim, {"ok": 0, "n": 0}), p["by_dim"].get(dim, {"ok": 0, "n": 0})
        print(f"  {dim:<10} {x['ok']:>3}/{x['n']:<3} → {y['ok']:>3}/{y['n']:<3}"
              f"  Δ {y['ok']-x['ok']:+d}")

    gained = [pi[k] for k in pi if k in bi and pi[k]["ok"] and not bi[k]["ok"]]
    lost = [pi[k] for k in pi if k in bi and not pi[k]["ok"] and bi[k]["ok"]]
    print(f"\n学会（base 错 → pilot 对）：{len(gained)}")
    for r in gained:
        print(f"  + {r['id']:<4} {r.get('dim'):<9} {r['q'][:42]:<44} ans={r['answer']}")
    print(f"\n学丢（base 对 → pilot 错）：{len(lost)}")
    for r in lost:
        print(f"  - {r['id']:<4} {r.get('dim'):<9} {r['q'][:42]:<44} ans={r['answer']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
