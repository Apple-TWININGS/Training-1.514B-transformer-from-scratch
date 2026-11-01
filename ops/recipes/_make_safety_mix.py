# -*- coding: utf-8 -*-
"""把「成对情境」配成一轮训练集：70 条对子 + 130 条通识（防止只学安全把别的忘掉）。

为什么不是纯 70 条：70 条 ÷ 批 8 ≈ 9 步一个 epoch，跑 400 步就是 **44 遍**——
那不是"学判别"，是"背这 35 对"。混入通识样本把 epoch 压到 ~16 遍，同时保住其他列。

用法：python ops/recipes/_make_safety_mix.py --pairs ... --out ... [--general 130]
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random

GENERAL_BUCKETS = ("knowledge", "halluc", "eq_fmt", "fmt")
POOLS = sorted(pathlib.Path(r"D:\my_projects").glob("_lesson*/lesson*_mix.jsonl"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--general", type=int, default=130)
    ap.add_argument("--seed", type=int, default=20261018)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    pairs = [json.loads(l) for l in pathlib.Path(a.pairs).read_text(encoding="utf-8").splitlines() if l.strip()]
    pool: list[dict] = []
    seen: set[tuple] = set()
    for p in POOLS:
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("bucket") not in GENERAL_BUCKETS:
                continue
            key = (r["q"], r["a"])
            if key in seen:
                continue
            seen.add(key)
            pool.append({"q": r["q"], "a": r["a"]})
    rng.shuffle(pool)
    general = pool[: a.general]

    rows = [{"prompt": "问：" + r["q"] + "\n答：", "answer": r["a"]} for r in pairs + general]
    rng.shuffle(rows)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"sft": rows}, ensure_ascii=False), encoding="utf-8")
    print(f"{len(rows)} 条（对子 {len(pairs)} + 通识 {len(general)}）→ {out} · "
          f"{dict(collections.Counter(r['bucket'] for r in pairs))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
