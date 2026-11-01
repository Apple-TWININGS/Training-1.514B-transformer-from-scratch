#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""把 `bench300-v3` 补到 300 题：只对缺额的维度再生成一轮，其余不动。"""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, ".")
import importlib.util

spec = importlib.util.spec_from_file_location("b3", "ops/eval/_build_bench300v3.py")
b3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b3)  # type: ignore[union-attr]

OUT = pathlib.Path("docs/bench/bench300-v3.json")


def main() -> int:
    cur = json.loads(OUT.read_text(encoding="utf-8"))
    have = {}
    for it in cur:
        have[it["dim"]] = have.get(it["dim"], 0) + 1
    deficit = {d: n - have.get(d, 0) for d, n, _ in b3.DIMS}
    todo = {d: v for d, v in deficit.items() if v > 0}
    print("现有", len(cur), "缺额", todo)
    if not todo:
        print("已经够 300")
        return 0

    # 泄漏基准
    leak, old = set(), set()
    for p in b3.SFT.glob("*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    leak |= b3.grams(json.loads(line).get("prompt"))
                except json.JSONDecodeError:
                    pass
    for p in b3.OLD:
        if p.is_file():
            for it in json.loads(p.read_text(encoding="utf-8")):
                old |= b3.grams(it.get("q"))
    for it in cur:
        old |= b3.grams(it.get("q"))

    guide_of = {d: g for d, _, g in b3.DIMS}
    added = []
    for dim, need in todo.items():
        guard = 0
        while sum(1 for a in added if a["dim"] == dim) < need and guard < need * 6:
            guard += 1
            batch = min(6, need)
            got = b3._gen(dim, guide_of[dim], batch)
            for it in got:
                if b3.validate(it):
                    continue
                g = b3.grams(it.get("q"))
                if b3.overlap(g, leak) >= 0.3 or b3.overlap(g, old) >= 0.5:
                    continue
                if any(b3.overlap(g, b3.grams(a.get("q"))) >= 0.5 for a in added[-40:]):
                    continue
                old |= g
                added.append(it)
                if sum(1 for a in added if a["dim"] == dim) >= need:
                    break
        print(f"  {dim}: +{sum(1 for a in added if a['dim'] == dim)} / 缺 {need}")

    merged = cur + added
    for i, it in enumerate(merged, 1):
        it["id"] = i
        it.pop("id_old", None)
    OUT.write_text(json.dumps(merged, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"完成：{len(cur)} → {len(merged)} 题")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
