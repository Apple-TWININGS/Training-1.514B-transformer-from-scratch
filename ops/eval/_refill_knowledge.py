#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""补齐 knowledge 维度最后 16 题（带上「已出过的题」清单，避免又出重复）。

为什么要单独补
--------------
上一轮 `_gen` 不知道哪些题已经出过，所以反复生成「长江/秦朝/DNA/水沸点」这些常见题，
被近重闸全部拒掉，knowledge 只从 56 补到 72，还差 16。
这里把**已有的 72 道 knowledge 题面**塞进 prompt 当黑名单，并明确要求「换知识点」。
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import re

P = pathlib.Path("docs/bench/bench300-v3.json")

spec = importlib.util.spec_from_file_location("b3", "ops/eval/_build_bench300v3.py")
b3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b3)  # type: ignore[union-attr]


def grams(s: str, k: int = 5) -> set[int]:
    t = re.sub(r"\s+", "", str(s or ""))
    return {hash(t[i:i + k]) & 0xFFFFFFFF for i in range(max(0, len(t) - k + 1))}


def jac(a, b) -> float:
    return len(a & b) / min(len(a), len(b)) if a and b else 0.0


def main() -> int:
    items = json.loads(P.read_text(encoding="utf-8"))
    have_k = [x for x in items if x["dim"] == "knowledge"]
    seen = [grams(x.get("q")) for x in have_k]
    avoid = "；".join(str(x.get("q"))[:26] for x in have_k[-30:])
    need = 88 - len(have_k)
    print(f"knowledge 现有 {len(have_k)}，缺 {need}")

    guide = ("中文常识/史地/理化生/计算机基础。答案 2–30 字。check 用 any 给同义写法。"
             f"**以下这些知识点已经出过，绝对不要重复**：{avoid}。"
             "请换完全不同的知识点（例如：古代科技/世界地理/生物分类/音乐美术常识/生活物理）。")
    added = 0
    guard = 0
    while need - added > 0 and guard < 10:
        guard += 1
        got = b3._gen("knowledge", guide, min(6, need - added))
        for it in got:
            if b3.validate(it):
                continue
            g = grams(it.get("q"))
            if any(jac(g, h) >= 0.45 for h in seen):
                continue
            seen.append(g)
            items.append({**it, "dim": "knowledge"})
            added += 1
            if added >= need:
                break
        print(f"  轮 {guard}: 补 {added}/{need}", flush=True)

    for i, it in enumerate(items, 1):
        it["id"] = i
    P.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    print("总数", len(items), dict(Counter(x["dim"] for x in items)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
