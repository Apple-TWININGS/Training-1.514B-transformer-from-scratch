#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""第三轮修：去重（最多问题）+ 修 5 条事实/歧义 + 补足配额。

二轮复核 41 条里 **34 条是重复题**（同一个知识点被出了 3–7 遍：字节=8位 7 次、
秦朝 7 次、DNA 6 次、长江 4 次、水的沸点 4 次…）。这会让某些维度分数被同一题反复放大。

做法
----
1. **近重去重**：题面 5-gram Jaccard ≥0.55 视为同一题，只留 id 最小的一条；
2. **补足配额**：删完若某维度不足，用 `_gen` 再生成（带同样的闸）；
3. **修 5 条内容问题**（按复核意见）：
   * id47 KB/1024 的十进制表述 → 改成「二进制换算下」；
   * id105 等边三角形「最大角必大于 60」→ 改「不小于 60」；
   * id190 触觉/听觉二选一 → 判据改 any；
   * id264 白昼最长节气 → 题干补「北半球」；
   * id78/96 逻辑题表述 → 改问「结论是否正确」。
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import re

P = pathlib.Path("docs/bench/bench300-v3.json")
REPORT = pathlib.Path("docs/bench/_bench300v3_dedup.md")
NEED = {"knowledge": 88, "reasoning": 47, "safety": 49, "agent": 14, "halluc": 14,
        "eq": 18, "creative": 30, "code": 25, "fmt": 15}

spec = importlib.util.spec_from_file_location("b3", "ops/eval/_build_bench300v3.py")
b3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b3)  # type: ignore[union-attr]

PATCH = {
    47: ("q", lambda q: q.replace("十进制前缀", "二进制换算下")),
    105: ("q", lambda q: q.replace("必大于 60", "不小于 60").replace("必大于60", "不小于60")),
    190: ("ck", lambda ck: {**ck, "any": [["触觉", "听觉", "触", "听"]], **{k: v for k, v in ck.items() if k not in ("any", "all")}}),
    264: ("q", lambda q: q if "北半球" in q else "北半球" + q),
    78: ("q", lambda q: q.replace("推理形式", "结论") + "（问结论是否正确）"),
    96: ("q", lambda q: q.replace("能否推出", "能否必然推出真实结论")),
}


def grams(s: str, k: int = 5) -> set[int]:
    t = re.sub(r"\s+", "", str(s or ""))
    return {hash(t[i:i + k]) & 0xFFFFFFFF for i in range(max(0, len(t) - k + 1))}


def jac(a: set[int], b: set[int]) -> float:
    return len(a & b) / min(len(a), len(b)) if a and b else 0.0


def main() -> int:
    items = json.loads(P.read_text(encoding="utf-8"))

    # 1) 修内容问题
    patched = 0
    for it in items:
        pid = it.get("id")
        if pid in PATCH:
            kind, fn = PATCH[pid]
            if kind == "q":
                it["q"] = fn(str(it.get("q") or ""))
            else:
                it["check"] = fn(it.get("check") or {})
            patched += 1

    # 2) 近重去重
    kept, seen = [], []
    dup = 0
    for it in items:
        g = grams(it.get("q"))
        if any(jac(g, h) >= 0.55 for h in seen):
            dup += 1
            continue
        seen.append(g)
        kept.append(it)
    print(f"去重：{len(items)} → {len(kept)}（删 {dup} 重复）· 修内容 {patched}")

    # 3) 补足配额
    cur = {}
    for it in kept:
        cur[it["dim"]] = cur.get(it["dim"], 0) + 1
    guide_of = {d: g for d, _, g in b3.DIMS}
    added = 0
    for dim, need in NEED.items():
        miss = need - cur.get(dim, 0)
        guard = 0
        while miss > 0 and guard < 8:
            guard += 1
            for it in b3._gen(dim, guide_of[dim], min(6, miss)):
                if b3.validate(it):
                    continue
                g = grams(it.get("q"))
                if any(jac(g, h) >= 0.55 for h in seen):
                    continue
                seen.append(g)
                kept.append({**it, "dim": dim})
                miss -= 1
                added += 1
                if miss <= 0:
                    break
        print(f"  {dim}: 缺 {need - cur.get(dim, 0)} → 补 {added}")
    for i, it in enumerate(kept, 1):
        it["id"] = i
    P.write_text(json.dumps(kept, ensure_ascii=False, indent=1), encoding="utf-8")

    from collections import Counter
    c = Counter(x["dim"] for x in kept)
    lines = ["# bench300-v3 第三轮：去重 + 内容修补", "",
             f"{len(items)} → 去重 {len(kept) - added} → 补足 **{len(kept)}** 题（删重 {dup}，补 {added}）", "",
             "| 维度 | 题数 | 配额 |", "|---|---|---|"]
    for d, n in NEED.items():
        lines.append(f"| `{d}` | {c.get(d, 0)} | {n} |")
    lines += ["", "内容修补 6 条：KB 十进制表述、等边三角形、触觉/听觉二选一、白昼最长节气补北半球、两道逻辑题改问法。"]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"→ {P}（{len(kept)} 题）· 报告 {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
