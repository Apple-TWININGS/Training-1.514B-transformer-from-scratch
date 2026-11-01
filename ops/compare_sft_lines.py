# -*- coding: utf-8 -*-
"""对比「老 SFT 线」和「现在 500M 的 SFT 混合」到底差在哪。

用户 2026-10-22 的原话：**「现在模型连话都说不利索」**，并给出两个实例：
    · 3 层 × 12 本、借出 15、买来 8 → 答 `3 × 12 = 24`
    · 小明比小红高、小红比小刚高 → 答"小刚不可能是小刚。是假想体，成立。"
所以这里只量三件事：**答案长度分布 / 推理痕迹 / 算术题占比**，不比别的。
"""
from __future__ import annotations

import collections
import json
import pathlib
import re

NEW = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\sft")
OLD = pathlib.Path(r"D:\my_projects\_dsh_gpu")

REASON = ("因为", "所以", "因此", "步骤", "先", "再", "然后", "=", "答：")
MATH = re.compile(r"\d+\s*[\+\-\*/×÷]\s*\d+")


def stats(name: str, rows: list[dict]) -> dict:
    ans = [str(x.get("answer") or "") for x in rows]
    ln = [len(re.sub(r"\s+", "", a)) for a in ans]
    ln.sort()
    n = len(ans)
    q = lambda p: ln[min(n - 1, int(n * p))] if n else 0
    return {
        "name": name,
        "n": n,
        "中位字数": q(0.5),
        "均值": round(sum(ln) / max(1, n), 1),
        "≤10字占比": round(sum(1 for x in ln if x <= 10) / max(1, n) * 100, 1),
        "≥60字占比": round(sum(1 for x in ln if x >= 60) / max(1, n) * 100, 1),
        "含推理痕迹": round(sum(1 for a in ans if any(k in a for k in REASON)) / max(1, n) * 100, 1),
        "含算式": round(sum(1 for a in ans if MATH.search(a)) / max(1, n) * 100, 1),
        "平均句号": round(sum(a.count("。") for a in ans) / max(1, n), 2),
    }


def load_new(p: pathlib.Path) -> list[dict]:
    return json.loads(p.read_text(encoding="utf-8"))["sft"]


def load_old(p: pathlib.Path) -> list[dict]:
    d = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(d, dict):
        for k in ("sft", "data", "rows", "items"):
            if k in d:
                return d[k]
        return []
    return d


def main() -> None:
    rows = []
    for name in ("n336_s11.json", "n336_s16.json", "lesson9_safe.json"):
        p = NEW / name
        if p.is_file():
            rows.append(stats("新线 " + name, load_new(p)))
    for p in sorted(OLD.glob("sft-qa5-v1*.json"))[:2] + sorted(OLD.glob("sft-qa5-v5.json"))[:1]:
        try:
            rows.append(stats("老线 " + p.name, load_old(p)))
        except Exception as exc:                       # noqa: BLE001
            print("读不了", p.name, type(exc).__name__)

    keys = ["n", "中位字数", "均值", "≤10字占比", "≥60字占比", "含推理痕迹", "含算式", "平均句号"]
    print(f"{'数据集':<26}" + "".join(f"{k:>10}" for k in keys))
    for r in rows:
        print(f"{r['name']:<26}" + "".join(f"{str(r[k]):>10}" for k in keys))


if __name__ == "__main__":
    main()
