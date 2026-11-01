# -*- coding: utf-8 -*-
"""把「难度分级工具调用」的结果打分并出表。"""
from __future__ import annotations

import json
import pathlib
import sys

R = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
sys.path.insert(0, str(R))
from research.bench_judge import judge_item  # noqa: E402

ITEMS = {it["id"]: it for it in
         json.loads((R / "docs/bench/工具调用-分级30题.json").read_text(encoding="utf-8"))}
TIERS = ["easy", "mid", "hard"]


def load(p: pathlib.Path) -> dict[int, dict]:
    d = {}
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                d.setdefault(r["qid"], r)
    return d


def main() -> int:
    rows = []
    for p in sorted((R / "docs/bench/graded").glob("*.jsonl")):
        arm = p.stem.replace("graded_", "")
        d = load(p)
        per = {}
        for tier in TIERS:
            qs = [q for q, it in ITEMS.items() if it["tier"] == tier]
            ok = sum(1 for q in qs if q in d and
                     judge_item(ITEMS[q], d[q]["text"], d[q].get("stop_why", "eos"))["ok"])
            per[tier] = (ok, len(qs))
        rows.append((arm, per))
    if not rows:
        print("没有结果文件")
        return 1

    w = max(len(r[0]) for r in rows) + 2
    print(f"{'臂':<{w}}" + "".join(f"{t:>10}" for t in TIERS) + f"{'合计':>10}")
    for arm, per in rows:
        tot = sum(o for o, _ in per.values())
        n = sum(x for _, x in per.values())
        print(f"{arm:<{w}}" + "".join(f"{per[t][0]}/{per[t][1]:>4}" for t in TIERS) + f"{tot}/{n:>7}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
