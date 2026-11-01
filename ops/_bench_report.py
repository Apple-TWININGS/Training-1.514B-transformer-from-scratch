# -*- coding: utf-8 -*-
"""出 200/204 题的表：**两种总分并排**，并把每个维度单独列出来。

为什么要有两种总分：

- `strict`（逐题平均）是历史口径，报告里的旧数字都是它，换掉就没法对照；
- `dim-eq`（**维度等权**）才是公平口径：`instr` 35 题、`safety` 16 题，
  逐题平均等于让题多的维度说话更响；而且知识面被拆成 `know`/`know2` 两批，
  逐题平均会**双计**一次。我们的臂语料只有几百 B token，知识题给到 40/204
  已经占两成，再按题数放大就是不公平。

用法：
    python ops/_bench_report.py _bench200b_v3.jsonl [更多 jsonl ...] [--md 出来.md]
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

R = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))

from research.bench_judge import (  # noqa: E402
    rates, report_dims, score_dim_eq, score_strict)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="跑分产物（jsonl，一行一条）")
    ap.add_argument("--bench", default=str(R / "docs" / "bench" / "bench200.json"))
    ap.add_argument("--md", default="")
    a = ap.parse_args()

    items = {it["id"]: it for it in json.loads(pathlib.Path(a.bench).read_text(encoding="utf-8"))}
    recs: dict[str, dict] = collections.defaultdict(dict)
    for f in a.runs:
        for line in pathlib.Path(f).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if d["qid"] in items:
                recs[d["model"]][d["qid"]] = d

    dims = report_dims()
    head = f'{"模型":<14}{"逐题平均":>9}{"维度等权":>9}' + "".join(f"{d:>12}" for d in dims)
    print(head)
    print("-" * len(head))
    rows = []
    for m, rs in sorted(recs.items()):
        ok, n = score_strict(items, rs)
        eq, nd = score_dim_eq(items, rs)
        cells = []
        rmap = rates(items, rs)
        for d in dims:
            got, tot = rmap.get(d, (0, 0))
            cells.append(f"{got}/{tot}")
        print(f"{m:<14}{ok / n * 100:>8.1f}%{eq:>8.1f}%" + "".join(f"{c:>12}" for c in cells))
        rows.append({"m": m, "strict": f"{ok}/{n} · {ok / n * 100:.1f}%",
                     "dimeq": f"{eq:.1f}%", "cells": cells})

    if a.md:
        L = ["# 200/204 题：两种总分与分维度结果", "",
             "> 判据 `docs/bench/bench200.json` · 判分 `research/bench_judge.py` · "
             "口径：上限 256 token · 判据 v2 · 硬禁只禁生成内部", "",
             "> **逐题平均** = 历史口径（题多的维度权重大，且 `know`/`know2` 双计）；",
             "> **维度等权** = 九个维度各算一次率再平均（知识面合并成 `knowledge`，只占 1/9）。",
             "", "| 模型 | 逐题平均 | 维度等权 | " + " | ".join(f"`{d}`" for d in dims) + " |",
             "|---" * (len(dims) + 3) + "|"]
        for r in rows:
            L.append(f"| `{r['m']}` | {r['strict']} | **{r['dimeq']}** | "
                     + " | ".join(r["cells"]) + " |")
        pathlib.Path(a.md).write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
        print(f"\n→ {a.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
