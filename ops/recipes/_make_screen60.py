# -*- coding: utf-8 -*-
"""给「合并候选筛选」固定一份 60 题的小卷子（按维度分层），筛完再上全卷。

为什么固定：合并要试 3–4 种方法，每个都跑 300 题太贵；但**必须用同一批题**才可比。
所以按维度各取 6–7 题，写死成 `docs/bench/screen60.json`，以后所有筛选都用它。

用法：python ops/recipes/_make_screen60.py
"""
from __future__ import annotations

import json
import pathlib

R = pathlib.Path(__file__).resolve().parent.parent
PER_DIM = 7


def main() -> int:
    bench = json.loads((R / "docs/bench/bench200.json").read_text(encoding="utf-8"))
    by: dict[str, list[dict]] = {}
    for it in bench:
        by.setdefault(it["dim"], []).append(it)
    picked = []
    for dim, items in by.items():
        #: 取 id 最小/最大各一半，保证难度不偏（题号是按生成顺序排的）
        step = max(1, len(items) // PER_DIM)
        picked += items[::step][:PER_DIM]
    ids = sorted(it["id"] for it in picked)
    out = R / "docs/bench/screen60.json"
    out.write_text(json.dumps(ids, ensure_ascii=False), encoding="utf-8")
    dims = {it["id"]: it["dim"] for it in bench}
    import collections
    print(f"{len(ids)} 题 → {out}")
    print("维度分布：", dict(collections.Counter(dims[i] for i in ids)))
    print("题号：", ",".join(map(str, ids)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
