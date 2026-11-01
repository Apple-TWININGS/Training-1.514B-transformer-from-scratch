# -*- coding: utf-8 -*-
"""把期中（219）与期末（118）**合并成一套题**：`docs/bench/bench_unified.json`（337 题）。

为什么合并（用户提议）：两卷本来就差得很大 ——
    期中：13 个维度、题面中位 26 字、**145 题带 struct 格式标记**、含 iq/know/know2/no_name；
    期末：8 个维度、题面中位 18 字、无 struct、更偏"一句话+判据关键词"。
同一臂在两卷上的分差能到 **+23 分**（qwen08base 期中 52.9 / 期末 29.8），说明它们**测的不是同一件事**。

合并规则：
    1. 期中只取**未训练过**的 219 题（原 300 减去错题本用过的 81 题）；
    2. 期末 118 题全取（与训练集零重合）；
    3. 维度按判据里的 `MERGE` 归并成 9 维：know/know2/no_name→knowledge，iq→reasoning；
    4. 每题保留自带判据（`check`）与 `max_tok`，`src` 记录来自哪一卷。

产物：
    docs/bench/bench_unified.json
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

R = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))
from research.bench_judge import MERGE, trained_qids  # noqa: E402

OUT = R / "docs" / "bench" / "bench_unified.json"


def main() -> int:
    mid = json.loads((R / "docs/bench/bench200.json").read_text(encoding="utf-8"))
    fin = json.loads((R / "docs/bench/bench_final.json").read_text(encoding="utf-8"))
    trained = trained_qids()

    items = []
    for it in mid:
        if it["id"] in trained:
            continue
        d = dict(it)
        d["src"] = "midterm"
        d["dim_raw"] = it["dim"]
        d["dim"] = MERGE.get(it["dim"], it["dim"])
        items.append(d)
    for it in fin:
        d = dict(it)
        d["src"] = "final"
        d["dim_raw"] = it["dim"]
        d["dim"] = MERGE.get(it["dim"], it["dim"])
        items.append(d)

    #: 题号可能撞（两卷各自从 1 开始），统一重新编号，保留原 qid
    for i, it in enumerate(items, 1):
        it["uid"] = i

    OUT.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    by_dim = collections.Counter(it["dim"] for it in items)
    by_src = collections.Counter(it["src"] for it in items)
    print(f"→ {OUT} · {len(items)} 题")
    print("  来源:", dict(by_src))
    print("  9 维:", dict(by_dim.most_common()))
    print("  带 struct 的题:", sum(1 for it in items if it.get("struct")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
