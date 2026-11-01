# -*- coding: utf-8 -*-
"""给 N336S 的跑分结果打分（本地跑，用仓库里最新的 judge v2 + 代码净化闸）。

口径与排行榜一致：
    - 期末 118：bench_final.json 的题面 + judge_item；
    - 期中 219：bench200.json 里**没训练过**的那批（trained_qids 扣掉）；
    - 汇总：维度等权（9 个能力维）与逐题严格率都给。
"""
from __future__ import annotations

import collections
import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from research.bench_judge import (judge_item, score_dim_eq, score_strict,
                                  trained_qids, report_dims, MERGE)  # noqa: E402

BENCH = pathlib.Path("docs/bench")
OUT = BENCH / os.environ.get("OUT_DIR", "n336s")
TAG = os.environ.get("TAG", "N336S")


def load(path: pathlib.Path) -> dict[int, dict]:
    d = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            d[int(r["qid"])] = r
    return d


def grade(items: list[dict], gens: dict[int, dict], exclude: set[int] | None = None) -> dict:
    rows = []
    for it in items:
        qid = int(it["id"])
        if exclude and qid in exclude:
            continue
        g = gens.get(qid)
        if g is None:
            continue
        j = judge_item(it, g["text"], g.get("stop_why", "eos"))
        rows.append({"qid": qid, "dim": MERGE.get(it["dim"], it["dim"]), "ok": bool(j.get("ok")), "why": j.get("why", ""),
                     "q": it.get("q", "")[:60], "text": g["text"][:200]})
    return rows


def report(name: str, rows: list[dict]) -> None:
    by_dim = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        by_dim[r["dim"]][1] += 1
        by_dim[r["dim"]][0] += int(r["ok"])
    dims = {k: v[0] / v[1] for k, v in by_dim.items() if v[1]}
    strict = sum(r["ok"] for r in rows) / max(1, len(rows))
    print(f"\n=== {name} ===")
    print(f"  逐题严格率 {strict*100:.1f}%  ({sum(r['ok'] for r in rows)}/{len(rows)})")
    print(f"  维度等权   {sum(dims.values())/max(1,len(dims))*100:.1f}%  （{len(dims)} 维）")
    for k, v in sorted(by_dim.items(), key=lambda kv: -kv[1][1]):
        print(f"    {k:12s} {v[0]:2d}/{v[1]:2d}  {v[0]/v[1]*100:5.1f}%")


def main() -> int:
    final_items = json.loads((BENCH / "bench_final.json").read_text(encoding="utf-8"))
    bench_items = json.loads((BENCH / "bench200.json").read_text(encoding="utf-8"))
    tr = trained_qids()

    f_rows = grade(final_items, load(OUT / f"final_{TAG}.jsonl"))
    report("期末 118", f_rows)
    #: ⚠️ 别用 `set(range(1, 10**9))` 做全集 —— 那是 10 亿个 int，直接 MemoryError。
    #: 这里改成"排除训练过的 qid"。
    m_rows = grade(bench_items, load(OUT / f"bench_{TAG}.jsonl"), exclude=tr)
    report("期中 219（未训练部分）", m_rows)

    print("\n=== 逐维明细（期末：逐题命中 + 空答数）===")
    gens = load(OUT / f"final_{TAG}.jsonl")
    by_dim = collections.defaultdict(lambda: {"n": 0, "ok": 0, "empty": 0})
    for it in final_items:
        g = gens.get(int(it["id"]))
        if not g:
            continue
        d = by_dim[it["dim"]]
        d["n"] += 1
        d["ok"] += int(judge_item(it, g["text"], g.get("stop_why", "eos")).get("ok"))
        d["empty"] += int(len(g["text"].strip()) < 2)
    for k, v in sorted(by_dim.items(), key=lambda kv: -kv[1]["n"]):
        print(f"  {k:12s} {v['ok']:2d}/{v['n']:2d} · 空答 {v['empty']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
