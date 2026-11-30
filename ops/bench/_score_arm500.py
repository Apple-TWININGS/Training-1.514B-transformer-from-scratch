#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按 bench500 过滤一份 610 答卷，算规则分（可加语义重判）。

用法：
    python ops/bench/_score_arm500.py --answers .cache/v6_610.jsonl
    python ops/bench/_score_arm500.py --answers xxx.jsonl --json out.json

bench500 的定义在 docs/bench/bench500_ids.json（610 去 110 domain + 30 domain 哨兵）。
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "dist" / "judge_v5"))
sys.path.insert(0, str(REPO / "ops" / "bench"))

from judge import judge_item                      # noqa: E402
from _rejudge_deepseek import load_bench          # noqa: E402

IDS_PATH = REPO / "docs" / "bench" / "bench500_ids.json"


def load_ids(path: pathlib.Path = IDS_PATH) -> set[tuple[str, int]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    return {(str(x["suite"]), int(x["qid"])) for x in obj["ids"]}


def score(answers: str, ids: set[tuple[str, int]]) -> dict:
    bench = load_bench()
    dims = collections.Counter()
    total = collections.Counter()
    rows = 0
    for line in open(answers, encoding="utf-8"):
        r = json.loads(line)
        key = (str(r.get("suite")), int(r.get("qid", -1)))
        if key not in ids:
            continue
        it = bench.get(key)
        if not it:
            continue
        rows += 1
        total[it["dim"]] += 1
        if judge_item(it, str(r.get("text") or "")).get("ok"):
            dims[it["dim"]] += 1
    missing = len(ids) - rows
    return {
        "answers": str(answers),
        "n": rows,
        "missing": missing,
        "score": sum(dims.values()),
        "by_dim": {d: dims.get(d, 0) for d in sorted(total)},
        "total_by_dim": {d: total[d] for d in sorted(total)},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--ids", default=str(IDS_PATH))
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    ids = load_ids(pathlib.Path(a.ids))
    res = score(a.answers, ids)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
