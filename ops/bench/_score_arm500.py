#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按 bench500 过滤一份 610 答卷，算规则分（可加语义重判）。

用法：
    python ops/bench/_score_arm500.py --answers .cache/v6_610.jsonl
    python ops/bench/_score_arm500.py --answers xxx.jsonl --json out.json

bench500 的定义在 docs/bench/bench500_ids.json（610 去 110 domain + 30 domain 哨兵）。

硬门槛：默认要求答卷是**完整 610 题、无重复**。生成进程若还在跑（训练没停/评测未收尾），
答卷会被边写边拷，残卷分数会偏低；这种卷直接拒绝打分，冒烟才用 --allow-partial。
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
#: 610 = v3 285 + tool 125 + supp 200；board610 的完整行数
EXPECTED_610 = 610


def load_ids(path: pathlib.Path = IDS_PATH) -> set[tuple[str, int]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    return {(str(x["suite"]), int(x["qid"])) for x in obj["ids"]}


def check_complete(path: pathlib.Path, expect_rows: int = EXPECTED_610) -> dict:
    """打分前硬门槛：整卷必须写完（默认 610 行）且没有重复题。"""
    seen: set[tuple[str, int]] = set()
    dupes: list[tuple[str, int]] = []
    rows = 0
    for ln, line in enumerate(open(path, encoding="utf-8"), 1):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"答卷不是完整 JSONL（第 {ln} 行）：{exc}") from exc
        key = (str(r.get("suite")), int(r.get("qid", -1)))
        if key in seen:
            dupes.append(key)
        seen.add(key)
        rows += 1
    if dupes:
        raise SystemExit(f"答卷有 {len(dupes)} 条重复题（示例 {dupes[:3]}），拒绝打分")
    if rows != expect_rows:
        raise SystemExit(
            f"答卷不完整：{rows}/{expect_rows} 行。生成仍在跑（训练未停/评测未收尾）时拷出来的"
            f"残卷不该打分；等跑完再拷。确需冒烟请加 --allow-partial。"
        )
    return {"rows": rows, "unique": len(seen), "checked": True}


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
    ap.add_argument("--expect-rows", type=int, default=EXPECTED_610,
                    help="整卷应有行数（默认 610）")
    ap.add_argument("--allow-partial", action="store_true",
                    help="冒烟用：跳过整卷完整性门槛")
    a = ap.parse_args()
    board = {"rows": None, "unique": None, "checked": False}
    if not a.allow_partial:
        board = check_complete(pathlib.Path(a.answers), a.expect_rows)
    ids = load_ids(pathlib.Path(a.ids))
    res = score(a.answers, ids)
    if res["missing"] and not a.allow_partial:
        raise SystemExit(
            f"bench500 缺 {res['missing']} 题（题库/答卷不匹配），拒绝出分"
        )
    res["board"] = board
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
