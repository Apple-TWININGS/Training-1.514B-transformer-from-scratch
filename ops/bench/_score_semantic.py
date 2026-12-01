#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""给一份 610 答卷同时算 **610 / 500 规则 + 语义**（DeepSeek 重判规则判错题）。

口径与 `docs/bench/bench500-20261130.md` 一致：
  语义 = 规则通过 + DeepSeek 对规则判错题的语义重判通过。
  500 = 按 `docs/bench/bench500_ids.json` 过滤（610 去 110 domain，留 30 哨兵）。

用法：
    $env:DEEPSEEK_API_KEY="..."
    python ops/bench/_score_semantic.py --answers .cache/v9_610.jsonl --name v9-clean
    python ops/bench/_score_semantic.py --answers .cache/v9_610.jsonl --name v9 --judge-limit 20  # 冒烟

输出：打印 610/500 的 rule/semantic 与分维；`--json` 落盘逐题判定（默认 .cache/sem_<name>.json）。
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "dist" / "judge_v5"))
sys.path.insert(0, str(REPO / "ops" / "bench"))

from judge import judge_item                                   # noqa: E402
from _rejudge_deepseek import call_ds, load_bench, spec_text   # noqa: E402
from _score_arm500 import EXPECTED_610, check_complete, load_ids  # noqa: E402


def judge_rows(answers: pathlib.Path, bench: dict) -> list[dict]:
    rows = []
    for line in answers.open(encoding="utf-8"):
        r = json.loads(line)
        key = (str(r.get("suite")), int(r.get("qid", -1)))
        it = bench.get(key)
        if not it:
            continue
        rows.append({
            "suite": key[0], "qid": key[1], "dim": it.get("dim"),
            "q": it.get("q"), "check": spec_text(it), "text": r.get("text") or "",
            "old_ok": bool(judge_item(it, r.get("text") or "").get("ok")),
        })
    return rows


def semantic_judge(todo: list[dict], workers: int, batch: int,
                   limit: int = 0) -> dict[tuple[str, int], tuple[int, str]]:
    if limit:
        todo = todo[:limit]
    batches = [todo[i:i + batch] for i in range(0, len(todo), batch)]
    out: dict[tuple[str, int], tuple[int, str]] = {}

    def work(b: list[dict]):
        items = [{"id": i + 1, "q": (r["q"] or "")[:300], "req": r["check"],
                  "a": (r["text"] or "")[:900]} for i, r in enumerate(b)]
        return b, call_ds(items)

    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for b, res in ex.map(work, batches):
            for i, r in enumerate(b):
                got = res.get(i + 1)
                out[(r["suite"], r["qid"])] = (got[0], got[1]) if got else (-1, "judge失败")
    return out


def summarize(rows: list[dict], verdict: dict, ids500: set[tuple[str, int]], scope: str) -> dict:
    rule = sem = 0
    by_rule: collections.Counter = collections.Counter()
    by_sem: collections.Counter = collections.Counter()
    total: collections.Counter = collections.Counter()
    for r in rows:
        key = (r["suite"], r["qid"])
        if scope == "500" and key not in ids500:
            continue
        total[r["dim"]] += 1
        if r["old_ok"]:
            rule += 1
            sem += 1
            by_rule[r["dim"]] += 1
            by_sem[r["dim"]] += 1
        else:
            v = verdict.get(key)
            if v and v[0] == 1:
                sem += 1
                by_sem[r["dim"]] += 1
    n = sum(total.values())
    return {"n": n, "rule": rule, "semantic": sem,
            "by_dim_rule": dict(sorted(by_rule.items())),
            "by_dim_semantic": dict(sorted(by_sem.items())),
            "total_by_dim": dict(sorted(total.items()))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--json", default=None)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--judge-limit", type=int, default=0,
                    help="冒烟用：最多重判多少条（>0 时总分为非权威）")
    ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args()
    if not __import__("os").environ.get("DEEPSEEK_API_KEY"):
        raise SystemExit("缺 DEEPSEEK_API_KEY")

    answers = pathlib.Path(a.answers)
    if not a.allow_partial:
        check_complete(answers, EXPECTED_610)
    bench = load_bench()
    rows = judge_rows(answers, bench)
    ids500 = load_ids()
    name = a.name or answers.stem

    fails = [r for r in rows if not r["old_ok"]]
    print(f"{name}: 卷面 {len(rows)} 题，规则通过 {sum(r['old_ok'] for r in rows)}，"
          f"待重判 {len(fails)}", flush=True)
    verdict = semantic_judge(fails, a.workers, a.batch, a.judge_limit) if fails else {}
    if a.judge_limit:
        print(f"  [冒烟] 只重判了 {len(verdict)}/{len(fails)}，下面总分非权威", flush=True)

    res610 = summarize(rows, verdict, ids500, "610")
    res500 = summarize(rows, verdict, ids500, "500")
    res = {
        "answers": str(answers), "name": name, "rows": len(rows),
        "judged": len(verdict), "judge_limit": a.judge_limit,
        "610": res610, "500": res500,
        "items": [{"suite": r["suite"], "qid": r["qid"], "dim": r["dim"],
                   "old_ok": r["old_ok"],
                   "new_ok": r["old_ok"] or bool(verdict.get((r["suite"], r["qid"]), (-1, ""))[0] == 1),
                   "reason": verdict.get((r["suite"], r["qid"]), (-1, ""))[1]}
                  for r in rows],
    }
    print(f"610: 规则 {res610['rule']}/610 | 语义 {res610['semantic']}/610", flush=True)
    print(f"500: 规则 {res500['rule']}/500 | 语义 {res500['semantic']}/500", flush=True)
    print("610 分维(语义):", res610["by_dim_semantic"], flush=True)
    print("500 分维(语义):", res500["by_dim_semantic"], flush=True)
    out = pathlib.Path(a.json) if a.json else REPO / ".cache" / f"sem_{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
