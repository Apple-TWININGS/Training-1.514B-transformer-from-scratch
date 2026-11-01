# -*- coding: utf-8 -*-
"""把 `docs/bench/answers.json` 里的 `ok` 用**当前判据**重算一遍。

为什么需要：`answers.json` 是逐题复现台（`/bench`）里存档的答案 + 当时的判定；
判据后来收紧过（否定式、字数、原地复读…），存档的 `ok` 就会和现在跑出来的不一致 ——
`tests/test_bench_judge.py::test_saved_answers_match_the_judge` 抓的就是这件事。
榜单（`排行榜.json`）走的是 `_bench_*.jsonl`，**不受这个脚本影响**。

用法：python ops/_resync_answers_ok.py [--write]
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

R = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))

from research.bench_judge import judge_item  # noqa: E402


def main() -> int:
    write = "--write" in sys.argv
    bench = {it["id"]: it for it in json.loads(
        (R / "docs/bench/bench200.json").read_text(encoding="utf-8"))}
    path = R / "docs/bench/answers.json"
    saved = json.loads(path.read_text(encoding="utf-8"))

    diff = collections.Counter()
    examples: list[tuple] = []
    for qid, per in saved.items():
        it = bench[int(qid)]
        for model, rec in per.items():
            if rec.get("trunc"):
                continue                      # 截断存档不参与判定（判的是全文）
            v = judge_item(it, rec.get("a") or "")
            if bool(v["ok"]) != bool(rec.get("ok")):
                diff[f"{rec.get('ok')}->{v['ok']}"] += 1
                if len(examples) < 8:
                    examples.append((qid, model, rec.get("ok"), v["ok"], v.get("why", "")))
                rec["ok"] = bool(v["ok"])
                rec["why"] = v.get("why", "") if not v["ok"] else ""

    total = sum(len(v) for v in saved.values())
    print(f"{total} 条存档 · 改动 {sum(diff.values())} 条 {dict(diff)}")
    for e in examples:
        print("  ", e)
    if write and sum(diff.values()):
        path.write_text(json.dumps(saved, ensure_ascii=False, indent=0), encoding="utf-8")
        print(f"→ 已写回 {path}")
    elif not sum(diff.values()):
        print("  已经一致，不用写")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
