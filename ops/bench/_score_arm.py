# -*- coding: utf-8 -*-
"""给一个 610 原始 jsonl 打分（规则 + DeepSeek 语义复判），输出总分与分维。

用法：python ops/bench/_score_arm.py .cache/balanced_v1_610.jsonl balanced-v1
"""
from __future__ import annotations

import collections
import concurrent.futures as cf
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dist/judge_v5"))
sys.path.insert(0, str(ROOT / "ops/bench"))
from judge import judge_item  # noqa: E402
from _rejudge_deepseek import call_ds, load_bench, spec_text  # noqa: E402


def main() -> int:
    path, name = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "arm")
    bench = load_bench()
    rows = [json.loads(l) for l in pathlib.Path(path).open(encoding="utf-8")]
    ok = 0
    dims = collections.Counter()
    nd = collections.Counter()
    fails = []
    for r in rows:
        it = bench.get((r["suite"], int(r["qid"]))) or bench.get((r["suite"], r["qid"]))
        if it is None:
            continue
        nd[it["dim"]] += 1
        v = judge_item(it, r["text"] or "")
        if v.get("ok"):
            ok += 1
            dims[it["dim"]] += 1
        else:
            fails.append((r, it))
    todo = [{"q": it.get("q"), "check": spec_text(it), "text": r["text"] or ""} for r, it in fails]
    batches = [todo[i:i + 8] for i in range(0, len(todo), 8)]
    extra = 0

    def work(b):
        items = [{"id": i + 1, "q": (r["q"] or "")[:300], "req": r["check"], "a": (r["text"] or "")[:900]}
                 for i, r in enumerate(b)]
        return b, call_ds(items)

    with cf.ThreadPoolExecutor(max_workers=5) as ex:
        for b, rs in ex.map(work, batches):
            for i in range(len(b)):
                got = rs.get(i + 1)
                if got and got[0] == 1:
                    extra += 1
    print(f"{name}: 规则 {ok}/610 | 语义 {ok + extra}/610")
    print("分维(规则):", {k: dims[k] for k in nd})
    print("满分:", {k: nd[k] for k in nd})


if __name__ == "__main__":
    raise SystemExit(main())
