# -*- coding: utf-8 -*-
"""把某模型的失败卷子按批打印，供人工重判（2026-11-26）。

用法：
  python ops/bench/_show_fail_batch.py kimi-k3 0 18
"""
from __future__ import annotations

import json
import pathlib
import sys

SHEETS = pathlib.Path("docs/bench/_api_fail_sheets")


def main() -> int:
    model = sys.argv[1]
    lo = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    hi = int(sys.argv[3]) if len(sys.argv) > 3 else lo + 15
    rows = [json.loads(l) for l in (SHEETS / f"{model}_fails.jsonl").open(encoding="utf-8")]
    for i, r in enumerate(rows[lo:hi], lo):
        print(f"### [{i}] {r['model']} {r['suite']}/{r['qid']} dim={r['dim']} cat={r['category']}")
        print("Q:", (r["q"] or "").replace("\n", " ")[:140])
        print("CHECK:", json.dumps(r["check"], ensure_ascii=False)[:230])
        print("JUDGE_WHY:", r["why"][:120])
        print("A:", (r["answer"] or "").replace("\n", " ")[:520])
        print()
    print(f"该模型共 {len(rows)} 条失败")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
