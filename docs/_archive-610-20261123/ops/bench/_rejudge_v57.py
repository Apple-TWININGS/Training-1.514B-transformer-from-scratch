# -*- coding: utf-8 -*-
"""离线重判：拿现有答卷 jsonl 用 v5.7 判据重算（不重跑模型）。

用法（021）：
    python ops/bench/_rejudge_v57.py --sheets /root/autodl-tmp/eval/v83_610_*.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.bench_judge import judge_item as judge_v56  # noqa: E402
from research.bench_judge_v57 import judge as judge_v57  # noqa: E402

BENCH = {
    "v3": ROOT / "docs/bench/bench300-v3.json",
    "tool": pathlib.Path("/root/autodl-tmp/bench/tool_125.json"),
    "supp": pathlib.Path("/root/autodl-tmp/bench/supp_200.json"),
    "trick": pathlib.Path("/root/autodl-tmp/bench/trick_20.json"),
}


def key(s: str) -> str:
    return re.sub(r"\s+", "", str(s or ""))


def load_items() -> dict[str, dict]:
    idx = {}
    for name, p in BENCH.items():
        if not p.exists():
            continue
        for it in json.loads(p.read_text(encoding="utf-8")):
            idx[key(it.get("q") or it.get("prompt"))] = it
    return idx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", nargs="+", required=True)
    ap.add_argument("--show", type=int, default=0, help="打印前 N 条改判明细")
    a = ap.parse_args()
    items = load_items()
    print(f"题库 {len(items)} 条")

    for spec in a.sheets:
        for p in sorted(pathlib.Path(spec).parent.glob(pathlib.Path(spec).name)):
            rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
            old = new = 0
            diff = []
            for r in rows:
                it = items.get(key(r.get("q")))
                if it is None:
                    continue
                ck = it.get("check") or {}
                v56 = judge_v56(it, r.get("text") or "")
                v57 = judge_v56(it, r.get("text") or "") if ("json" in ck or "json_seq" in ck) \
                    else judge_v57(it, r.get("text") or "")
                old += 1 if v56.get("ok") else 0
                new += 1 if v57.get("ok") else 0
                if bool(v56.get("ok")) != bool(v57.get("ok")):
                    diff.append((r.get("qid"), bool(v56.get("ok")), bool(v57.get("ok")),
                                 v57.get("why"), str(r.get("text"))[:90].replace("\n", " ")))
            print(f"\n{p.name}: {len(rows)} 条 · v5.6 {old} → v5.7 {new}（{new-old:+d}）· 改判 {len(diff)}")
            for d in diff[: a.show]:
                print(f"   [{d[0]}] {d[1]}→{d[2]} {d[3]} | {d[4]}")


if __name__ == "__main__":
    main()
