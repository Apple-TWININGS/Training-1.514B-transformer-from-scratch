# -*- coding: utf-8 -*-
"""构建 GRPO/RL 候选池（P1 准备，2026-12-15）

来源：
  · 610 v3 可验证题：knowledge 87 + reasoning 47 + code 25（带 check，规则判分）
  · arith_drill.jsonl（数值）、buckets_final6/sft_arith_vert.jsonl（数值）
  · `_gen_reasoning_v5.py` 生成的 math_chain / logic_*（本地模板，无需 GPU）
  · code_bank300 缺单测，默认不加（见 --include-code-bank）

输出 JSONL：`{src, tag, q, a, check?, want?, dim?, suite?, qid?, kind}`，供
`ops/eval/_pass_rate.py --pool` 与 `ops/train/_grpo.py --pool` 使用。
用量：
  python ops/sft/_build_rl_pool.py --out .cache/rl_pool_v0.jsonl \
      --gen .cache/rl_gen_reasoning.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
BENCH_DIMS = ("knowledge", "reasoning", "code")


def clean_q(p: str) -> str:
    t = str(p or "").strip()
    if t.startswith("问："):
        t = t[len("问："):]
    if "\n答：" in t:
        t = t.split("\n答：", 1)[0]
    return t.strip()


def add(rows: list, seen: set, rec: dict, stat: collections.Counter) -> None:
    q = clean_q(rec.get("q") or "")
    if not q or q in seen:
        return
    seen.add(q)
    rec["q"] = q
    rows.append(rec)
    stat[rec.get("tag", "?")] += 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bench", default=str(REPO / "docs/bench/bench300-v3-1123.json"))
    ap.add_argument("--arith", default=str(REPO / "docs/sft/arith_drill.jsonl"))
    ap.add_argument("--vert", default=str(REPO / "docs/sft/buckets_final6/sft_arith_vert.jsonl"))
    ap.add_argument("--gen", default=".cache/rl_gen_reasoning.jsonl")
    ap.add_argument("--include-code-bank", action="store_true")
    ap.add_argument("--code-bank", default=str(REPO / "docs/_archive-610-20261123/docs/bench/20261114/code_bank300.jsonl"))
    a = ap.parse_args()

    rows, seen = [], set()
    stat = collections.Counter()

    bench = json.loads(pathlib.Path(a.bench).read_text(encoding="utf-8"))
    for it in bench:
        if it.get("dim") not in BENCH_DIMS:
            continue
        add(rows, seen, {"src": "bench", "suite": "v3", "qid": int(it["id"]),
                         "dim": it.get("dim"), "tag": "v3_" + str(it.get("dim")),
                         "q": it.get("q"), "a": it.get("want") or "",
                         "want": it.get("want"), "check": it.get("check"),
                         "kind": "check"}, stat)

    for path, tag_override in ((a.arith, None), (a.vert, None)):
        p = pathlib.Path(path)
        if not p.is_file():
            print("skip missing", p)
            continue
        for line in p.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            tag = tag_override or str(r.get("tag") or "arith_drill")
            add(rows, seen, {"src": "sft", "tag": tag, "q": r.get("prompt"),
                             "a": r.get("answer") or "", "kind": "numeric"}, stat)

    gen = pathlib.Path(a.gen)
    if gen.is_file():
        for line in gen.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            add(rows, seen, {"src": "gen", "tag": r.get("tag"), "q": r.get("prompt"),
                             "a": r.get("answer") or "",
                             "kind": "numeric" if r.get("tag") in ("math_chain", "logic_word") else "exact"},
                stat)
    else:
        print("skip missing gen", gen)

    if a.include_code_bank and pathlib.Path(a.code_bank).is_file():
        for line in pathlib.Path(a.code_bank).open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            add(rows, seen, {"src": "sft", "tag": "code_bank300", "q": r.get("prompt"),
                             "a": r.get("answer") or "", "kind": "code"}, stat)

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"RL pool {len(rows)} 题 → {out}")
    for k, v in stat.most_common():
        print(f"  {k:<16} {v:>6}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
