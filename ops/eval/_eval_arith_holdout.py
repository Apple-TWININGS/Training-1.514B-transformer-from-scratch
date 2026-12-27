#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Arithmetic holdout evaluation (E-drive sft_arith_25k holdout, 198 items).

The holdout rows are ``{q, want, kind}`` where ``q`` is a ready-made prompt
ending with ``答：`` and ``want`` is the expected numeric answer. We generate
greedily and extract the final number (preferring the text after the last
``答案``), then compare numeric values (so "940" and "940.0" match).

Usage:
    python ops/eval/_eval_arith_holdout.py \
        --ckpt <CKPT_DIR>/experts_v23/reasoning_mlp.pt \
        --tok <CKPT_DIR>/tokenizer65k/tokenizer.json \
        --data <CKPT_DIR>/eval/arith_holdout_200.jsonl \
        --out <CKPT_DIR>/eval/v23_reasoning_arith_holdout.json \
        --name v23_reasoning
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import re
import sys

import torch

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "ops/eval"))

from tokenizers import Tokenizer  # noqa: E402

spec = importlib.util.spec_from_file_location("ev610", REPO / "ops/eval/_eval610.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def norm_num(s: str) -> str:
    s = s.strip().replace(",", "").replace("，", "")
    if "答案" in s:
        s = s.split("答案")[-1]
    m = re.search(r"-?\d+(?:\.\d+)?(?:/\d+)?", s)
    return m.group(0) if m else ""


def same_number(got: str, gold: str) -> bool:
    if got == gold:
        return True
    try:
        return abs(float(got) - float(gold)) < 1e-9
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="model")
    ap.add_argument("--max-new", type=int, default=256)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()]
    tok = Tokenizer.from_file(a.tok)
    model = ev.build(a.ckpt)
    ok = 0
    by_kind: dict[str, list[int]] = {}
    recs = []
    for i, r in enumerate(rows, 1):
        prompt = str(r["q"])
        ans = ev.gen(model, tok, prompt, max_new=a.max_new)
        got = norm_num(ans)
        gold = norm_num(str(r["want"]))
        good = bool(got) and same_number(got, gold)
        ok += int(good)
        kind = str(r.get("kind", "?"))
        by_kind.setdefault(kind, [0, 0])
        by_kind[kind][0] += int(good)
        by_kind[kind][1] += 1
        recs.append({"i": i, "kind": kind, "q": prompt, "gold": gold, "got": got,
                     "ok": good, "raw": ans[:500]})
        if i % 20 == 0:
            print(f"[{i}/{len(rows)}] ok={ok}", flush=True)
    out = {"name": a.name, "n": len(rows), "ok": ok, "rate": ok / max(1, len(rows)),
           "by_kind": {k: {"ok": v[0], "n": v[1], "rate": v[0] / max(1, v[1])}
                       for k, v in sorted(by_kind.items())},
           "records": recs}
    op = pathlib.Path(a.out)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"{a.name}: arith-holdout {ok}/{len(rows)} = {ok / max(1, len(rows)) * 100:.1f}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
