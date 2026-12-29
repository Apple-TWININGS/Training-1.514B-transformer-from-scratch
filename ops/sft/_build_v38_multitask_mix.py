#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the V38 multi-expert SFT data mix for the next iteration arm.

Union of the current expert-domain rows (knowledge, format, Agent+Code,
translation, English, math/logic), sampled with a fixed seed, plus 28% SFT-10.2
replay.  Intended as a single full-parameter SFT arm on top of SFT-10.2;
it is a data-level analogue of the V37 weight soup and targets the balanced
610-v3/general140_v25 weaknesses.  It does not use 610-v3/v25 eval prompts.

Run on 002:
  python ops/sft/_build_v38_multitask_mix.py --out /root/autodl-tmp/quality_new_experts/v38_multitask_mix.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random

ROOT = pathlib.Path("/root/autodl-tmp/quality_new_experts")
REPLAY = pathlib.Path("/root/autodl-tmp/sft_v20/sft10_2_full_mix_plus_fmt_halluc.jsonl")

SOURCES = [
    ("knowledge", ROOT / "reasoning_v31_knowledge_mix.jsonl", 4000),
    ("fmt", ROOT / "reasoning_v31_fmt_mix.jsonl", 4000),
    ("agent_code", ROOT / "reasoning_v32_agent_code_mix.jsonl", 4000),
    ("translation", ROOT / "reasoning_v33_mt_mix.jsonl", 4000),
    ("english_v34", ROOT / "reasoning_v34_english_patch_mix.jsonl", 2000),
    ("english_v28", ROOT / "reasoning_v28_english_mix.jsonl", 2000),
    ("math_logic", ROOT / "reasoning_v31_logic_math_mix.jsonl", 2000),
]


def reservoir(path: pathlib.Path, k: int, keep_domain: bool, rng: random.Random):
    """Reservoir-sample k rows whose group starts with 'domain:'."""
    res: list[dict] = []
    n = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if keep_domain and not str(r.get("group") or "").startswith("domain:"):
            continue
        p, a = r.get("prompt") or "", r.get("answer") or ""
        if not p.strip() or not a.strip():
            continue
        n += 1
        if len(res) < k:
            res.append(r)
        else:
            j = rng.randrange(n)
            if j < k:
                res[j] = r
    return res, n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--replay", type=int, default=8000)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = []
    counts = {}
    for name, path, k in SOURCES:
        rows, n = reservoir(path, k, True, rng)
        counts[name] = (len(rows), n)
        for r in rows:
            out.append({"prompt": r["prompt"], "answer": r["answer"],
                        "tag": r.get("tag") or name, "group": r.get("group") or name,
                        "source_v38": name})
    replay, n = reservoir(REPLAY, a.replay, False, rng)
    counts["replay"] = (len(replay), n)
    for r in replay:
        out.append({"prompt": r["prompt"], "answer": r["answer"],
                    "tag": r.get("tag") or "replay", "group": r.get("group") or "replay",
                    "source_v38": "replay"})
    rng.shuffle(out)
    p = pathlib.Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("[v38_mix] wrote", len(out), "->", p)
    print("[v38_mix] counts", counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
