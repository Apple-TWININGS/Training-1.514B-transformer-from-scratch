#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build V41 V27-2x-scale mixes for raw-base full-parameter experts.

The user's criterion: a ~15M-token, ~1-epoch, several-thousand-step raw-base
run is needed to produce a strong expert; the earlier 6-7M/1,500-1,700-step
raw-base arms were only useful as init controls.

Presets
-------
math   : V27-2x proven arithmetic+logic mix (15.27M) + UltraData Math think
         (2.77M) -> ~18.0M, 4500 steps (~1.02 epoch)
tool   : full V32 agent/code mix (20.40M) + UltraData Code think (6.28M)
         -> ~26.7M, 6500 steps (~1.00 epoch)
mt_en  : V33 real zh<->en translation mix (1.86M) + V31 English/translation
         mix (12.97M) -> ~14.8M after exact-prompt dedup, 3600 steps
         (~0.99 epoch). V33 real translation is loaded first so cross-source
         duplicates keep the real pair; V33 is not repeated.

All prompts/answers are normalized for Unicode line separators before writing.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import re
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
G = pathlib.Path("/root/autodl-tmp/quality_new_experts")
U = pathlib.Path("/root/autodl-tmp/ultradata_sft2605")

TESTS = {
    "math": {
        "sources": [(G / "reasoning_v27_arith_logic_2x_mix.jsonl", 1),
                    (U / "ultradata_math_think_clean.jsonl", 1)],
        "steps": 4500,
        "expected_tokens": 15270893 + 2769204,
    },
    "tool_code": {
        "sources": [(G / "reasoning_v32_agent_code_mix.jsonl", 1),
                    (U / "ultradata_code_think_clean.jsonl", 1)],
        "steps": 6500,
        "expected_tokens": 20401199 + 6278411,
    },
    "mt_en": {
        "sources": [(G / "reasoning_v33_mt_mix.jsonl", 1),
                    (G / "reasoning_v31_english_mix.jsonl", 1)],
        "steps": 3600,
        "expected_tokens": 12974593 + 1862951,
    },
}


def clean(s: str) -> str:
    return (s.replace("\u0085", "\n").replace("\u2028", "\n").replace("\u2029", "\n")
            .replace("\x0b", "\n").replace("\x0c", "\n")
            .replace("\x1c", "\n").replace("\x1d", "\n").replace("\x1e", "\n"))


def norm_prompt(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=sorted(TESTS), required=True)
    ap.add_argument("--out-dir", default=str(G / "v41"))
    ap.add_argument("--seed", type=int, default=20261230)
    a = ap.parse_args()
    cfg = TESTS[a.preset]
    out_dir = pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    src_rows = {}
    for path, repeat in cfg["sources"]:
        if not path.is_file():
            raise SystemExit(f"missing source: {path}")
        n0 = len(rows)
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if not str(r.get("prompt", "")).strip() or not str(r.get("answer", "")).strip():
                    continue
                rows.append(r)
        one = len(rows) - n0
        for _ in range(repeat - 1):
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if not str(r.get("prompt", "")).strip() or not str(r.get("answer", "")).strip():
                        continue
                    rows.append(r)
        src_rows[path.name] = one * repeat
    # sanitize, then exact-prompt deduplicate (keep first occurrence, source order)
    for r in rows:
        r["prompt"] = clean(str(r.get("prompt", "")))
        r["answer"] = clean(str(r.get("answer", "")))
    seen = set()
    dedup = []
    first_ans = {}
    dropped = 0
    conflicts = 0
    for r in rows:
        k = norm_prompt(r["prompt"])
        if k in seen:
            dropped += 1
            if norm_prompt(r.get("answer", "")) != first_ans.get(k):
                conflicts += 1
            continue
        seen.add(k)
        first_ans[k] = norm_prompt(r.get("answer", ""))
        dedup.append(r)
    rows = dedup
    random.Random(a.seed).shuffle(rows)
    out = out_dir / f"v41_{a.preset}_mix.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "preset": a.preset, "rows": len(rows), "steps": cfg["steps"],
        "dedup_dropped": dropped, "dedup_conflicting_answers": conflicts,
        "expected_tokens": cfg["expected_tokens"],
        "estimated_epochs": round(cfg["steps"] * 4096 / max(1, cfg["expected_tokens"]), 3),
        "source_rows": src_rows,
        "out": str(out), "seed": a.seed,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / f"v41_{a.preset}_mix.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
