#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Audit V41 mixes: quality, exact dedup, and exact/near eval contamination.

Runs on 002.  Uses the project's existing char-8-gram screening helpers; adds
the 610-v3en prompts (including the 6 English replacements) and BFCL questions
to the eval pool.  WMT23 is not included here (its data is parquet and the V33
translation source was already screened against it when built).
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import pathlib
import re
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ops/sft"))
from _build_ultradata_if_subset import build_eval_index, eval_hit, load_eval_prompts, norm  # noqa: E402


def load_bench():
    spec = importlib.util.spec_from_file_location("bs", ROOT / "ops/eval/_board610_score.py")
    bs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bs)
    return bs.load_bench(ROOT, "v3en")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mixes", nargs="+", default=[
        "/root/autodl-tmp/quality_new_experts/v41/v41_math_mix.jsonl",
        "/root/autodl-tmp/quality_new_experts/v41/v41_tool_code_mix.jsonl",
    ])
    ap.add_argument("--out", default="/root/_dl/v41_data_audit.json")
    a = ap.parse_args()
    ev = load_eval_prompts(ROOT)
    for key, it in load_bench().items():
        q = it.get("q")
        if q:
            ev.append(("610v3en", str(q)))
    bf = pathlib.Path("/root/autodl-tmp/external_mbpp_bfcl/data/BFCL_v3_simple.json")
    if bf.is_file():
        for line in bf.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("question"):
                    ev.append(("bfcl", str(r["question"])))
    exact, inv = build_eval_index(ev)
    print("eval prompts", len(ev), flush=True)
    report = {}
    for mp in a.mixes:
        p = pathlib.Path(mp)
        rows = []
        bad_json = empty = nel = 0
        for line in p.open(encoding="utf-8"):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                bad_json += 1
                continue
            rows.append(r)
            if not str(r.get("prompt", "")).strip() or not str(r.get("answer", "")).strip():
                empty += 1
            if "\u0085" in str(r.get("prompt", "")) + str(r.get("answer", "")):
                nel += 1
        pc = collections.Counter(norm(r.get("prompt", "")) for r in rows)
        dup = sum(c - 1 for c in pc.values() if c > 1)
        ans_len = [len(str(r.get("answer", ""))) for r in rows]
        hits = []
        for i, r in enumerate(rows):
            q = str(r.get("prompt", ""))
            h = eval_hit(q, exact, inv, ev, threshold=0.90)
            if h:
                hits.append({"i": i, "kind": h[0], "hit": h[1], "prompt": q[:160]})
                if len(hits) >= 30:
                    break
        rep = {
            "path": str(p), "bytes": p.stat().st_size, "rows": len(rows),
            "bad_json": bad_json, "empty": empty, "nel": nel,
            "unique_prompts": len(pc), "exact_duplicate_rows": dup,
            "answer_chars_mean": round(statistics.mean(ans_len), 1) if ans_len else None,
            "answer_chars_median": statistics.median(ans_len) if ans_len else None,
            "answer_chars_max": max(ans_len) if ans_len else None,
            "eval_hits": len(hits), "eval_hit_examples": hits,
            "top_tags": collections.Counter(str(r.get("tag", "")) for r in rows).most_common(8),
        }
        report[p.name] = rep
        print(json.dumps(rep, ensure_ascii=False)[:1400], flush=True)
    pathlib.Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
