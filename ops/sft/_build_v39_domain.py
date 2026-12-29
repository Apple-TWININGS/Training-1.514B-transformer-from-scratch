#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build combined domain JSONLs for the V39 full-parameter experts.

V39 uses three domain-focused full-parameter SFT experts.  This script only
combines/selects domain rows to target token shares; the final 72:28
domain:SFT-10.2 replay mix is then built by ``_build_v33_mix.py`` (which also
runs the project's evaluation-prompt screening).

Presets
-------
mt_en     translation zh<->en (V33 TowerBlocks-MT + WMT 7:3) + English patch
          (V34 English/explain/back-translation) -> translation+English expert
math      UltraData-SFT-2605 Math think (short CoT) + GSM8K + arithmetic +
          math_extra -> math+reasoning expert
tool_code V32 agent/tool data + UltraData-SFT-2605 Code think + code execution
          -> tool/code expert

Usage (on 002):
  python ops/sft/_build_v39_domain.py --preset mt_en
  python ops/sft/_build_v39_domain.py --preset math
  python ops/sft/_build_v39_domain.py --preset tool_code
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _build_expert_mix_v23 import _tlen, norm_prompt  # noqa: E402

G = pathlib.Path("/root/autodl-tmp/quality_new_experts")
U = pathlib.Path("/root/autodl-tmp/ultradata_sft2605")


def _clean_text(s: str) -> str:
    """Normalize Unicode line separators that break str.splitlines() JSONL readers."""
    return (s.replace("\u0085", "\n").replace("\u2028", "\n").replace("\u2029", "\n")
            .replace("\x0b", "\n").replace("\x0c", "\n")
            .replace("\x1c", "\n").replace("\x1d", "\n").replace("\x1e", "\n"))


PRESETS = {
    "mt_en": {
        "target_tokens": 1_500_000,
        "sources": [
            {"name": "translation_v33", "paths": [G / "mt_v33/translation_v33.gated.jsonl"],
             "share": 0.70, "tag": "translation_v33"},
            {"name": "english_v34", "paths": [G / "mt_v34/english_patch_v34.gated.jsonl"],
             "share": 0.30, "tag": "english_v34"},
        ],
    },
    "math": {
        "target_tokens": 4_500_000,
        "sources": [
            {"name": "ultradata_math_think", "paths": [U / "ultradata_math_think_clean.jsonl"],
             "share": 0.45, "tag": "ultradata_math_think"},
            {"name": "gsm8k", "paths": [G / "reasoning/gsm8k_cn_train.gated.jsonl",
                                        G / "reasoning/gsm8k_en_train.gated.jsonl"],
             "share": 0.15, "tag": "gsm8k"},
            {"name": "arith", "paths": [G / "reasoning/sft_arith_25k.gated.jsonl",
                                        G / "reasoning/strict_numeric.gated.jsonl",
                                        G / "reasoning/scratch_vertical_v2.gated.jsonl",
                                        G / "reasoning/scratch_vertical_v3.gated.jsonl"],
             "share": 0.25, "tag": "arith"},
            {"name": "math_extra", "paths": [G / "reasoning/math_extra_v31.gated.jsonl"],
             "share": 0.15, "tag": "math_extra_v31"},
        ],
    },
    "tool_code": {
        "target_tokens": 5_000_000,
        "sources": [
            {"name": "codetool_v1", "paths": [G / "agent/codetool_v1_noreplay.gated.jsonl"],
             "share": 0.35, "tag": "codetool_v1"},
            {"name": "dsh_agent", "paths": [G / "agent/dsh_agent.gated.jsonl"],
             "share": 0.12, "tag": "dsh_agent"},
            {"name": "code_exec", "paths": [G / "agent/code_exec_v11.gated.jsonl"],
             "share": 0.18, "tag": "code_exec_v11"},
            {"name": "codetool_v2_strict", "paths": [G / "agent/codetool_v2_strict.gated.jsonl"],
             "share": 0.05, "tag": "codetool_v2_strict"},
            {"name": "ultradata_code_think", "paths": [U / "ultradata_code_think_clean.jsonl"],
             "share": 0.25, "tag": "ultradata_code_think"},
            {"name": "other_agent", "paths": [G / "agent/code_mix_code.gated.jsonl",
                                              G / "agent/tool_mix_tool.gated.jsonl"],
             "share": 0.05, "tag": "agent_other"},
        ],
    },
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=sorted(PRESETS), required=True)
    ap.add_argument("--out-dir", default="/root/autodl-tmp/quality_new_experts/v39")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--target-tokens", type=int, default=0, help="override preset target")
    a = ap.parse_args()

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(a.tok)
    preset = PRESETS[a.preset]
    target = a.target_tokens or int(preset["target_tokens"])
    out_dir = pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"v39_{a.preset}_domain.jsonl"
    stats_p = out_dir / f"v39_{a.preset}_domain_summary.json"

    rng = random.Random(a.seed)
    seen: set[str] = set()
    chosen: list[dict] = []
    src_stats = {}
    for si, src in enumerate(preset["sources"]):
        budget = int(round(target * float(src["share"])))
        rows = []
        seen_local: set[str] = set()
        for p in src["paths"]:
            if not p.is_file():
                raise SystemExit(f"missing source: {p}")
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    prompt = _clean_text(str(r.get("prompt", "")))
                    ans = _clean_text(str(r.get("answer", "")))
                    if not prompt.strip() or not ans.strip():
                        continue
                    k = norm_prompt(prompt)
                    if not k or k in seen_local:
                        continue
                    seen_local.add(k)
                    rows.append({
                        "prompt": prompt, "answer": ans,
                        "tag": src["tag"],
                        "orig_tag": r.get("tag", ""),
                        "src": r.get("src", src["name"]),
                        "direction": r.get("direction", ""),
                        "group": r.get("group", "domain:v39_" + a.preset),
                        "skill": r.get("skill", ""),
                        "uid": r.get("uid", ""),
                        "tokens": _tlen(tok, prompt, ans, a.seq),
                    })
        rng.shuffle(rows)
        picked: list[dict] = []
        used = 0
        skipped_cross_dup = 0
        for r in rows:
            if used >= budget:
                break
            k = norm_prompt(r["prompt"])
            if k in seen:
                skipped_cross_dup += 1
                continue
            seen.add(k)
            picked.append(r)
            used += r["tokens"]
        chosen.extend(picked)
        src_stats[src["name"]] = {
            "paths": [str(p) for p in src["paths"]],
            "target_share": src["share"],
            "budget_tokens": budget,
            "available_unique_rows": len(rows),
            "picked_rows": len(picked),
            "picked_tokens": used,
            "actual_share": 0.0,
            "cross_source_dups_skipped": skipped_cross_dup,
        }
        print(f"[{src['name']}] avail_rows={len(rows)} picked={len(picked)} "
              f"tokens={used/1e6:.2f}M target={budget/1e6:.2f}M", flush=True)

    rng.shuffle(chosen)
    with out_p.open("w", encoding="utf-8") as f:
        for r in chosen:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    total = sum(r["tokens"] for r in chosen)
    for k, v in src_stats.items():
        v["actual_share"] = round(v["picked_tokens"] / max(1, total), 4)
    stats = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "preset": a.preset, "seed": a.seed,
        "target_tokens": target, "domain_rows": len(chosen), "domain_tokens": total,
        "out": str(out_p),
        "sources": src_stats,
    }
    stats_p.write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"preset": a.preset, "rows": len(chosen), "tokens": total,
                      "shares": {k: v["actual_share"] for k, v in src_stats.items()}},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
