#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the approved UltraData-SFT-2605 IF think and Chinese-general no_think mixes.

Runs on the training host (002).  Replicates the existing IF-arm replay protocol
(``ops/sft/_build_ultradata_if_mix.py``) exactly:

  * replay = SFT-10.2 full mix (307,680 rows)
  * sample   = random.Random(20261229).sample(replay, 30000)   (same 30k list)
  * control  = sample
  * arm      = sample[:30000 - len(clean)] + all clean rows,
               then random.Random(20261230).shuffle(arm)

The only difference for each arm is the domain block:
  * if_think     : ultradata_if_think_clean.jsonl      (tag ultradata_if_think)
  * cg_no_think  : ultradata_cg_no_think_clean.jsonl   (tag ultradata_cg_no_think)

The replay prefix is a prefix of the very same 30k sample used by the old
``ultradata_if_arm_mix.jsonl``; this script also rebuilds the control in memory
and compares its sha256 / stats with the old ``ultradata_if_mix_stats.json`` so
the 1:1 property is auditable.

Outputs (default /root/autodl-tmp/quality_new_experts/<dir>/):
  <mix>.jsonl, <mix_stats>.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import random
import re
import time

from tokenizers import Tokenizer

PRESETS = {
    "if_think": {
        "dir": "ultradata_if_think",
        "clean": "ultradata_if_think_clean.jsonl",
        "mix": "ultradata_if_think_mix.jsonl",
        "stats": "ultradata_if_think_mix_stats.json",
        "tag": "ultradata_if_think",
    },
    "cg_no_think": {
        "dir": "ultradata_cg_no_think",
        "clean": "ultradata_cg_no_think_clean.jsonl",
        "mix": "ultradata_cg_no_think_mix.jsonl",
        "stats": "ultradata_cg_no_think_mix_stats.json",
        "tag": "ultradata_cg_no_think",
    },
}


def load_jsonl(p: pathlib.Path) -> list[dict]:
    out = []
    with p.open("rb") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line.decode("utf-8")))
    return out


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def stats(rows: list[dict], tok: Tokenizer) -> dict:
    tags = collections.Counter(str(r.get("tag")) for r in rows)
    ans = collections.Counter()
    ans_no_eos = collections.Counter()
    total = 0
    for r in rows:
        p_ids = tok.encode(str(r["prompt"])).ids
        a_ids = tok.encode(str(r["answer"])).ids
        total += len(p_ids) + len(a_ids) + 1
        ans[str(r.get("tag"))] += len(a_ids) + 1
        ans_no_eos[str(r.get("tag"))] += len(a_ids)
    at = sum(ans.values())
    ant = sum(ans_no_eos.values())
    return {
        "rows": len(rows),
        "total_positions": total,
        "answer_tokens": at,
        "answer_tokens_no_eos": ant,
        "tag_rows": dict(tags),
        "tag_answer_share": {k: round(v / max(1, at), 4) for k, v in ans.items()},
        "tag_answer_share_no_eos": {k: round(v / max(1, ant), 4) for k, v in ans_no_eos.items()},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", default="/root/autodl-tmp/sft_v20/sft10_2_full_mix_v1.jsonl")
    ap.add_argument("--out-root", default="/root/autodl-tmp/quality_new_experts")
    ap.add_argument("--rows", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--only", default="", help="comma-separated presets: if_think,cg_no_think")
    ap.add_argument("--reference-stats",
                    default="/root/autodl-tmp/quality_new_experts/ultradata_if_mix_stats.json")
    a = ap.parse_args()

    replay = load_jsonl(pathlib.Path(a.replay))
    rng = random.Random(a.seed)
    sampled = rng.sample(replay, a.rows)
    control = sampled  # same 30k list as the old control/arm builder
    tok = Tokenizer.from_file(a.tok)

    # --- verify replay protocol against the existing IF arm control ----------
    ctrl_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in control) + "\n"
    ctrl_sha = hashlib.sha256(ctrl_text.encode("utf-8")).hexdigest()
    ctrl_stats = stats(control, tok)
    ref = None
    refp = pathlib.Path(a.reference_stats)
    if refp.exists():
        ref = json.loads(refp.read_text(encoding="utf-8"))
    control_check = None
    if ref is not None:
        oc = ref.get("control", {})
        control_check = {
            "rows": ctrl_stats["rows"] == oc.get("rows"),
            "total_positions": ctrl_stats["total_positions"] == oc.get("total_positions"),
            "answer_tokens": ctrl_stats["answer_tokens"] == oc.get("answer_tokens"),
            "tag_rows": ctrl_stats["tag_rows"] == oc.get("tag_rows"),
            "control_sha256": ctrl_sha == ref.get("control_sha256"),
            "expected_control_sha256": ref.get("control_sha256"),
            "computed_control_sha256": ctrl_sha,
        }

    only = {x.strip() for x in a.only.split(",") if x.strip()}
    out_root = pathlib.Path(a.out_root)
    for key, p in PRESETS.items():
        if only and key not in only:
            continue
        d = out_root / p["dir"]
        clean_p = d / p["clean"]
        mix_p = d / p["mix"]
        stats_p = d / p["stats"]
        clean = load_jsonl(clean_p)
        if not clean:
            raise SystemExit(f"empty clean: {clean_p}")
        n = len(clean)
        if n >= a.rows:
            raise SystemExit(f"{key}: clean rows {n} >= rows {a.rows}")
        replay_n = a.rows - n
        replay_rows = sampled[:replay_n]
        arm = [dict(r) for r in replay_rows]
        for r in clean:
            arm.append({"prompt": r["prompt"], "answer": r["answer"],
                        "tag": p["tag"], "uid": r.get("uid")})
        random.Random(a.seed + 1).shuffle(arm)
        if len(arm) != a.rows:
            raise SystemExit(f"{key}: arm rows {len(arm)} != {a.rows}")

        mix_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in arm) + "\n"
        mix_p.write_text(mix_text, encoding="utf-8")
        mix_sha = hashlib.sha256(mix_p.read_bytes()).hexdigest()

        arm_stats = stats(arm, tok)
        replay_stats = stats(replay_rows, tok)
        clean_stats = stats(clean, tok)
        # The replay block is sampled[:replay_n], so it is a prefix of the same
        # 30k control sample used by the old IF arm/control (seed 20261229).
        overlap = len({norm(r["prompt"]) for r in clean} & {norm(r["prompt"]) for r in replay_rows})
        e_rows = replay_stats["tag_rows"].get("e_creative", 0)
        e_rows_b = replay_stats["tag_rows"].get("e_creative_boost", 0)
        e_share = replay_stats["tag_answer_share"].get("e_creative", 0.0)
        e_share_b = replay_stats["tag_answer_share"].get("e_creative_boost", 0.0)

        st = {
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "preset": key,
            "protocol": "same 30k seeded replay sample as ultradata_if_arm_mix.jsonl; "
                        "arm=sampled[:rows-clean_rows]+clean; shuffle seed+1",
            "seed": a.seed,
            "shuffle_seed": a.seed + 1,
            "target_rows": a.rows,
            "clean_rows": n,
            "target_replay_rows": replay_n,
            "replay_rows": len(replay),
            "if_replay_prompt_overlap": overlap,
            "clean_sha256": hashlib.sha256(clean_p.read_bytes()).hexdigest(),
            "mix_sha256": mix_sha,
            "domain_tag": p["tag"],
            "domain_answer_share": arm_stats["tag_answer_share"].get(p["tag"], 0.0),
            "domain_answer_share_no_eos": arm_stats["tag_answer_share_no_eos"].get(p["tag"], 0.0),
            "control": ctrl_stats,
            "control_check_vs_existing_if_arm": control_check,
            "replay": {
                "rows": replay_stats["rows"],
                "total_positions": replay_stats["total_positions"],
                "answer_tokens": replay_stats["answer_tokens"],
                "tag_rows": replay_stats["tag_rows"],
                "tag_answer_share": replay_stats["tag_answer_share"],
                "e_creative_rows": e_rows,
                "e_creative_answer_share": e_share,
                "e_creative_boost_rows": e_rows_b,
                "e_creative_boost_answer_share": e_share_b,
                "note": "The old IF arm/control replay (same prefix) contains e_creative and "
                        "e_creative_boost; kept here for 1:1 comparability.",
            },
            "ultradata": {
                "rows": clean_stats["rows"],
                "total_positions": clean_stats["total_positions"],
                "answer_tokens": clean_stats["answer_tokens"],
                "answer_tokens_no_eos": clean_stats["answer_tokens_no_eos"],
            },
            "arm": arm_stats,
            "note": "Domain rows were screened with the robust all-candidate bidirectional "
                    "exact/8-gram audit against 610-v3en + CMMLU/IFEval/GSM8K/ASDiv/DeepMind/"
                    "BFCL/WMT23; replay rows are the fixed SFT-10.2 sample and were not "
                    "re-screened (existing protocol).",
        }
        stats_p.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({
            "preset": key, "clean_rows": n, "replay_rows_used": replay_n,
            "arm_rows": len(arm), "total_positions": arm_stats["total_positions"],
            "answer_tokens": arm_stats["answer_tokens"],
            "domain_answer_share": st["domain_answer_share"],
            "domain_answer_share_no_eos": st["domain_answer_share_no_eos"],
            "mix_sha256": mix_sha,
            "control_matches_existing": control_check,
            "replay_e_creative_rows": e_rows,
        }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
