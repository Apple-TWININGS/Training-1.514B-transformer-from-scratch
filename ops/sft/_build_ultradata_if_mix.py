#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the control / UltraData-IF replay mixes for the IF SFT ablation.

Runs on the training host (002).  Starts from the released SFT-10.2 full mix
(307,680 rows) and the filtered UltraData-SFT-2605 IF no_think subset.

  control : N replay rows sampled from SFT-10.2 (seed 20261229)
  arm     : N total rows = (N - len(if_rows)) replay rows from the same
            sampled list + all filtered IF rows

Both mixes have the same row count and are trained for the same 1,200 steps
(batch 1, seq 4096, packed, lr 3e-7) from SFT-10.2 final.  The only intended
difference is that the IF arm replaces that many replay rows with UltraData IF.

Outputs go next to the mixes as:
  ultradata_if_control_mix.jsonl
  ultradata_if_arm_mix.jsonl
  ultradata_if_mix_stats.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import random
import sys
import time

from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]


def load_jsonl(p: pathlib.Path) -> list[dict]:
    out = []
    with p.open("rb") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line.decode("utf-8")))
    return out


def norm(s: str) -> str:
    import re
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", default="/root/autodl-tmp/sft_v20/sft10_2_full_mix_v1.jsonl")
    ap.add_argument("--ultradata", required=True)
    ap.add_argument("--out-dir", default="/root/autodl-tmp/quality_new_experts")
    ap.add_argument("--rows", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--max-if", type=int, default=0, help="cap IF rows (0=all)")
    a = ap.parse_args()

    replay = load_jsonl(pathlib.Path(a.replay))
    if_rows = load_jsonl(pathlib.Path(a.ultradata))
    if a.max_if > 0:
        if_rows = if_rows[: a.max_if]
    if not if_rows:
        raise SystemExit("no IF rows")
    if len(if_rows) >= a.rows:
        raise SystemExit(f"IF rows ({len(if_rows)}) >= rows ({a.rows}); lower --rows or cap --max-if")
    rng = random.Random(a.seed)
    # deterministic random sample of replay rows (same input order on every run)
    sampled = rng.sample(replay, a.rows)
    control = list(sampled)
    arm_replay_n = a.rows - len(if_rows)
    arm = [dict(r) for r in sampled[:arm_replay_n]]
    for r in if_rows:
        arm.append({"prompt": r["prompt"], "answer": r["answer"],
                    "tag": "ultradata_if_no_think", "uid": r.get("uid")})
    random.Random(a.seed + 1).shuffle(arm)

    outdir = pathlib.Path(a.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    ctrl_p = outdir / "ultradata_if_control_mix.jsonl"
    arm_p = outdir / "ultradata_if_arm_mix.jsonl"
    for p, rows in ((ctrl_p, control), (arm_p, arm)):
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                     encoding="utf-8")

    tok = Tokenizer.from_file(a.tok)
    def stats(rows):
        tags = collections.Counter(str(r.get("tag")) for r in rows)
        ans = collections.Counter()
        pos = 0
        total = 0
        for r in rows:
            p_ids = tok.encode(str(r["prompt"])).ids
            a_ids = tok.encode(str(r["answer"])).ids
            n = len(p_ids) + len(a_ids) + 1
            total += n
            ans[str(r.get("tag"))] += len(a_ids) + 1
        at = sum(ans.values())
        return {
            "rows": len(rows), "total_positions": total,
            "answer_tokens": at,
            "tag_rows": dict(tags),
            "tag_answer_share": {k: round(v / max(1, at), 4) for k, v in ans.items()},
        }
    overlap = len({norm(r["prompt"]) for r in if_rows} & {norm(r["prompt"]) for r in replay})
    st = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": a.seed, "target_rows": a.rows,
        "if_rows": len(if_rows), "replay_rows": len(replay),
        "arm_replay_rows": arm_replay_n,
        "if_replay_prompt_overlap": overlap,
        "if_sha256": hashlib.sha256(pathlib.Path(a.ultradata).read_bytes()).hexdigest(),
        "control_sha256": hashlib.sha256(ctrl_p.read_bytes()).hexdigest(),
        "arm_sha256": hashlib.sha256(arm_p.read_bytes()).hexdigest(),
        "control": stats(control), "arm": stats(arm),
    }
    sp = outdir / "ultradata_if_mix_stats.json"
    sp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(st, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
