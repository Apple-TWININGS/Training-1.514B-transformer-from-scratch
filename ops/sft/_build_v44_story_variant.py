#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build an E-story-heavy variant of the audited V44 story mix.

Reads the existing mix, keeps the replay block, upweights the E-drive
continuation rows by --e-mult, and fills the remaining domain budget by
sampling non-E story rows from the existing mix (with replacement if needed).
No new source text is introduced, so the eval audit of the base mix carries
over; this script only changes repetition/weights.

Usage (on 002):
  python ops/sft/_build_v44_story_variant.py --e-mult 2.0 \
      --out /root/autodl-tmp/sft_v20_extra/v44_story_eheavy_mix.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys

from tokenizers import Tokenizer

B = pathlib.Path("/root/autodl-tmp")
MIX = B / "sft_v20_extra" / "v44_story_mix.jsonl"
TOK = B / "tokenizer65k" / "tokenizer.json"
E_TAGS = {"e_story_cont", "e_novel_cont", "e_novel_supp"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e-mult", type=float, default=2.0)
    ap.add_argument("--out", default=str(B / "sft_v20_extra" / "v44_story_eheavy_mix.jsonl"))
    ap.add_argument("--summary", default="")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--total-tokens", type=int, default=15_360_000)
    ap.add_argument("--domain-share", type=float, default=0.72)
    a = ap.parse_args()
    tok = Tokenizer.from_file(str(TOK))

    rows = [json.loads(l) for l in MIX.open(encoding="utf-8") if l.strip()]
    def tlen(r):
        return min(len(tok.encode(str(r.get("prompt", ""))).ids)
                   + len(tok.encode(str(r.get("answer", ""))).ids) + 1, 4097)
    replay = [r for r in rows if str(r.get("tag", "")).startswith("replay")]
    domain = [r for r in rows if not str(r.get("tag", "")).startswith("replay")]
    e_rows = [r for r in domain if str(r.get("tag", "")) in E_TAGS]
    non_e = [r for r in domain if str(r.get("tag", "")) not in E_TAGS]
    replay_tok = sum(tlen(r) for r in replay)
    e_tok = sum(tlen(r) for r in e_rows)
    ne_tok = sum(tlen(r) for r in non_e)
    print(f"base: replay={len(replay)}/{replay_tok:,} domain={len(domain)} E={len(e_rows)}/{e_tok:,} nonE={len(non_e)}/{ne_tok:,}")

    n_e = int(round(a.e_mult))
    if n_e < 1:
        raise SystemExit("e-mult must be >= 1")
    final_e = e_rows * n_e
    e_final_tokens = e_tok * n_e
    domain_target = int(round(a.total_tokens * a.domain_share))
    ne_target = domain_target - e_final_tokens
    if ne_target < 0:
        raise SystemExit("E rows alone exceed domain target")
    rng = random.Random(a.seed)
    pool = list(non_e)
    out_non_e = []
    have = 0
    while have < ne_target and pool:
        rng.shuffle(pool)
        for r in pool:
            out_non_e.append(r)
            have += tlen(r)
            if have >= ne_target:
                break
    out = replay + final_e + out_non_e
    rng.shuffle(out)
    out_p = pathlib.Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by = collections.Counter()
    ans = collections.Counter()
    for r in out:
        t = str(r.get("tag", ""))
        by[t] += tlen(r)
        ans[t] += len(tok.encode(str(r.get("answer", ""))).ids) + 1
    total_t = sum(by.values())
    total_a = sum(ans.values())
    e_t = sum(by[t] for t in E_TAGS)
    e_a = sum(ans[t] for t in E_TAGS)
    summary = {
        "out": str(out_p), "rows": len(out), "tokens": total_t,
        "replay_rows": len(replay), "domain_tokens": total_t - replay_tok,
        "e_mult": a.e_mult, "e_final_rows": len(final_e), "e_final_tokens": e_t,
        "e_answer_tokens": e_a, "total_answer_tokens": total_a,
        "e_answer_share": round(e_a / max(1, total_a), 4),
        "e_domain_token_share": round(e_t / max(1, total_t - replay_tok), 4),
        "by_tag_tokens": dict(by),
        "by_tag_answer_tokens": dict(ans),
    }
    sp = pathlib.Path(a.summary) if a.summary else out_p.with_suffix(".summary.json")
    sp.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("rows", "tokens", "e_mult", "e_final_tokens",
                                              "e_answer_share", "e_domain_token_share")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
