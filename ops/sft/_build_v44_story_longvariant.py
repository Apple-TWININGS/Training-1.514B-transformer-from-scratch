#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build a long-story-heavy variant of the audited V44 story mix."""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random

from tokenizers import Tokenizer

B = pathlib.Path("/root/autodl-tmp")
MIX = B / "sft_v20_extra" / "v44_story_mix.jsonl"
TOK = B / "tokenizer65k" / "tokenizer.json"
LONG_TAGS = {"fiction_long", "fiction_long_chunk", "v7d_story_long", "e_novel_cont", "e_novel_supp"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mult", type=float, default=2.0)
    ap.add_argument("--out", default=str(B / "sft_v20_extra" / "v44_story_longheavy_mix.jsonl"))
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
    long_rows = [r for r in domain if str(r.get("tag", "")) in LONG_TAGS]
    short_rows = [r for r in domain if str(r.get("tag", "")) not in LONG_TAGS]
    replay_tok = sum(tlen(r) for r in replay)
    long_tok = sum(tlen(r) for r in long_rows)
    short_tok = sum(tlen(r) for r in short_rows)
    print(f"base replay={len(replay)}/{replay_tok:,} long={len(long_rows)}/{long_tok:,} other={len(short_rows)}/{short_tok:,}")
    n_long = int(round(a.mult))
    final_long = long_rows * n_long
    long_final_tok = long_tok * n_long
    domain_target = int(round(a.total_tokens * a.domain_share))
    other_target = domain_target - long_final_tok
    if other_target < 0:
        raise SystemExit("long rows exceed domain target")
    rng = random.Random(a.seed)
    pool = list(short_rows)
    out_other = []
    have = 0
    while have < other_target and pool:
        rng.shuffle(pool)
        for r in pool:
            out_other.append(r)
            have += tlen(r)
            if have >= other_target:
                break
    out = replay + final_long + out_other
    rng.shuffle(out)
    out_p = pathlib.Path(a.out)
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
    long_a = sum(ans[t] for t in LONG_TAGS)
    e_tags = {"e_story_cont", "e_novel_cont", "e_novel_supp"}
    e_a = sum(ans[t] for t in e_tags)
    summary = {
        "out": str(out_p), "rows": len(out), "tokens": total_t, "replay_tokens": replay_tok,
        "long_mult": a.mult, "long_final_tokens": sum(by[t] for t in LONG_TAGS),
        "long_answer_share": round(long_a / max(1, total_a), 4),
        "e_answer_share": round(e_a / max(1, total_a), 4),
        "total_answer_tokens": total_a, "by_tag_tokens": dict(by),
        "by_tag_answer_tokens": dict(ans),
    }
    sp = pathlib.Path(a.summary) if a.summary else out_p.with_suffix(".summary.json")
    sp.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("rows", "tokens", "long_mult", "long_final_tokens",
                                              "long_answer_share", "e_answer_share")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
