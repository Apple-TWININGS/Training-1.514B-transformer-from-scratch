#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the token-balanced router-training mix for the 6-expert V23 MoE.

Six groups:
    general     - SFT-10.2 rows that are not creative / agent_tool
    code_tool   - SFT-10.2 agent_tool + V21 code/tool strict & codetool rows
    story       - V21 story rows (non-replay)
    creative    - SFT-10.2 e_creative / e_creative_boost
    reasoning   - V23 reasoning expert mix, domain rows only (no replay_*)
    english     - V23 english expert mix, domain rows only (no replay_*)

Token budgets (positions capped at 2048+1, same as the router trainer):
    general 1.4M, code_tool 1.0M, story 1.0M, creative 0.6M,
    reasoning 1.2M, english 0.6M  -> 5.8M positions total.

Replay rows inside the expert mixes carry group ``replay:*`` and are excluded
here; the router should learn domain routing from real domain rows, while
"general" comes from the SFT-10.2 pool as in V22.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random

BUDGETS = {
    "general": 1_400_000, "code_tool": 1_000_000, "story": 1_000_000,
    "creative": 600_000, "reasoning": 1_200_000, "english": 600_000,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sft-mix", required=True)
    ap.add_argument("--codetool", required=True)
    ap.add_argument("--story", required=True)
    ap.add_argument("--reasoning-mix", required=True)
    ap.add_argument("--english-mix", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", default="")
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--maxlen", type=int, default=2048)
    ap.add_argument("--budgets-json", default="",
                    help="override budgets, e.g. the JSON of BUDGETS")
    a = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tok)
    budgets = dict(BUDGETS)
    if a.budgets_json:
        budgets.update({k: int(v) for k, v in json.loads(a.budgets_json).items()})

    def tlen(p, ans):
        q = tok.encode(str(p)).ids
        r = tok.encode(str(ans)).ids
        return min(len(q) + len(r) + 1, a.maxlen + 1)

    def sample_group(rows, budget, rng):
        rng.shuffle(rows)
        out, used = [], 0
        for r in rows:
            if used >= budget:
                break
            n = tlen(r["prompt"], r["answer"])
            if used + n > budget + 128:
                continue
            out.append(r)
            used += n
        return out, used

    rng = random.Random(a.seed)
    buckets: dict[str, list[dict]] = {k: [] for k in budgets}

    with open(a.sft_mix, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            t = str(r.get("tag", ""))
            item = {"prompt": str(r["prompt"]), "answer": str(r["answer"]), "tag": t}
            if t in ("e_creative", "e_creative_boost"):
                item["group"] = "creative"
                buckets["creative"].append(item)
            elif t == "agent_tool":
                item["group"] = "code_tool"
                buckets["code_tool"].append(item)
            else:
                item["group"] = "general"
                buckets["general"].append(item)
    with open(a.story, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            t = str(r.get("tag", ""))
            if t.startswith("replay_"):
                continue
            buckets["story"].append({"prompt": str(r["prompt"]), "answer": str(r["answer"]),
                                     "tag": t, "group": "story"})
    with open(a.codetool, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            t = str(r.get("tag", ""))
            if t.startswith("hard_") or t.startswith("codetool_") or t == "replay_agent_tool":
                buckets["code_tool"].append({"prompt": str(r["prompt"]), "answer": str(r["answer"]),
                                             "tag": t, "group": "code_tool"})
    for grp, path in (("reasoning", a.reasoning_mix), ("english", a.english_mix)):
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if not str(r.get("group", "")).startswith("domain:"):
                    continue
                buckets[grp].append({"prompt": str(r["prompt"]), "answer": str(r["answer"]),
                                     "tag": str(r.get("tag", "")), "group": grp})
    print("buckets", {k: len(v) for k, v in buckets.items()}, flush=True)

    out = []
    by_group = {}
    for g, budget in budgets.items():
        rows, used = sample_group(buckets[g], budget, rng)
        out.extend(rows)
        by_group[g] = {"rows": len(rows), "tokens": used, "target": budget,
                       "available_rows": len(buckets[g])}
        print(f"{g:10s} rows={len(rows):6d} pos={used:9,d} target={budget:9,d}", flush=True)
    rng.shuffle(out)
    out_path = pathlib.Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps({"prompt": r["prompt"], "answer": r["answer"],
                                "tag": r["tag"], "group": r["group"]}, ensure_ascii=False) + "\n")

    pos = collections.Counter()
    rows = collections.Counter()
    for r in out:
        pos[r["group"]] += tlen(r["prompt"], r["answer"])
        rows[r["group"]] += 1
    tot = sum(pos.values())
    summary = {
        "out": str(out_path), "seed": a.seed, "maxlen": a.maxlen,
        "rows_total": len(out), "tokens_total": tot,
        "rows": dict(rows), "tokens": dict(pos),
        "tokens_share": {k: round(v / max(1, tot), 4) for k, v in pos.items()},
        "budgets": budgets, "by_group": by_group,
        "sources": {"sft_mix": a.sft_mix, "codetool": a.codetool, "story": a.story,
                    "reasoning_mix": a.reasoning_mix, "english_mix": a.english_mix},
    }
    sp = pathlib.Path(a.summary) if a.summary else pathlib.Path(str(out_path) + ".summary.json")
    sp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out_path, "rows", len(out), "tokens", tot)
    print("shares", summary["tokens_share"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
