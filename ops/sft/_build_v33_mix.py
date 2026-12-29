#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build a V33/V34 mix: one pre-balanced domain JSONL + SFT-10.2 replay.

Unlike `_build_expert_mix_v23.py` this needs no teacher-score file: the V33
translation domain (TowerBlocks-MT zh<->en + WMT multi-domain zh<->en) is
already balanced at the row level (~7:3), and the V34 English-patch domain is
built the same way.  The only share we control here is domain : replay, set to
72:28 like the V27-2x recipe.

Replay rows are sampled per group from the SFT-10.2 mix with the same buckets
as `_build_expert_mix_v23.py` (so `e_ind_lang` is excluded by default and the
generic buckets keep their relative shares).

Usage:
  python ops/sft/_build_v33_mix.py \
      --domain-jsonl /root/autodl-tmp/quality_new_experts/mt_v33/translation_v33.gated.jsonl \
      --out /root/autodl-tmp/quality_new_experts/reasoning_v33_mt_mix.jsonl \
      --summary /root/autodl-tmp/quality_new_experts/reasoning_v33_mt_mix.summary.json \
      --steps 1400
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _build_expert_mix_v23 import (  # noqa: E402
    REPLAY_GROUPS, EvalScreen, _tlen, load_eval_prompts, norm_prompt,
)

# shares of the replay block (copy of the english_v31 / english_v28 profile)
REPLAY_SHARES = {
    "safety_eq": 0.18, "agent": 0.08, "english_fmt": 0.10,
    "v5_replay": 0.18, "creative": 0.12, "knowledge": 0.28, "fmt_halluc": 0.06,
}


def _clean_text(s: str) -> str:
    """Normalize Unicode line separators that break str.splitlines() JSONL readers."""
    return (s.replace("\u0085", "\n").replace("\u2028", "\n").replace("\u2029", "\n")
            .replace("\x0b", "\n").replace("\x0c", "\n")
            .replace("\x1c", "\n").replace("\x1d", "\n").replace("\x1e", "\n"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain-jsonl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", default="")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=1400, help="only used for the epoch estimate")
    ap.add_argument("--domain-share", type=float, default=0.72)
    ap.add_argument("--replay-mix", default="/root/autodl-tmp/sft_v20/sft10_2_full_mix_plus_fmt_halluc.jsonl")
    ap.add_argument("--replay-shares-json", default="")
    ap.add_argument("--replay-skip-tags", default="e_ind_lang")
    ap.add_argument("--domain-tokens", type=int, default=0, help="optional cap; 0 = all domain rows")
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--eval", nargs="*", default=None)
    ap.add_argument("--no-eval-screen", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tok)
    rng = random.Random(a.seed)

    screen = None
    if not a.no_eval_screen:
        evals = a.eval
        if evals is None:
            evals = [
                str(ROOT / "docs/bench/bench300-v3-1123.json"),
                str(ROOT / "dist/20261122/bench/tool_125.json"),
                str(ROOT / "dist/20261122/bench/supp_200.json"),
                str(ROOT / "docs/bench/expert_probes_v26/all.jsonl"),
                str(ROOT / "docs/bench/expert_suite_v23.jsonl"),
                str(ROOT / "docs/bench/general140_v24.jsonl"),
                *(str(p) for p in sorted((ROOT / "docs/bench/hardbench").glob("*.json"))),
            ]
        prompts = load_eval_prompts(evals)
        screen = EvalScreen(prompts)
        print(f"[eval] prompts={len(prompts)}", flush=True)

    drops: collections.Counter = collections.Counter()
    dom: list[dict] = []
    seen: set[str] = set()
    with open(a.domain_jsonl, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            p = _clean_text(str(r.get("prompt", "")))
            ans = _clean_text(str(r.get("answer", "")))
            if not p.strip() or not ans.strip():
                drops["empty"] += 1
                continue
            k = norm_prompt(p)
            if k in seen:
                drops["dup_prompt"] += 1
                continue
            if screen is not None:
                v1, _ = screen.check(p)
                v2, _ = screen.check(ans)
                if v1 or v2:
                    drops["eval_" + (v1 or v2)] += 1
                    continue
            seen.add(k)
            dom.append({
                "prompt": p, "answer": ans,
                "tag": str(r.get("tag", "domain")), "group": str(r.get("group", "domain")),
                "src": str(r.get("src", "")), "direction": str(r.get("direction", "")),
                "tokens": _tlen(tok, p, ans, a.seq),
            })
    total_dom = sum(r["tokens"] for r in dom)
    if a.domain_tokens and total_dom > a.domain_tokens:
        rng.shuffle(dom)
        picked, used = [], 0
        for r in dom:
            if used + r["tokens"] > a.domain_tokens:
                continue
            picked.append(r)
            used += r["tokens"]
            if used >= a.domain_tokens:
                break
        dom = picked
        total_dom = used
    dom_rows = dom
    dom_tokens = sum(r["tokens"] for r in dom_rows)
    print(f"[domain] rows={len(dom_rows)} tokens={dom_tokens/1e6:.2f}M (natural {len(seen)} prompts)", flush=True)

    # ---- SFT-10.2 replay -------------------------------------------------------
    replay_shares = dict(REPLAY_SHARES)
    if a.replay_shares_json:
        replay_shares.update(json.loads(a.replay_shares_json))
    skip_tags = {t.strip() for t in a.replay_skip_tags.split(",") if t.strip()}
    replay_target = int(round(dom_tokens * (1.0 - a.domain_share) / a.domain_share))
    buckets: dict[str, list[dict]] = {g: [] for g in replay_shares}
    used_keys = {norm_prompt(x["prompt"]) for x in dom_rows}
    replay_path = pathlib.Path(a.replay_mix)
    if not replay_path.is_file():
        raise SystemExit(f"missing replay mix: {replay_path}")
    with replay_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            t = str(r.get("tag", ""))
            if t in skip_tags:
                drops["replay_skip_tag"] += 1
                continue
            if t in ("e_creative", "e_creative_boost") and replay_shares.get("creative", 0) <= 0:
                continue
            p = _clean_text(str(r.get("prompt", "")))
            ans = _clean_text(str(r.get("answer", "")))
            if not p.strip() or not ans.strip():
                continue
            k = norm_prompt(p)
            if k in used_keys:
                drops["replay_prompt_in_domain"] += 1
                continue
            if screen is not None:
                v, _ = screen.check(p)
                if v:
                    drops["replay_" + v] += 1
                    continue
            for g, pred in REPLAY_GROUPS.items():
                if g in replay_shares and pred(t):
                    buckets[g].append({
                        "prompt": p, "answer": ans, "tag": "replay_" + t,
                        "group": "replay:" + g, "tokens": _tlen(tok, p, ans, a.seq), "_k": k,
                    })
                    break

    replay_rows: list[dict] = []
    replay_by_group = {}
    for g, share in replay_shares.items():
        budget = int(replay_target * share)
        items = list(buckets[g])
        rng.shuffle(items)
        used, rows = 0, []
        local_seen = set(used_keys)
        for rec in items:
            if rec["_k"] in local_seen:
                continue
            if used + rec["tokens"] > budget + 64:
                continue
            rows.append(rec)
            local_seen.add(rec["_k"])
            used += rec["tokens"]
            if used >= budget:
                break
        for rec in rows:
            replay_rows.append({"prompt": rec["prompt"], "answer": rec["answer"],
                                "tag": rec["tag"], "group": rec["group"]})
        used_keys |= {r["_k"] for r in rows}
        replay_by_group[g] = {"rows": len(rows), "tokens": used,
                              "target_tokens": budget, "available_rows": len(items),
                              "target_share": share}
        print(f"[replay] {g:12s} rows={len(rows):6d} tokens={used/1e6:6.2f}M target={budget/1e6:6.2f}M", flush=True)
    replay_tokens = sum(v["tokens"] for v in replay_by_group.values())
    total_tokens = dom_tokens + replay_tokens

    out_rows = [{"prompt": r["prompt"], "answer": r["answer"], "tag": r["tag"], "group": r["group"]}
                for r in dom_rows] + replay_rows
    rng.shuffle(out_rows)

    by_src = collections.Counter(r.get("src", "") for r in dom_rows)
    by_dir = collections.Counter(r.get("direction", "") for r in dom_rows)
    summary = {
        "domain_jsonl": a.domain_jsonl,
        "rows": len(out_rows),
        "tokens": total_tokens,
        "domain_rows": len(dom_rows), "domain_tokens": dom_tokens,
        "replay_rows": len(replay_rows), "replay_tokens": replay_tokens,
        "domain_share": dom_tokens / max(1, total_tokens),
        "replay_share": replay_tokens / max(1, total_tokens),
        "target_domain_share": a.domain_share,
        "domain_by_src": dict(by_src), "domain_by_direction": dict(by_dir),
        "replay_by_group": replay_by_group,
        "replay_skip_tags": sorted(skip_tags),
        "drops": dict(drops),
        "steps": a.steps, "seq": a.seq,
        "tokens_per_step": a.steps * a.seq,
        "epochs_estimate": (a.steps * a.seq) / max(1, total_tokens),
        "seed": a.seed,
    }
    print(f"[mix] rows={len(out_rows)} tokens={total_tokens/1e6:.2f}M domain_share={summary['domain_share']:.3f} "
          f"epoch~{summary['epochs_estimate']:.2f} at {a.steps} steps", flush=True)
    print(f"[drops] {dict(drops)}", flush=True)
    if a.dry_run:
        return 0
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sp = pathlib.Path(a.summary or (str(out) + ".summary.json"))
    sp.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[wrote] {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
