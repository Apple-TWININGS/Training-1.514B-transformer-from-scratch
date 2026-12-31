#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Independent audit of the IF think / Chinese-general no_think clean+mix files.

Uses the robust ALL-CANDIDATE bidirectional exact/8-gram matcher (see
_build_ultradata_clean_strict.py) against:
  610-v3en (610), CMMLU-11,582, IFEval-541, GSM8K-1,319, ASDiv-500, DeepMind-500,
  BFCL-v3-simple-400, WMT23-200 (prompt + source).
Answer side: GSM8K full solutions + WMT23 references (length >= 40).

For each arm it reports:
  * clean rows: prompt/answer exact+near hits, by eval set;
  * mix rows: the same, split into the UltraData domain rows vs replay rows;
  * domain-vs-clean UID consistency, token/row recomputation versus the stats;
  * replay tag composition including e_creative / e_creative_boost;
  * replay-prefix consistency between the two mixes (CG replay ⊆ IF replay).

It is read-only and only writes the audit JSON given by --out.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import pathlib
import sys
import time

from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]


def load_mod():
    p = ROOT / "ops/sft/_build_ultradata_clean_strict.py"
    spec = importlib.util.spec_from_file_location("uds_clean", str(p))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


U = load_mod()
REQUIRED_SETS = ["610v3en", "cmmlu11582", "ifeval541", "gsm8k1319"]


def load_jsonl(p: pathlib.Path) -> list[dict]:
    out = []
    with p.open("rb") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line.decode("utf-8")))
    return out


def load_answer_items(root: pathlib.Path, wmt23: pathlib.Path) -> list[tuple[str, str]]:
    items = []
    gsm = root / "docs/bench/external_full/gsm8k_1319.jsonl"
    for line in gsm.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            a = str(r.get("answer", ""))
            if len(a) >= 40:
                items.append(("gsm8k_answer", a))
    for line in wmt23.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            a = str(r.get("reference", ""))
            if len(a) >= 40:
                items.append(("wmt23_ref", a))
    return items


def audit_rows(rows, pidx, aidx, group_fn, max_examples=12):
    out = {
        "rows": len(rows),
        "prompt_exact_rows": 0, "prompt_near_rows": 0,
        "answer_exact_rows": 0, "answer_near_rows": 0,
        "rows_with_prompt_hit": 0, "rows_with_answer_hit": 0,
        "skipped_long_rows": 0,
        "prompt_exact_by_set": collections.Counter(),
        "prompt_near_by_set": collections.Counter(),
        "answer_exact_by_set": collections.Counter(),
        "answer_near_by_set": collections.Counter(),
        "by_group": {},
        "examples": [],
    }
    group_stats = collections.defaultdict(lambda: {
        "rows": 0, "prompt_exact_rows": 0, "prompt_near_rows": 0,
        "answer_exact_rows": 0, "answer_near_rows": 0,
        "rows_with_prompt_hit": 0, "rows_with_answer_hit": 0,
        "prompt_exact_by_set": collections.Counter(),
        "prompt_near_by_set": collections.Counter(),
        "answer_exact_by_set": collections.Counter(),
        "answer_near_by_set": collections.Counter(),
    })
    for r in rows:
        g = group_fn(r)
        gs = group_stats[g]
        gs["rows"] += 1
        q = str(r.get("prompt", ""))
        a = str(r.get("answer", ""))
        if len(q) > 20000 or len(a) > 20000:
            out["skipped_long_rows"] += 1
        ph = pidx.match(q)
        ah = aidx.match(a) if len(a) >= 40 else None
        if ph is not None:
            out["rows_with_prompt_hit"] += 1
            gs["rows_with_prompt_hit"] += 1
            if ph[0] == "exact":
                out["prompt_exact_rows"] += 1
                gs["prompt_exact_rows"] += 1
                for nm in ph[1]:
                    out["prompt_exact_by_set"][nm] += 1
                    gs["prompt_exact_by_set"][nm] += 1
            else:
                out["prompt_near_rows"] += 1
                gs["prompt_near_rows"] += 1
                nm = ph[1][0]
                out["prompt_near_by_set"][nm] += 1
                gs["prompt_near_by_set"][nm] += 1
            if len(out["examples"]) < max_examples:
                out["examples"].append({"side": "prompt", "group": g, "kind": ph[0],
                                        "hit": ph[1], "tag": r.get("tag"),
                                        "uid": r.get("uid"), "prompt": q[:160]})
        if ah is not None:
            out["rows_with_answer_hit"] += 1
            gs["rows_with_answer_hit"] += 1
            if ah[0] == "exact":
                out["answer_exact_rows"] += 1
                gs["answer_exact_rows"] += 1
                for nm in ah[1]:
                    out["answer_exact_by_set"][nm] += 1
                    gs["answer_exact_by_set"][nm] += 1
            else:
                out["answer_near_rows"] += 1
                gs["answer_near_rows"] += 1
                nm = ah[1][0]
                out["answer_near_by_set"][nm] += 1
                gs["answer_near_by_set"][nm] += 1
            if len(out["examples"]) < max_examples:
                out["examples"].append({"side": "answer", "group": g, "kind": ah[0],
                                        "hit": ah[1], "tag": r.get("tag"),
                                        "uid": r.get("uid"), "answer": a[:160]})
    # serialise counters
    for k in ("prompt_exact_by_set", "prompt_near_by_set", "answer_exact_by_set", "answer_near_by_set"):
        out[k] = dict(out[k])
    out["required_sets"] = {
        s: {"prompt_exact": out["prompt_exact_by_set"].get(s, 0),
            "prompt_near": out["prompt_near_by_set"].get(s, 0),
            "answer_exact": out["answer_exact_by_set"].get(s, 0),
            "answer_near": out["answer_near_by_set"].get(s, 0)}
        for s in REQUIRED_SETS
    }
    for g, gs in group_stats.items():
        for k in ("prompt_exact_by_set", "prompt_near_by_set", "answer_exact_by_set", "answer_near_by_set"):
            gs[k] = dict(gs[k])
        gs["required_sets"] = {
            s: {"prompt_exact": gs["prompt_exact_by_set"].get(s, 0),
                "prompt_near": gs["prompt_near_by_set"].get(s, 0),
                "answer_exact": gs["answer_exact_by_set"].get(s, 0),
                "answer_near": gs["answer_near_by_set"].get(s, 0)}
            for s in REQUIRED_SETS
        }
        out["by_group"][g] = gs
    return out


def token_stats(rows, tok, group_fn):
    tags = collections.Counter()
    ans = collections.Counter()
    ans_no_eos = collections.Counter()
    total = 0
    for r in rows:
        p = tok.encode(str(r["prompt"])).ids
        a = tok.encode(str(r["answer"])).ids
        t = str(r.get("tag"))
        tags[t] += 1
        total += len(p) + len(a) + 1
        ans[t] += len(a) + 1
        ans_no_eos[t] += len(a)
    at = sum(ans.values())
    ant = sum(ans_no_eos.values())
    return {
        "rows": len(rows), "total_positions": total,
        "answer_tokens": at, "answer_tokens_no_eos": ant,
        "tag_rows": dict(tags),
        "tag_answer_share": {k: round(v / max(1, at), 4) for k, v in ans.items()},
        "tag_answer_share_no_eos": {k: round(v / max(1, ant), 4) for k, v in ans_no_eos.items()},
    }


def replay_sig(rows, domain_tag):
    out = []
    for r in rows:
        if r.get("tag") != domain_tag:
            out.append(hashlib.sha1((str(r["prompt"]) + "\0" + str(r["answer"])).encode("utf-8")).hexdigest())
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--if-think-clean", required=True)
    ap.add_argument("--if-think-mix", required=True)
    ap.add_argument("--if-think-clean-stats", required=True)
    ap.add_argument("--if-think-mix-stats", required=True)
    ap.add_argument("--cg-clean", required=True)
    ap.add_argument("--cg-mix", required=True)
    ap.add_argument("--cg-clean-stats", required=True)
    ap.add_argument("--cg-mix-stats", required=True)
    ap.add_argument("--wmt23", required=True)
    ap.add_argument("--tok", default=str(ROOT / "tokenizer65k/tokenizer.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tok = Tokenizer.from_file(a.tok)
    wmt = pathlib.Path(a.wmt23)
    prompts = U.load_eval_prompts(ROOT, wmt)
    pidx = U.Index(prompts)
    answers = load_answer_items(ROOT, wmt)
    aidx = U.Index(answers)
    print(f"eval prompts={len(prompts)} indexed={len(pidx.names)}; answer refs={len(answers)} indexed={len(aidx.names)}", flush=True)

    arms = {
        "if_think": {
            "clean": a.if_think_clean, "mix": a.if_think_mix,
            "clean_stats": a.if_think_clean_stats, "mix_stats": a.if_think_mix_stats,
            "domain_tag": "ultradata_if_think",
        },
        "cg_no_think": {
            "clean": a.cg_clean, "mix": a.cg_mix,
            "clean_stats": a.cg_clean_stats, "mix_stats": a.cg_mix_stats,
            "domain_tag": "ultradata_cg_no_think",
        },
    }
    out = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "method": "robust all-candidate bidirectional exact+8gram (>=0.90); answer side GSM8K/WMT23 refs", "arms": {}}
    replay_sigs = {}
    for name, cfg in arms.items():
        print(f"[{name}] loading...", flush=True)
        clean = load_jsonl(pathlib.Path(cfg["clean"]))
        mix = load_jsonl(pathlib.Path(cfg["mix"]))
        cs = json.loads(pathlib.Path(cfg["clean_stats"]).read_text(encoding="utf-8"))
        ms = json.loads(pathlib.Path(cfg["mix_stats"]).read_text(encoding="utf-8"))
        dtag = cfg["domain_tag"]
        clean_audit = audit_rows(clean, pidx, aidx, lambda r: "domain")
        mix_audit = audit_rows(mix, pidx, aidx, lambda r: "domain" if r.get("tag") == dtag else "replay")
        # token recomputation
        clean_tok = token_stats(clean, tok, lambda r: "domain")
        mix_tok = token_stats(mix, tok, lambda r: "domain" if r.get("tag") == dtag else "replay")
        # checks
        clean_uids = collections.Counter(str(r.get("uid")) for r in clean)
        mix_domain_uids = collections.Counter(str(r.get("uid")) for r in mix if r.get("tag") == dtag)
        replay_sigs[name] = replay_sig(mix, dtag)
        checks = {
            "clean_rows_match_stats": len(clean) == cs.get("kept_rows"),
            "clean_total_tokens_match": clean_tok["total_positions"] == cs.get("total_tokens_sum"),
            "clean_answer_tokens_match": clean_tok["answer_tokens_no_eos"] == cs.get("answer_tokens_sum"),
            "clean_tag_rows": clean_tok["tag_rows"],
            "mix_rows_match_stats": len(mix) == ms.get("arm", {}).get("rows") == 30000,
            "mix_total_positions_match": mix_tok["total_positions"] == ms.get("arm", {}).get("total_positions"),
            "mix_answer_tokens_match": mix_tok["answer_tokens"] == ms.get("arm", {}).get("answer_tokens"),
            "mix_tag_rows_match": mix_tok["tag_rows"] == ms.get("arm", {}).get("tag_rows"),
            "mix_tag_answer_share_match": mix_tok["tag_answer_share"] == ms.get("arm", {}).get("tag_answer_share"),
            "domain_rows_match_clean_uids": mix_domain_uids == clean_uids,
            "domain_rows_count": sum(mix_domain_uids.values()),
            "clean_rows_count": len(clean),
            "replay_rows_count": len(mix) - sum(mix_domain_uids.values()),
            "control_matches_existing": ms.get("control_check_vs_existing_if_arm"),
            "clean_zero_eval_hits": (clean_audit["rows_with_prompt_hit"] == 0 and clean_audit["rows_with_answer_hit"] == 0),
            "mix_domain_zero_eval_hits": (mix_audit["by_group"].get("domain", {}).get("rows_with_prompt_hit", 0) == 0
                                          and mix_audit["by_group"].get("domain", {}).get("rows_with_answer_hit", 0) == 0),
            "mix_replay_prompt_hits": mix_audit["by_group"].get("replay", {}).get("rows_with_prompt_hit", 0),
            "mix_replay_answer_hits": mix_audit["by_group"].get("replay", {}).get("rows_with_answer_hit", 0),
        }
        out["arms"][name] = {
            "clean_path": cfg["clean"], "mix_path": cfg["mix"],
            "clean_sha256": hashlib.sha256(pathlib.Path(cfg["clean"]).read_bytes()).hexdigest(),
            "mix_sha256": hashlib.sha256(pathlib.Path(cfg["mix"]).read_bytes()).hexdigest(),
            "clean_eval": clean_audit,
            "mix_eval": mix_audit,
            "clean_token_recomputed": clean_tok,
            "mix_token_recomputed": mix_tok,
            "checks": checks,
            "mix_stats_replay": ms.get("replay"),
            "mix_stats_domain_answer_share": ms.get("domain_answer_share"),
            "mix_stats_domain_answer_share_no_eos": ms.get("domain_answer_share_no_eos"),
        }
        print(f"[{name}] clean hits prompt/answer = {clean_audit['rows_with_prompt_hit']}/{clean_audit['rows_with_answer_hit']}; "
              f"mix domain prompt/answer = {mix_audit['by_group'].get('domain', {}).get('rows_with_prompt_hit',0)}/"
              f"{mix_audit['by_group'].get('domain', {}).get('rows_with_answer_hit',0)}; "
              f"replay prompt/answer = {mix_audit['by_group'].get('replay', {}).get('rows_with_prompt_hit',0)}/"
              f"{mix_audit['by_group'].get('replay', {}).get('rows_with_answer_hit',0)}", flush=True)
        print(f"[{name}] checks: {json.dumps({k: v for k, v in checks.items() if k not in ('clean_tag_rows','control_matches_existing')}, ensure_ascii=False)}", flush=True)

    # cross-arm replay prefix check: CG replay should be subset of IF replay
    a_if = set(replay_sigs.get("if_think", []))
    a_cg = set(replay_sigs.get("cg_no_think", []))
    out["replay_prefix_check"] = {
        "if_replay_rows": len(a_if), "cg_replay_rows": len(a_cg),
        "cg_replay_subset_of_if_replay": a_cg <= a_if,
        "cg_replay_only": len(a_cg - a_if),
        "note": "CG replay = sampled[:20186], IF replay = sampled[:20690], same seed 20261229; sets should be nested.",
    }
    out["summary"] = {
        k: {
            "clean_rows": v["clean_token_recomputed"]["rows"],
            "mix_rows": v["mix_token_recomputed"]["rows"],
            "domain_rows": v["checks"]["domain_rows_count"],
            "replay_rows": v["checks"]["replay_rows_count"],
            "clean_eval_prompt_hits": v["clean_eval"]["rows_with_prompt_hit"],
            "clean_eval_answer_hits": v["clean_eval"]["rows_with_answer_hit"],
            "mix_domain_eval_prompt_hits": v["mix_eval"]["by_group"].get("domain", {}).get("rows_with_prompt_hit", 0),
            "mix_domain_eval_answer_hits": v["mix_eval"]["by_group"].get("domain", {}).get("rows_with_answer_hit", 0),
            "mix_replay_eval_prompt_hits": v["mix_eval"]["by_group"].get("replay", {}).get("rows_with_prompt_hit", 0),
            "mix_replay_eval_answer_hits": v["mix_eval"]["by_group"].get("replay", {}).get("rows_with_answer_hit", 0),
            "domain_answer_share": v["mix_stats_domain_answer_share"],
            "domain_answer_share_no_eos": v["mix_stats_domain_answer_share_no_eos"],
            "clean_zero_eval_hits": v["checks"]["clean_zero_eval_hits"],
            "mix_domain_zero_eval_hits": v["checks"]["mix_domain_zero_eval_hits"],
        } for k, v in out["arms"].items()
    }
    pathlib.Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("audit ->", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
