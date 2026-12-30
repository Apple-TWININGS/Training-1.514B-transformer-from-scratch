#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Strict UltraData-SFT-2605 clean builder (bidirectional eval screening).

Same filter as ops/sft/_build_ultradata_if_subset.py (2-turn, non-empty,
prompt-dedup, answer <= 8,000 chars, answer <= 2,048 tokens, prompt+answer+EOS
<= 4,096 tokens, token-level degeneration check), but the eval screen now uses
BOTH directions of the char-8-gram containment test and the full eval prompt
set used by the 2026-12-30 unused-data audit:

  * 610-v3en board (core minus agent + tool_125 + supp_200 non-domain with the
    6 replaced translation items removed + general140_v25 + translation_en_replace6)
  * CMMLU-11,582, IFEval-541, GSM8K-1,319, ASDiv-500, DeepMind-500
  * BFCL-v3-simple-400 question text
  * WMT23-200 prompt + source (200 rows; 100 per direction)

Why stricter: eval-in-train rows (e.g., "What is the chemical symbol for gold?"
wrapped in an IF prompt, or a CMMLU question wrapped in a Chinese instruction)
do not get caught by the old train->eval containment check.  See
docs/data/ultradata-sft-2605-unused-20261230.md.

Deliberately does NOT download anything.  Point --raw at a local shard and
--wmt23 at a local copy of 002's /root/autodl-tmp/eval/wmt23/base.jsonl.
"""
from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
import pathlib
import re
import sys
import time

from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
NGRAM = 8


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def shingles(s: str, n: int = NGRAM) -> set[str]:
    t = re.sub(r"\s+", "", str(s))
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def load_bfcl_prompts(path: pathlib.Path) -> list[str]:
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        q = r.get("question") or ""
        try:
            msgs = ast.literal_eval(q)
            body = "\n".join(str(m.get("content", "")) for m in msgs if isinstance(m, dict))
        except Exception:
            body = str(q)
        if body.strip():
            out.append(body)
    return out


def load_eval_prompts(root: pathlib.Path, wmt23: pathlib.Path | None) -> list[tuple[str, str]]:
    """Exact prompt set used by the 2026-12-30 audit (15,852 prompts)."""
    prompts: list[tuple[str, str]] = []

    def add(name: str, q) -> None:
        if q is not None and str(q).strip():
            prompts.append((name, str(q)))

    core = json.loads((root / "docs/bench/bench300-v3-1123.json").read_text(encoding="utf-8"))
    for it in core:
        if it.get("dim") != "agent":
            add("610v3en", it.get("q"))
    for rel in ("dist/20261122/bench/tool_125.json",
                "docs/_archive-610-20261123/dist/20261122/bench/tool_125.json"):
        p = root / rel
        if p.exists():
            for it in json.loads(p.read_text(encoding="utf-8")):
                add("610v3en", it.get("q"))
            break
    repl = [json.loads(l) for l in (root / "docs/bench/translation_en_replace6.jsonl")
            .read_text(encoding="utf-8").splitlines() if l.strip()]
    repl_ids = {it.get("id") for it in repl}
    for rel in ("dist/20261122/bench/supp_200.json",
                "docs/_archive-610-20261123/dist/20261122/bench/supp_200.json"):
        p = root / rel
        if p.exists():
            for it in json.loads(p.read_text(encoding="utf-8")):
                if it.get("dim") == "domain":
                    continue
                if it.get("id") in repl_ids:
                    continue
                add("610v3en", it.get("q"))
            break
    for line in (root / "docs/bench/general140_v25.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            add("610v3en", json.loads(line).get("q"))
    for it in repl:
        add("610v3en", it.get("q"))

    simple = [
        ("docs/bench/external_full/ifeval_541.jsonl", "prompt", "ifeval541"),
        ("docs/bench/external_full/cmmlu_11582.jsonl", "q", "cmmlu11582"),
        ("docs/bench/external_full/gsm8k_1319.jsonl", "question", "gsm8k1319"),
        ("docs/bench/external_full/asdiv_500.jsonl", "q", "asdiv500"),
        ("docs/bench/external_full/deepmind_arith_500.jsonl", "q", "deepmind500"),
    ]
    for rel, field, name in simple:
        p = root / rel
        if not p.exists():
            print(f"[eval] missing {rel}", file=sys.stderr)
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            q = r.get(field) or ""
            q = re.sub(r"^问：", "", q)
            q = re.sub(r"\n答：$", "", q)
            add(name, q)

    for q in load_bfcl_prompts(root / ".cache/external_mbpp_bfcl/data/BFCL_v3_simple.json"):
        add("bfcl400", q)

    if wmt23 is not None and wmt23.exists():
        for line in wmt23.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            add("wmt23_prompt", r.get("prompt"))
            add("wmt23_source", r.get("source"))
    else:
        print("[eval] WMT23 jsonl not supplied/missing; WMT23 not screened", file=sys.stderr)
    return prompts


class Index:
    def __init__(self, items: list[tuple[str, str]]):
        self.names: list[str] = []
        self.lens: list[int] = []
        self.exact: dict[str, list[str]] = collections.defaultdict(list)
        self.inv: dict[str, list[int]] = collections.defaultdict(list)
        for name, text in items:
            self.exact[norm(text)].append(name)
            body = re.sub(r"\s+", "", text)
            if len(body) < 24:
                continue
            sh = shingles(text)
            if not sh:
                continue
            idx = len(self.names)
            self.names.append(name)
            self.lens.append(len(sh))
            for s in sh:
                self.inv[s].append(idx)

    def match(self, text: str, threshold: float = 0.90, max_chars: int = 20_000):
        """Return ('exact', [names]) or ('near', [name, score, direction])."""
        if len(text) > max_chars:
            return None
        nq = norm(text)
        if nq and nq in self.exact:
            return "exact", sorted(set(self.exact[nq]))
        body = re.sub(r"\s+", "", text)
        if len(body) < 24:
            return None
        sh = shingles(text)
        if not sh:
            return None
        cnt = collections.Counter()
        for s in sh:
            for j in self.inv.get(s, ()):
                cnt[j] += 1
        if not cnt:
            return None
        # Score ALL candidates, not only the top-5 by shingle count.  A long IF
        # prompt can share many generic instruction shingles with IFEval prompts,
        # pushing the true high-containment match (e.g., the 24-shingle 610 gold
        # question) below the top-5 count cutoff; the old top-5 shortcut then
        # silently reported 0 hits for those rows.  All-candidate scoring is
        # deterministic (no set/hash-order tie dependence) and is the strict
        # audit used for these clean files.
        best = None
        for j, c in cnt.items():
            cont_t = c / len(sh)
            cont_e = c / self.lens[j]
            m = max(cont_t, cont_e)
            if m >= threshold and (best is None or m > best[0]):
                best = (m, self.names[j], "train_in_eval" if cont_t >= cont_e else "eval_in_train")
        if best is not None:
            return "near", [best[1], round(best[0], 3), best[2]]
        return None


def longest_run(ids: list[int]) -> int:
    best = cur = 1
    for i in range(1, len(ids)):
        if ids[i] == ids[i - 1]:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best if ids else 0


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="raw JSONL shard")
    ap.add_argument("--out", required=True, help="clean JSONL")
    ap.add_argument("--stats", required=True, help="clean stats JSON")
    ap.add_argument("--tag", required=True, help="row tag")
    ap.add_argument("--tok", default=str(ROOT / "tokenizer65k/tokenizer.json"))
    ap.add_argument("--wmt23", default="", help="local copy of /root/autodl-tmp/eval/wmt23/base.jsonl")
    ap.add_argument("--max-total-tokens", type=int, default=4096)
    ap.add_argument("--max-answer-tokens", type=int, default=2048)
    ap.add_argument("--max-answer-chars", type=int, default=8000)
    ap.add_argument("--min-unique-token-ratio", type=float, default=0.15)
    ap.add_argument("--min-unique-len", type=int, default=50)
    ap.add_argument("--max-token-run", type=int, default=15)
    ap.add_argument("--near-threshold", type=float, default=0.90)
    a = ap.parse_args()

    raw_p = pathlib.Path(a.raw)
    if not raw_p.is_absolute():
        raw_p = ROOT / raw_p
    out_p = pathlib.Path(a.out)
    if not out_p.is_absolute():
        out_p = ROOT / out_p
    stats_p = pathlib.Path(a.stats)
    if not stats_p.is_absolute():
        stats_p = ROOT / stats_p
    out_p.parent.mkdir(parents=True, exist_ok=True)
    stats_p.parent.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(a.tok)
    wmt = pathlib.Path(a.wmt23) if a.wmt23 else None
    eval_items = load_eval_prompts(ROOT, wmt)
    index = Index(eval_items)
    print(f"eval prompts={len(eval_items)} indexed={len(index.names)}", flush=True)

    rows = []
    with raw_p.open("rb") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line.decode("utf-8")))

    t0 = time.time()
    seen: set[str] = set()
    keep: list[dict] = []
    drops = collections.Counter()
    exact_hits = near_hits = 0
    hits_by_name = collections.Counter()
    overlap_examples: list[dict] = []
    huge_examples: list[dict] = []

    for r in rows:
        ms = r.get("messages") or []
        if len(ms) != 2 or [m.get("role") for m in ms] != ["user", "assistant"]:
            drops["turn"] += 1
            continue
        u = str(ms[0].get("content", ""))
        ans = str(ms[1].get("content", ""))
        if not u.strip() or not ans.strip():
            drops["empty"] += 1
            continue
        k = norm(u)
        if k in seen:
            drops["dup_prompt"] += 1
            continue
        seen.add(k)

        # count eval hits on all raw rows (for audit), then drop at the same
        # pipeline stage as the legacy builder
        hit = index.match(u, threshold=a.near_threshold)
        if hit is not None:
            if hit[0] == "exact":
                exact_hits += 1
            else:
                near_hits += 1
            nm = hit[1] if isinstance(hit[1], str) else ",".join(str(x) for x in hit[1][:1])
            hits_by_name[f"prompt:{nm}"] += 1
            if len(overlap_examples) < 8:
                overlap_examples.append({"kind": hit[0], "hit": hit[1],
                                         "uid": r.get("uid"), "prompt": u[:180]})

        if len(ans) > a.max_answer_chars:
            drops["answer_chars"] += 1
            if len(huge_examples) < 3:
                huge_examples.append({"uid": r.get("uid"), "chars": len(ans), "prompt": u[:120]})
            continue
        ids = tok.encode(ans).ids
        n = len(ids)
        if n == 0:
            drops["empty"] += 1
            continue
        ratio = len(set(ids)) / n
        run = longest_run(ids)
        if (n >= a.min_unique_len and ratio < a.min_unique_token_ratio) or run > a.max_token_run:
            drops["degenerate"] += 1
            continue
        pids = tok.encode(u).ids
        if n > a.max_answer_tokens:
            drops["answer_tokens"] += 1
            continue
        if len(pids) + n + 1 > a.max_total_tokens:
            drops["total_tokens"] += 1
            continue
        if hit is not None:
            drops["eval_overlap"] += 1
            continue
        keep.append({
            "prompt": u,
            "answer": ans,
            "tag": a.tag,
            "uid": r.get("uid"),
            "source": r.get("source"),
            "domain": r.get("domain"),
            "think_type": r.get("think_type"),
            "source_shard": raw_p.name,
            "source_dataset": "openbmb/UltraData-SFT-2605",
            "prompt_tokens": len(pids),
            "answer_tokens": n,
        })

    out_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in keep) + "\n",
                     encoding="utf-8")
    ans_toks = [x["answer_tokens"] for x in keep]
    total_toks = [x["prompt_tokens"] + x["answer_tokens"] + 1 for x in keep]

    def qs(v, ps=(0.5, 0.9, 0.99)):
        if not v:
            return {}
        s = sorted(v)
        return {f"p{int(p * 100)}": s[min(len(s) - 1, int(len(s) * p))] for p in ps}

    stats = {
        "date": time.strftime("%Y-%m-%d"),
        "raw": str(raw_p.relative_to(ROOT)) if raw_p.is_relative_to(ROOT) else str(raw_p),
        "raw_sha256": sha(raw_p),
        "out": str(out_p.relative_to(ROOT)) if out_p.is_relative_to(ROOT) else str(out_p),
        "out_sha256": sha(out_p),
        "tag": a.tag,
        "raw_rows": len(rows),
        "kept_rows": len(keep),
        "drops": dict(drops),
        "thresholds": {k: getattr(a, k) for k in (
            "max_total_tokens", "max_answer_tokens", "max_answer_chars",
            "min_unique_token_ratio", "min_unique_len", "max_token_run", "near_threshold")},
        "eval_screen": {
            "enabled": True,
            "bidirectional": True,
            "eval_prompts": len(eval_items),
            "eval_indexed": len(index.names),
            "wmt23": str(wmt) if wmt else None,
            "prompt_exact_rows": exact_hits,
            "prompt_near_rows": near_hits,
            "hits_by_name": dict(hits_by_name),
            "overlap_examples": overlap_examples,
        },
        "huge_examples": huge_examples,
        "prompt_tokens": qs([x["prompt_tokens"] for x in keep]),
        "answer_tokens": qs(ans_toks),
        "total_tokens": qs(total_toks),
        "total_tokens_sum": sum(total_toks),
        "answer_tokens_sum": sum(ans_toks),
        "cjk_prompts": sum(1 for x in keep if re.search(r"[\u4e00-\u9fff]", x["prompt"])),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    stats_p.write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("raw_rows", "kept_rows", "drops", "total_tokens_sum",
                                            "answer_tokens_sum", "out_sha256")}, ensure_ascii=False))
    print(json.dumps({"eval_exact": exact_hits, "eval_near": near_hits,
                      "hits_by_name": dict(hits_by_name)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
