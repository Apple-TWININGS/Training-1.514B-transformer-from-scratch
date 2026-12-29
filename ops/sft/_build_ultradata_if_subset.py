#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the filtered UltraData-SFT-2605 IF (no_think) pilot subset.

Input : one official shard downloaded from
        openbmb/UltraData-SFT-2605 (gated auto, Apache-2.0)
        data/no_think/IF/IF_no_think_part-01-of-20.jsonl
Output: JSONL rows in the project's SFT schema (``prompt`` / ``answer`` +
        provenance), plus a JSON stats file.  Everything is deterministic.

Filters (all thresholds are CLI flags):
  * exactly a user turn + an assistant turn, both non-empty;
  * dedupe by whitespace/case-normalized prompt (keep first);
  * answer <= 8000 chars (drops runaway answers; one raw row is 5 MB);
  * answer <= 2048 tokens and prompt+answer+EOS <= 4096 tokens under our
    65k tokenizer (the model context is 4096);
  * token-level degeneration: unique-token ratio >= 0.15 for answers with at
    least 50 tokens, and no run of >= 16 identical consecutive answer tokens;
  * optional screening against our evaluation prompts: normalized exact match
    and char 8-gram containment >= 0.90 (both directions are not needed: a
    train prompt is flagged when >= 90% of its 8-grams occur in an eval prompt).

The script never downloads anything; point ``--raw`` at the shard.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import re
import sys
import time

from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def shingles(s: str, n: int = 8) -> set[str]:
    t = re.sub(r"\s+", "", str(s))
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def load_eval_prompts(root: pathlib.Path) -> list[tuple[str, str]]:
    """Evaluation prompts available in the repo (v3 board + external panels)."""
    ev: list[tuple[str, str]] = []

    def add(name: str, q) -> None:
        if q:
            ev.append((name, str(q)))

    core = root / "docs/bench/bench300-v3-1123.json"
    if core.exists():
        for it in json.loads(core.read_text(encoding="utf-8")):
            if it.get("dim") != "agent":
                add("610core", it.get("q"))
    for fn in ("docs/_archive-610-20261123/dist/20261122/bench/tool_125.json",
               "docs/_archive-610-20261123/dist/20261122/bench/supp_200.json"):
        p = root / fn
        if p.exists():
            for it in json.loads(p.read_text(encoding="utf-8")):
                if "supp_200" in fn and it.get("dim") == "domain":
                    continue
                add("610core", it.get("q"))
    simple = [
        ("docs/bench/general140_v25.jsonl", "q", "610gen"),
        ("docs/bench/external_full/ifeval_541.jsonl", "prompt", "ifeval541"),
        ("docs/bench/external_full/cmmlu_11582.jsonl", "q", "cmmlu"),
        ("docs/bench/external_full/gsm8k_1319.jsonl", "question", "gsm8k"),
        ("docs/bench/external_full/asdiv_500.jsonl", "q", "asdiv"),
        ("docs/bench/external_full/deepmind_arith_500.jsonl", "q", "deepmind"),
    ]
    for fn, field, name in simple:
        p = root / fn
        if not p.exists():
            print(f"[eval-screen] missing {fn}; skipped", file=sys.stderr)
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                q = r.get(field) or ""
                # deepmind/asdiv prompts may carry a Chinese "问：...答：" wrapper
                q = re.sub(r"^问：", "", q)
                q = re.sub(r"\n答：$", "", q)
                add(name, q)
    return ev


def build_eval_index(eval_items: list[tuple[str, str]]):
    exact = collections.defaultdict(set)
    inv = collections.defaultdict(list)
    for i, (name, q) in enumerate(eval_items):
        exact[norm(q)].add(name)
        if len(re.sub(r"\s+", "", q)) >= 24:
            for sh in shingles(q):
                inv[sh].append(i)
    return exact, inv


def eval_hit(q: str, exact: dict, inv: dict, eval_items, min_len: int = 24,
             threshold: float = 0.90):
    """Return (kind, detail) if prompt q exactly/nearly matches an eval prompt."""
    nq = norm(q)
    if nq in exact:
        return "exact", sorted(exact[nq])
    if len(re.sub(r"\s+", "", q)) < min_len:
        return None
    s = shingles(q)
    if not s:
        return None
    cnt = collections.Counter()
    for sh in s:
        for j in inv.get(sh, ()):
            cnt[j] += 1
    if not cnt:
        return None
    j, c = cnt.most_common(1)[0]
    cont = c / len(s)
    if cont >= threshold:
        return "near", [eval_items[j][0], round(cont, 3)]
    return None


def longest_repeat_run(ids: list[int]) -> int:
    best = cur = 1
    for i in range(1, len(ids)):
        if ids[i] == ids[i - 1]:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best if ids else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=".cache/ultradata_sft2605/raw/IF_no_think_part-01-of-20.jsonl")
    ap.add_argument("--out", default=".cache/ultradata_sft2605/ultradata_if_no_think_clean.jsonl")
    ap.add_argument("--stats", default=".cache/ultradata_sft2605/ultradata_if_no_think_clean_stats.json")
    ap.add_argument("--tok", default=str(ROOT / "tokenizer65k/tokenizer.json"))
    ap.add_argument("--max-total-tokens", type=int, default=4096)
    ap.add_argument("--max-answer-tokens", type=int, default=2048)
    ap.add_argument("--max-answer-chars", type=int, default=8000)
    ap.add_argument("--min-unique-token-ratio", type=float, default=0.15)
    ap.add_argument("--min-unique-len", type=int, default=50)
    ap.add_argument("--max-token-run", type=int, default=15)
    ap.add_argument("--near-threshold", type=float, default=0.90)
    ap.add_argument("--tag", default="ultradata_if_no_think", help="row tag written to the cleaned JSONL")
    ap.add_argument("--no-eval-screen", action="store_true")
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
    eval_items = [] if a.no_eval_screen else load_eval_prompts(ROOT)
    exact, inv = build_eval_index(eval_items)
    print(f"eval prompts: {len(eval_items)}", flush=True)

    rows = []
    with raw_p.open("rb") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line.decode("utf-8")))

    t0 = time.time()
    seen: set[str] = set()
    keep: list[dict] = []
    drops = collections.Counter()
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
        run = longest_repeat_run(ids)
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
        if eval_items:
            hit = eval_hit(u, exact, inv, eval_items, threshold=a.near_threshold)
            if hit:
                drops["eval_overlap"] += 1
                if len(overlap_examples) < 5:
                    overlap_examples.append({"kind": hit[0], "hit": hit[1], "prompt": u[:120]})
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
    def sha(p: pathlib.Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    stats = {
        "date": time.strftime("%Y-%m-%d"),
        "raw": str(raw_p.relative_to(ROOT)) if raw_p.is_relative_to(ROOT) else str(raw_p),
        "raw_sha256": sha(raw_p),
        "out": str(out_p.relative_to(ROOT)) if out_p.is_relative_to(ROOT) else str(out_p),
        "out_sha256": sha(out_p),
        "raw_rows": len(rows),
        "kept_rows": len(keep),
        "drops": dict(drops),
        "thresholds": {k: getattr(a, k) for k in (
            "max_total_tokens", "max_answer_tokens", "max_answer_chars",
            "min_unique_token_ratio", "min_unique_len", "max_token_run", "near_threshold")},
        "eval_screen": {
            "enabled": not a.no_eval_screen,
            "eval_prompts": len(eval_items),
            "overlap_examples": overlap_examples,
        },
        "huge_examples": huge_examples,
        "prompt_tokens": qs([x["prompt_tokens"] for x in keep]),
        "answer_tokens": qs(ans_toks),
        "total_tokens": qs(total_toks),
        "total_tokens_sum": sum(total_toks),
        "cjk_prompts": sum(1 for x in keep if re.search(r"[\u4e00-\u9fff]", x["prompt"])),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    stats_p.write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("raw_rows", "kept_rows", "drops", "total_tokens_sum",
                                            "cjk_prompts", "out_sha256")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
