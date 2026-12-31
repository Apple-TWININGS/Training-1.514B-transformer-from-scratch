#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the V42b GSM-heavy OMI domain (2026-12-30).

Recipe B from the OMI analysis:
  * all `augmented_gsm8k` rows (138,547)          GSM-style
  * all `math` rows (14,704)                      math, short
  * shortest `augmented_math` rows to fill 200k   (46,749)
  * NO OMI `gsm8k` rows (they duplicate GSM8K EN)
  * plus official GSM8K EN train (7,473) + CN train (1,500)
OMI answers are generated_solution + "\n#### " + expected_answer, matching the
GSM8K `####` extraction.  Prompts use our 问：...\n答： completion format.
"""
from __future__ import annotations

import collections
import glob
import json
import pathlib
import re

import pyarrow.parquet as pq
from tokenizers import Tokenizer

B = pathlib.Path("/root/autodl-tmp/quality_new_experts")
OUT = B / "v42b" / "v42b_omi_gsm_domain.jsonl"
SUMMARY = B / "v42b" / "v42b_omi_gsm_domain_summary.json"
TOK = pathlib.Path("/root/autodl-tmp/tokenizer65k/tokenizer.json")
BENCH = pathlib.Path("/root/repo/docs/bench/bench300-v3-1123.json")


def clean(s: str) -> str:
    return (str(s).replace("\u0085", "\n").replace("\u2028", "\n").replace("\u2029", "\n")
            .replace("\x0b", "\n").replace("\x0c", "\n")
            .replace("\x1c", "\n").replace("\x1d", "\n").replace("\x1e", "\n"))


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def wrap_q(q: str) -> str:
    q = clean(q).strip()
    if q.startswith("问："):
        return q + ("" if q.endswith("答：") else "\n答：")
    return "问：" + q + "\n答："


def main() -> int:
    shards = sorted(glob.glob(str(B / "v42b/omi/data/train_1M-*.parquet")))
    print("shards", len(shards), flush=True)
    by_src = collections.defaultdict(list)
    seen_exact = set()
    for p in shards:
        t = pq.read_table(p, columns=["problem", "generated_solution", "expected_answer", "problem_source"])
        for q, sol, ans, src in zip(t["problem"].to_pylist(), t["generated_solution"].to_pylist(),
                                    t["expected_answer"].to_pylist(), t["problem_source"].to_pylist()):
            q, sol, ans = clean(q or "").strip(), clean(sol or "").strip(), clean(ans or "").strip()
            if not (q and sol and ans):
                continue
            k = (norm(q), sol)
            if k in seen_exact:
                continue
            seen_exact.add(k)
            by_src[src].append((q, sol, ans))
        print("  loaded", p[-30:], "total kept", sum(len(v) for v in by_src.values()), flush=True)

    rows = []
    counts = collections.Counter()

    def add(q, sol, ans, tag, bucket):
        rows.append({"prompt": wrap_q(q), "answer": sol + "\n#### " + ans,
                     "tag": tag, "source_bucket": bucket})
        counts[tag] += 1

    for q, sol, ans in by_src["augmented_gsm8k"]:
        add(q, sol, ans, "omi_augmented_gsm8k", "omi")
    for q, sol, ans in by_src["math"]:
        add(q, sol, ans, "omi_math", "omi")
    n_math = len(rows)
    need = max(0, 200000 - n_math)
    aug = sorted(by_src["augmented_math"], key=lambda x: len(x[1]))
    for q, sol, ans in aug[:need]:
        add(q, sol, ans, "omi_augmented_math", "omi")
    print("OMI rows", len(rows), "counts", dict(counts), flush=True)

    # official GSM8K EN / CN train (gold already contains ####)
    gsm_counts = {}
    for name, path in (("gsm8k_en_train", B / "reasoning/gsm8k_en_train.gated.jsonl"),
                       ("gsm8k_cn_train", B / "reasoning/gsm8k_cn_train.gated.jsonl")):
        n0 = len(rows)
        for line in path.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            q, a = clean(r.get("prompt", "")).strip(), clean(r.get("answer", "")).strip()
            if q and a:
                rows.append({"prompt": wrap_q(q), "answer": a, "tag": name, "source_bucket": "gsm8k"})
                counts[name] += 1
        gsm_counts[name] = len(rows) - n0
    print("total rows", len(rows), "counts", dict(counts), flush=True)

    # token stats with the project's 65k tokenizer
    tok = Tokenizer.from_file(str(TOK))
    ans_tok, tot_tok = 0, 0
    for r in rows:
        a = len(tok.encode(r["answer"]).ids)
        ans_tok += a
        tot_tok += a + len(tok.encode(r["prompt"]).ids)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    st = {"out": str(OUT), "rows": len(rows), "counts": dict(counts),
          "answer_tokens": ans_tok, "total_tokens": tot_tok,
          "answer_tokens_per_row": round(ans_tok / max(1, len(rows)), 1),
          "note": "Recipe B: all aug_gsm8k + all math + shortest aug_math to 200k OMI; no OMI gsm8k; + official GSM8K EN/CN"}
    SUMMARY.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(st, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
