#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the carefully rebuilt V41 mt_en domain (translation + English).

Design (quality-first; no physical repeat):
  * real zh<->en parallel first: V33 1.34M (TowerBlocks-MT + WMT multi-domain)
  * V31 translation.gated: business/contract/tech zh<->en (5.0M 1.0M)
  * V28 English domain: english_syn + vocab/grammar/qa (2.92M; no replay rows)
  * V34 English patch domain: COMET/chrF-filtered English + backtranslation (0.45M)
Total domain ~9.7M.  _build_v33_mix.py adds 28% SFT-10.2 replay and eval-screens;
training is 3300 steps (~13.5M positions, ~1 epoch) from raw base.

Exact-prompt dedup keeps the first occurrence in source priority order:
V33 real > V31 translation > V28 English > V34 English.  Any prompt containing
"印尼" (legacy Indonesian) is dropped; training/eval is English-only now.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys

G = pathlib.Path("/root/autodl-tmp/quality_new_experts")


def clean(s: str) -> str:
    return (s.replace("\u0085", "\n").replace("\u2028", "\n").replace("\u2029", "\n")
            .replace("\x0b", "\n").replace("\x0c", "\n")
            .replace("\x1c", "\n").replace("\x1d", "\n").replace("\x1e", "\n"))


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(G / "v41/v41_mt_en_clean_domain.jsonl"))
    ap.add_argument("--summary", default=str(G / "v41/v41_mt_en_clean_domain_summary.json"))
    a = ap.parse_args()
    sources = [
        ("v33_real", G / "mt_v33/translation_v33.gated.jsonl", None),
        ("v31_translation", G / "english_v31/translation.gated.jsonl", None),
        ("v28_english", G / "reasoning_v28_english_mix.jsonl", "domain_only"),
        ("v34_english", G / "mt_v34/english_patch_v34.gated.jsonl", None),
    ]
    seen = set()
    kept = []
    drop = collections.Counter()
    per_source = collections.Counter()
    for name, path, mode in sources:
        if not path.is_file():
            raise SystemExit(f"missing {path}")
        n0 = len(kept)
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                tag = str(r.get("tag", ""))
                if mode == "domain_only" and tag.startswith("replay_"):
                    drop["replay_row"] += 1
                    continue
                q = clean(str(r.get("prompt", "")))
                ans = clean(str(r.get("answer", "")))
                if not q.strip() or not ans.strip():
                    drop["empty"] += 1
                    continue
                if "印尼" in q or "印尼" in ans or tag == "e_ind_lang":
                    drop["indonesian"] += 1
                    continue
                k = norm(q)
                if k in seen:
                    drop["dup_prompt"] += 1
                    continue
                seen.add(k)
                kept.append({"prompt": q, "answer": ans,
                             "tag": tag or name, "source_bucket": name})
        per_source[name] = len(kept) - n0
        print(f"[{name}] kept {per_source[name]}", flush=True)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n", encoding="utf-8")
    st = {"out": str(out), "rows": len(kept), "per_source": dict(per_source),
          "drops": dict(drop), "source": [s[1].name for s in sources]}
    pathlib.Path(a.summary).write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(st, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
