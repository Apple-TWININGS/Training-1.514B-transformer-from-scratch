#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the V42 GSM8K/word-problem domain: unique GSM8K train + Math think.

GSM8K EN/CN train and UltraData Math think are deduplicated by wrapped prompt;
prompts are put in the same 问：... 答： completion format used by the GSM8K
evaluator.  The final 4000-step mix is built by _build_v33_mix.py (28% replay,
eval screening).
"""
from __future__ import annotations

import collections
import json
import pathlib
import re
import sys

G = pathlib.Path("/root/autodl-tmp/quality_new_experts")
U = pathlib.Path("/root/autodl-tmp/ultradata_sft2605")


def clean(s: str) -> str:
    return (s.replace("\u0085", "\n").replace("\u2028", "\n").replace("\u2029", "\n")
            .replace("\x0b", "\n").replace("\x0c", "\n")
            .replace("\x1c", "\n").replace("\x1d", "\n").replace("\x1e", "\n"))


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def wrap_q(q: str) -> str:
    q = clean(str(q)).strip()
    if q.startswith("问："):
        return q + ("" if q.endswith("答：") else "\n答：")
    return "问：" + q + "\n答："


def main() -> int:
    sources = [
        ("gsm8k_en_train", G / "reasoning/gsm8k_en_train.gated.jsonl"),
        ("gsm8k_cn_train", G / "reasoning/gsm8k_cn_train.gated.jsonl"),
        ("ultradata_math_think", U / "ultradata_math_think_clean.jsonl"),
    ]
    seen = set()
    rows = []
    drops = collections.Counter()
    per = collections.Counter()
    for name, path in sources:
        if not path.is_file():
            raise SystemExit(f"missing {path}")
        n0 = len(rows)
        for line in path.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            q = clean(str(r.get("prompt", "")))
            a = clean(str(r.get("answer", "")))
            if not q.strip() or not a.strip():
                drops["empty"] += 1
                continue
            if "印尼" in q or "印尼" in a:
                drops["indonesian"] += 1
                continue
            q = wrap_q(q)
            k = norm(q)
            if k in seen:
                drops["dup_prompt"] += 1
                continue
            seen.add(k)
            rows.append({"prompt": q, "answer": a, "tag": name,
                         "source_bucket": name, "uid": r.get("uid", "")})
        per[name] = len(rows) - n0
    out = G / "v42/v42_gsm_domain.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    st = {"out": str(out), "rows": len(rows), "per_source": dict(per), "drops": dict(drops)}
    (G / "v42/v42_gsm_domain_summary.json").write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(st, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
