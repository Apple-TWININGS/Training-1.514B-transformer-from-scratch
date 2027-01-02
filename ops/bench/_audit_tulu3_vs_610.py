#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Audit (and optionally filter) the Tülu-3 SFT reconstruction against 610-v3en.

The Tülu mix is built from a public instruction mixture and has no built-in
benchmark decontamination.  For a precise primary-board number we must know
whether any 610-v3en question (or its reference answer) is present in the SFT
rows.  This script screens prompt side (eval question in the training prompt)
and answer side (long reference `want` in the training answer), using:

  * normalized exact substring (whitespace collapsed, case-folded), and
  * char-8-gram containment >= 0.90, evaluated as
        |eval_shingles & train_shingles| / |eval_shingles|   (eval_in_train)

Short questions (<24 non-space chars) can only be caught by normalized exact,
which is the same limitation as the 2026-12-30 UltraData audit.

Usage:
  # audit only
  python ops/bench/_audit_tulu3_vs_610.py \
      --mix .cache/puro2b/mix/mix.jsonl \
      --out .cache/puro2b/mix/contam_610v3en.json
  # audit + write a filtered mix (hit rows dropped) and refreshed manifest
  python ops/bench/_audit_tulu3_vs_610.py --mix ... --filter-out ...
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
NGRAM = 8
THRESHOLD = 0.90


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def shingles(s: str, n: int = NGRAM) -> set[str]:
    t = re.sub(r"\s+", "", str(s))
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def load_610(root: pathlib.Path, version: str = "v3en") -> list[dict]:
    """Load benchmark items; returns [{key, dim, q, want}]."""
    from importlib import util as _util  # noqa: PLC0415
    spec = _util.spec_from_file_location("_board610_score_mod", root / "ops/eval/_board610_score.py")
    mod = _util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    bench = mod.load_bench(root, version)
    out = []
    for (suite, qid), it in sorted(bench.items()):
        out.append({"key": f"{suite}:{qid}", "suite": suite, "id": qid,
                    "dim": it.get("dim"), "q": it.get("q") or "", "want": it.get("want") or ""})
    return out


def load_gsm100(root: pathlib.Path) -> list[dict]:
    out = []
    p = root / "docs/bench/external_small/gsm8k_100.jsonl"
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out.append({"key": f"gsm8k100:{r.get('id')}", "suite": "gsm8k100",
                        "id": r.get("id"), "dim": "math",
                        "q": r.get("question") or r.get("q") or "",
                        "want": r.get("answer") or r.get("want") or ""})
    return out


class EvalIndex:
    def __init__(self, items: list[dict], field: str, short_via_qa: bool = False,
                 exact_min_norm: int = 12, exact_min_norm_answer: int = 24):
        self.items = items
        self.field = field
        self.short_via_qa = short_via_qa
        self.names: list[str] = []
        self.lens: list[int] = []
        self.inv: dict[str, list[int]] = collections.defaultdict(list)
        self.exact: dict[str, list[str]] = collections.defaultdict(list)
        self.exact_short: dict[str, list[str]] = collections.defaultdict(list)
        for it in items:
            text = it.get(field) or ""
            if not text.strip():
                continue
            nk = norm(text)
            if short_via_qa:
                # Question side: long keys can be substring-matched anywhere;
                # short keys are only matched in the 问：…\n答： slot, otherwise
                # "2" / "Au" would match almost every row.
                if len(nk) >= exact_min_norm:
                    self.exact[nk].append(it["key"])
                else:
                    self.exact_short[nk].append(it["key"])
            else:
                # Answer side: only long reference answers are screened, as in
                # the 2026-12-30 UltraData audit; short wants (Au, 2, 鱼) are
                # not meaningful answer-side exact matches.
                if len(nk) >= exact_min_norm_answer:
                    self.exact[nk].append(it["key"])
            body = re.sub(r"\s+", "", text)
            if len(body) < 24:
                continue
            sh = shingles(text)
            if not sh:
                continue
            idx = len(self.names)
            self.names.append(it["key"])
            self.lens.append(len(sh))
            for s in sh:
                self.inv[s].append(idx)

    def match(self, text: str):
        """Return list of (key, kind, score, mode) matches in `text`."""
        hits = []
        if not text:
            return hits
        nt = norm(text)
        for k, names in self.exact.items():
            if k and k in nt:
                for name in names:
                    hits.append((name, "exact", 1.0, "eval_in_train"))
        if self.short_via_qa:
            for k, names in self.exact_short.items():
                if k and f"问：{k}\n答：" in nt:
                    for name in names:
                        hits.append((name, "exact_short", 1.0, "eval_in_train"))
        body = re.sub(r"\s+", "", text)
        if len(body) < 24:
            return hits
        sh = shingles(text)
        if not sh:
            return hits
        cnt = collections.Counter()
        for s in sh:
            for j in self.inv.get(s, ()):
                cnt[j] += 1
        for j, c in cnt.items():
            cont = c / max(1, self.lens[j])
            if cont >= THRESHOLD:
                hits.append((self.names[j], "near", round(cont, 3), "eval_in_train"))
        return hits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--filter-out", default="", help="write filtered JSONL here")
    ap.add_argument("--manifest-out", default="")
    ap.add_argument("--bench-version", default="v3en")
    ap.add_argument("--no-gsm", action="store_true")
    a = ap.parse_args()

    items = load_610(ROOT, a.bench_version)
    if not a.no_gsm:
        items += load_gsm100(ROOT)
    by_key = {it["key"]: it for it in items}
    idx_q = EvalIndex(items, "q", short_via_qa=True)
    idx_want = EvalIndex(items, "want", short_via_qa=False)
    print(f"eval items: {len(items)} | q shingle-indexed: {len(idx_q.names)} | want indexed: {len(idx_want.names)}", flush=True)

    hit_rows: dict[int, list[dict]] = collections.defaultdict(list)
    n = 0
    cat_rows_total = collections.Counter()
    conv_ids = set()
    with open(a.mix, encoding="utf-8") as f:
        for lineno, line in enumerate(f):
            if not line.strip():
                continue
            n += 1
            r = json.loads(line)
            conv_ids.add(r.get("conv_id"))
            cat_rows_total[r.get("tag") or r.get("category") or "?"] += 1
            hq = idx_q.match(r.get("prompt") or "")
            ha = idx_want.match(r.get("answer") or "")
            for key, kind, score, mode in hq:
                hit_rows[lineno].append({"side": "prompt", "key": key, "kind": kind, "score": score,
                                         "mode": mode, "dim": by_key.get(key, {}).get("dim"),
                                         "q": (by_key.get(key, {}).get("q") or "")[:160]})
            for key, kind, score, mode in ha:
                hit_rows[lineno].append({"side": "answer", "key": key, "kind": kind, "score": score,
                                         "mode": mode, "dim": by_key.get(key, {}).get("dim"),
                                         "q": (by_key.get(key, {}).get("q") or "")[:160]})
            if n % 10000 == 0:
                print(f"  scanned {n:,} rows, hit rows {len(hit_rows):,}", flush=True)

    # aggregate
    by_dim = collections.Counter()
    by_bench_dim = collections.Counter()
    by_side = collections.Counter()
    by_kind = collections.Counter()
    unique_eval = collections.defaultdict(set)
    for lineno, hs in hit_rows.items():
        for h in hs:
            suite = h["key"].split(":")[0]
            by_side[h["side"]] += 1
            by_kind[h["kind"]] += 1
            if suite in ("v3", "tool", "supp"):
                by_bench_dim[h["dim"]] += 1
            unique_eval[(h["key"], h["side"])].add(lineno)
    print(f"rows={n:,} convs={len(conv_ids):,} hit_rows={len(hit_rows):,} "
          f"unique(eval_key,side)={len(unique_eval)} by_side={dict(by_side)} by_kind={dict(by_kind)}", flush=True)
    print("610-v3en dims (hit instances):", dict(sorted(by_bench_dim.items())), flush=True)

    report = {
        "mix": str(a.mix), "bench_version": a.bench_version, "n_rows": n,
        "n_convs": len(conv_ids), "rows_by_category": dict(cat_rows_total),
        "n_hit_rows": len(hit_rows),
        "n_unique_eval_side": len(unique_eval),
        "by_side": dict(by_side), "by_kind": dict(by_kind),
        "by_dim_610": dict(sorted(by_bench_dim.items())),
        "hits": [{"row": i, **h} for i, hs in sorted(hit_rows.items()) for h in hs][:5000],
    }
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        print("wrote", a.out, flush=True)

    if a.filter_out:
        # Drop only rows that carry a hit; every affected multi-turn row is
        # screened independently because its prompt repeats the transcript.
        dropped = set(hit_rows)
        kept_tokens = 0
        kept_prompt = 0
        kept_rows = 0
        kept_convs = set()
        cat_rows = collections.Counter()
        cat_tokens = collections.Counter()
        with open(a.mix, encoding="utf-8") as fi, open(a.filter_out, "w", encoding="utf-8") as fo:
            for lineno, line in enumerate(fi):
                if lineno in dropped or not line.strip():
                    continue
                r = json.loads(line)
                fo.write(line if line.endswith("\n") else line + "\n")
                kept_rows += 1
                kept_convs.add(r.get("conv_id"))
                na = int(r.get("n_answer") or 0)
                np_ = int(r.get("n_prompt") or 0)
                kept_tokens += na
                kept_prompt += np_
                cat = r.get("tag") or r.get("category") or "?"
                cat_rows[cat] += 1
                cat_tokens[cat] += na
        manifest = {
            "date": "2027-01-02",
            "source_mix": str(a.mix),
            "contamination_filter": f"dropped {len(dropped)} rows matched against 610-{a.bench_version} (+GSM8K-100) exact/8-gram>=0.90",
            "rows_dropped": len(dropped),
            "selected_conversations": len(kept_convs),
            "rows": kept_rows,
            "answer_tokens": kept_tokens,
            "prompt_tokens": kept_prompt,
            "total_positions_plus_eos": kept_tokens + kept_prompt + kept_rows,
            "answer_share_by_category": {c: cat_tokens[c] / max(1, kept_tokens) for c in cat_tokens},
            "rows_by_category": dict(cat_rows),
            "answer_tokens_by_category": dict(cat_tokens),
        }
        manifest["steps_one_epoch"] = (manifest["total_positions_plus_eos"] + 4096) // 4097
        print("filtered:", json.dumps({k: manifest[k] for k in
              ("rows_dropped", "selected_conversations", "rows", "answer_tokens", "prompt_tokens",
               "total_positions_plus_eos", "steps_one_epoch", "answer_share_by_category")}, ensure_ascii=False), flush=True)
        if a.manifest_out:
            pathlib.Path(a.manifest_out).write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
            print("wrote", a.manifest_out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
