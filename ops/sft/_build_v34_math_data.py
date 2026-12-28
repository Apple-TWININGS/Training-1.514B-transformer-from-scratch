#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V35 algebra/geometry arm: split Chinese Reasoning v1 into train + holdout.

Source (on 002)
---------------
``/root/autodl-tmp/quality_new_experts/v34_src/chinese-reasoning-v1/chinese_reasoning_v3.jsonl``
10,140 rows, fields ``instruction, response, category, difficulty, id``;
categories: 代数 4,340 / 几何 2,000 / 物理 1,500 / 概率 1,000 / 数列 800 /
逻辑推理 500.

Data-audit finding (2026-12-29)
-------------------------------
The 10,140 rows collapse to **3,154 unique normalized prompts**: 6,986 rows
are exact prompt duplicates (and mostly byte-identical answers too).
几何 has only 176 unique prompts (2,000 rows), 概率 98 (1,000), 逻辑推理
only **4** (500).  A naive row-level 5% holdout would therefore put the very
same questions into train and holdout (logic: 20 holdout rows could only come
from <=4 prompts that remain heavily in train) -> leakage.

Split rule
----------
* Deterministic prompt-group stratified holdout: group rows by
  ``(category, normalized instruction)``; order groups by
  ``(group size, sha256(seed, category, prompt))`` so the 500 rows cover as
  many distinct questions as possible; within the last group only the needed
  rows are held out; ties are broken by ``sha256(seed, row id)``.
* Targets (rows): 代数 215 / 几何 100 / 物理 75 / 概率 50 / 数列 40 / 逻辑推理 20
  = 500 rows (5% of each category).
* **Every touched prompt group is removed from train entirely** (not only the
  held-out rows), so no holdout prompt can appear in train.  Result with the
  default seed: holdout 500 rows / 402 unique prompts; train 9,538 rows /
  2,752 unique prompts (102 duplicate rows of the partially-held-out groups
  are dropped from train; 9,640 - 102 = 9,538).
* Holdout rows keep the source row (``answer`` = full verified solution) and
  add ``gold`` = final answer extracted by ``ops/eval/_eval_chinese_reasoning.py``
  (same function that grades model outputs) and ``prompt_key``.
* Train rows are emitted in the V31 mix style:
  ``{"prompt": instruction, "answer": response, "tag": "math_v34",
  "group": "domain:chinese_reasoning", "skill": category}``.
  Row-level duplicates are kept on purpose: collapsing them would re-weight
  categories by unique-prompt counts (几何 19.7% of rows but only 5.6% of
  unique prompts); ``_build_expert_mix_v23.py --domain math_v34`` therefore
  disables prompt dedupe for this domain.

Outputs
-------
* ``--out-train``   gated train JSONL for the mix builder
  (default ``.../quality_new_experts/reasoning/chinese_reasoning_train_v34.gated.jsonl``)
* ``--out-holdout`` 002 eval holdout
  (default ``/root/autodl-tmp/eval/chinese_reasoning_holdout_v34.jsonl``)
* ``--out-holdout-repo`` repo copy
  (default ``<repo>/docs/bench/chinese_reasoning_holdout_v34.jsonl``)
* ``--out-summary`` split audit summary
  (default ``.../quality_new_experts/reasoning_v35_math_data_summary.json``)

Usage (on 002)
--------------
    /root/miniconda3/bin/python ops/sft/_build_v34_math_data.py

    # smoke / no tokenizer
    python ops/sft/_build_v34_math_data.py --src <tmp>/mini.jsonl \\
        --out-train <tmp>/train.jsonl --out-holdout <tmp>/hold.jsonl \\
        --out-holdout-repo <tmp>/hold_repo.jsonl --out-summary <tmp>/sum.json \\
        --seed 7 --targets-json '{"代数": 2, "几何": 2}'
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import pathlib
import re
import sys

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = pathlib.Path(__file__).resolve().parents[2]
QNE = pathlib.Path("/root/autodl-tmp/quality_new_experts")
DEFAULT_SRC = QNE / "v34_src/chinese-reasoning-v1/chinese_reasoning_v3.jsonl"
DEFAULT_TRAIN = QNE / "reasoning/chinese_reasoning_train_v34.gated.jsonl"
DEFAULT_HOLDOUT = pathlib.Path("/root/autodl-tmp/eval/chinese_reasoning_holdout_v34.jsonl")
DEFAULT_HOLDOUT_REPO = ROOT / "docs/bench/chinese_reasoning_holdout_v34.jsonl"
DEFAULT_SUMMARY = QNE / "reasoning_v35_math_data_summary.json"
DEFAULT_TOK = pathlib.Path("/root/autodl-tmp/tokenizer65k/tokenizer.json")

TAG = "math_v34"
GROUP = "domain:chinese_reasoning"
SEED = 20261229
#: holdout rows per category (5% of each category); sum = 500
HOLDOUT_TARGETS = {"代数": 215, "几何": 100, "物理": 75, "概率": 50, "数列": 40, "逻辑推理": 20}

NON_WORD = re.compile(r"[^0-9a-z\u4e00-\u9fff]+")


def norm_prompt(s: str) -> str:
    return NON_WORD.sub("", str(s or "").lower())


def _sha(*parts) -> str:
    return hashlib.sha256("\x1f".join(str(p) for p in parts).encode("utf-8")).hexdigest()


def _load_eval():
    """Load the holdout evaluator (pure-python part; torch is imported lazily)."""
    p = ROOT / "ops/eval/_eval_chinese_reasoning.py"
    spec = importlib.util.spec_from_file_location("eval_cn_reasoning_v34", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_rows(path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def select_holdout(rows: list[dict], targets: dict | None = None,
                   seed: int = SEED) -> tuple[list[dict], set[tuple[str, str]], dict]:
    """Deterministic prompt-group stratified holdout.

    Returns ``(holdout_rows, touched_keys, per_category_info)`` where
    ``touched_keys`` is the set of ``(category, normalized prompt)`` groups
    that must be removed from train entirely.
    """
    targets = dict(HOLDOUT_TARGETS if targets is None else targets)
    groups: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for r in rows:
        groups[(str(r["category"]), norm_prompt(r["instruction"]))].append(r)
    by_cat: dict[str, list[dict]] = collections.defaultdict(list)
    for (cat, key), grp in groups.items():
        by_cat[cat].append({
            "key": key, "rows": grp, "size": len(grp),
            "order": _sha(seed, cat, key),
        })

    holdout: list[dict] = []
    touched_keys: set[tuple[str, str]] = set()
    info: dict[str, dict] = {}
    for cat, want in targets.items():
        want = int(want)
        if want < 0:
            raise SystemExit(f"negative target for {cat}: {want}")
        cand = sorted(by_cat.get(cat, []), key=lambda g: (g["size"], g["order"]))
        need = want
        touched = 0
        dropped = 0
        for g in cand:
            if need <= 0:
                break
            take = min(need, g["size"])
            chosen = sorted(g["rows"], key=lambda r: _sha(seed, "row", r["id"]))[:take]
            holdout.extend(chosen)
            touched_keys.add((cat, g["key"]))
            touched += 1
            dropped += g["size"] - take
            need -= take
        if need > 0:
            raise SystemExit(f"category {cat}: only {want - need} of {want} holdout rows available")
        info[cat] = {
            "available_rows": sum(g["size"] for g in by_cat.get(cat, [])),
            "available_unique_prompts": len(by_cat.get(cat, [])),
            "holdout_rows": want,
            "holdout_unique_prompts": touched,
            "groups_touched": touched,
            "duplicate_rows_excluded_from_train": dropped,
        }
    return holdout, touched_keys, info


def split_train(rows: list[dict], holdout: list[dict],
                touched_keys: set[tuple[str, str]]) -> list[dict]:
    hold_ids = {r["id"] for r in holdout}
    return [r for r in rows
            if r["id"] not in hold_ids
            and (str(r["category"]), norm_prompt(r["instruction"])) not in touched_keys]


def _tlen(tok, prompt: str, answer: str, seq: int = 4096) -> int:
    if tok is None:
        return 0
    return min(len(tok.encode(str(prompt)).ids) + len(tok.encode(str(answer)).ids) + 1, seq + 1)


def split_stats(rows: list[dict], tok=None, seq: int = 4096) -> dict:
    out: dict[str, dict] = {}
    for r in rows:
        cat = str(r["category"])
        d = out.setdefault(cat, {"rows": 0, "unique_prompts": set(), "tokens": 0})
        d["rows"] += 1
        d["unique_prompts"].add(norm_prompt(r["instruction"]))
        d["tokens"] += _tlen(tok, r["instruction"], r["response"], seq)
    return {c: {"rows": v["rows"], "unique_prompts": len(v["unique_prompts"]),
                "tokens": v["tokens"]} for c, v in out.items()}


def _shingles(n: str, k: int = 8) -> set[str]:
    return {n[i:i + k] for i in range(max(0, len(n) - k + 1))}


def near_duplicate_rows(train: list[dict], holdout_keys: set[tuple[str, str]],
                        near: float = 0.90) -> list[str]:
    """Train rows whose prompt is an 8-gram near-duplicate of a holdout prompt."""
    hold = [(cat, key) for cat, key in holdout_keys]
    hold_sh = [(cat, _shingles(key)) for cat, key in hold if len(key) >= 8]
    bad = []
    for r in train:
        cat = str(r["category"])
        n = norm_prompt(r["instruction"])
        sh = _shingles(n)
        if len(sh) < 8:
            continue
        for hcat, hs in hold_sh:
            if hcat != cat:
                continue
            inter = len(sh & hs)
            if inter and (inter / len(sh) >= near or inter / len(hs) >= near):
                bad.append(str(r["id"]))
                break
    return bad


def _write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--out-train", default=str(DEFAULT_TRAIN))
    ap.add_argument("--out-holdout", default=str(DEFAULT_HOLDOUT))
    ap.add_argument("--out-holdout-repo", default=str(DEFAULT_HOLDOUT_REPO))
    ap.add_argument("--out-summary", default=str(DEFAULT_SUMMARY))
    ap.add_argument("--tok", default=str(DEFAULT_TOK))
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--targets-json", default="",
                    help='holdout rows per category, e.g. {"代数": 215, ...}')
    ap.add_argument("--skip-gold", action="store_true",
                    help="do not compute gold/self-check (debug only)")
    a = ap.parse_args(argv)

    rows = load_rows(a.src)
    for r in rows:
        for k in ("instruction", "response", "category", "difficulty", "id"):
            if k not in r:
                raise SystemExit(f"source row missing {k}: {str(r)[:120]}")
        if not str(r["instruction"]).strip() or not str(r["response"]).strip():
            raise SystemExit(f"empty instruction/response: {r.get('id')}")
    ids = [str(r["id"]) for r in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate ids in source")

    # --targets-json is the COMPLETE per-category holdout map (for smoke/mini runs)
    targets = json.loads(a.targets_json) if a.targets_json else dict(HOLDOUT_TARGETS)
    holdout, touched_keys, info = select_holdout(rows, targets, a.seed)
    train = split_train(rows, holdout, touched_keys)

    # --- leakage guards ---------------------------------------------------
    hold_ids = {r["id"] for r in holdout}
    train_ids = {r["id"] for r in train}
    train_keys = {(str(r["category"]), norm_prompt(r["instruction"])) for r in train}
    id_overlap = hold_ids & train_ids
    key_overlap = train_keys & touched_keys
    if id_overlap:
        raise SystemExit(f"holdout/train id overlap: {len(id_overlap)}")
    if key_overlap:
        raise SystemExit(f"holdout/train prompt overlap: {len(key_overlap)}")
    near_bad = near_duplicate_rows(train, touched_keys)

    # --- gold + self-check ------------------------------------------------
    ev = None if a.skip_gold else _load_eval()
    holdout_out = []
    gold_bad = []
    for r in holdout:
        gold = ev.extract_final_answer(r["response"]) if ev is not None else ""
        if ev is not None:
            ok, _got, why = ev.grade(gold, r["response"])
            if not ok:
                gold_bad.append({"id": r["id"], "gold": gold, "why": why})
        holdout_out.append({
            "id": r["id"],
            "q": r["instruction"],
            "answer": r["response"],
            "category": r["category"],
            "difficulty": r["difficulty"],
            "gold": gold,
            "prompt_key": norm_prompt(r["instruction"]),
        })
    if gold_bad:
        raise SystemExit(f"gold self-check failed for {len(gold_bad)} rows: {gold_bad[:3]}")

    train_out = [{
        "prompt": r["instruction"],
        "answer": r["response"],
        "tag": TAG,
        "group": GROUP,
        "skill": str(r["category"]),
    } for r in train]

    # --- stats ------------------------------------------------------------
    tok = None
    if pathlib.Path(a.tok).is_file():
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.tok)
    stats_train = split_stats(train, tok, a.seq)
    stats_hold = split_stats(holdout, tok, a.seq)
    total_unique = len({(str(r["category"]), norm_prompt(r["instruction"])) for r in rows})

    by_cat = {}
    for cat in targets:
        tr = stats_train.get(cat, {"rows": 0, "unique_prompts": 0, "tokens": 0})
        ho = stats_hold.get(cat, {"rows": 0, "unique_prompts": 0, "tokens": 0})
        by_cat[cat] = {
            "available_rows": info[cat]["available_rows"],
            "available_unique_prompts": info[cat]["available_unique_prompts"],
            "holdout_rows": ho["rows"],
            "holdout_unique_prompts": ho["unique_prompts"],
            "holdout_tokens": ho["tokens"],
            "train_rows": tr["rows"],
            "train_unique_prompts": tr["unique_prompts"],
            "train_tokens": tr["tokens"],
            "duplicate_rows_excluded_from_train": info[cat]["duplicate_rows_excluded_from_train"],
        }

    summary = {
        "kind": "v35_chinese_reasoning_v1_split",
        "src": str(a.src),
        "seed": a.seed,
        "rule": ("prompt-group stratified holdout: group by (category, normalized instruction); "
                 "order groups by (size, sha256(seed,category,prompt)); hold out whole groups; "
                 "the last group only contributes the needed rows; every touched group is removed "
                 "from train entirely; row-level duplicates are kept in train"),
        "rows_total": len(rows),
        "unique_prompts_total": total_unique,
        "duplicate_rows_total": len(rows) - total_unique,
        "holdout_targets_rows": targets,
        "holdout": {
            "rows": len(holdout),
            "unique_prompts": len({(str(r["category"]), norm_prompt(r["instruction"])) for r in holdout}),
            "tokens": sum(v["tokens"] for v in stats_hold.values()),
            "groups_touched": len(touched_keys),
            "by_category": by_cat,
        },
        "train": {
            "rows": len(train),
            "unique_prompts": len({(str(r["category"]), norm_prompt(r["instruction"])) for r in train}),
            "tokens": sum(v["tokens"] for v in stats_train.values()),
            "by_category": by_cat,
        },
        "leakage_guard": {
            "exact_prompt_overlap_train_vs_holdout": len(key_overlap),
            "id_overlap_train_vs_holdout": len(id_overlap),
            "rows_dropped_from_9640_for_group_purity": len(rows) - len(holdout) - len(train),
            "near_duplicate_train_rows_vs_holdout_8gram_0.90": len(near_bad),
            "near_duplicate_examples": near_bad[:20],
            "note": ("near-duplicate rows are not removed here; the mix builder's existing "
                     "eval screen drops them when the holdout is passed as --extra-eval"),
        },
        "gold": {
            "self_check_failed": len(gold_bad),
            "extractor": "ops/eval/_eval_chinese_reasoning.py::extract_final_answer",
        },
        "outputs": {
            "train": str(a.out_train),
            "holdout": str(a.out_holdout),
            "holdout_repo": str(a.out_holdout_repo),
            "summary": str(a.out_summary),
        },
        "files": {"tag": TAG, "group": GROUP, "skill": "category"},
    }

    _write_jsonl(pathlib.Path(a.out_train), train_out)
    _write_jsonl(pathlib.Path(a.out_holdout), holdout_out)
    _write_jsonl(pathlib.Path(a.out_holdout_repo), holdout_out)
    sp = pathlib.Path(a.out_summary)
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[v34-split] src rows={len(rows)} unique_prompts={total_unique} "
          f"duplicate_rows={len(rows) - total_unique}")
    print(f"[v34-split] holdout rows={len(holdout)} unique_prompts={summary['holdout']['unique_prompts']} "
          f"tokens={summary['holdout']['tokens'] / 1e6:.3f}M")
    for cat, v in by_cat.items():
        print(f"  {cat:<6} rows holdout={v['holdout_rows']:>3}/train={v['train_rows']:>4}  "
              f"unique holdout={v['holdout_unique_prompts']:>3}/train={v['train_unique_prompts']:>4}  "
              f"tokens holdout={v['holdout_tokens']:>6}/train={v['train_tokens']:>7}")
    print(f"[v34-split] train rows={len(train)} unique_prompts={summary['train']['unique_prompts']} "
          f"tokens={summary['train']['tokens'] / 1e6:.3f}M  "
          f"(dropped {len(rows) - len(holdout) - len(train)} duplicate rows of held-out groups)")
    print(f"[v34-split] leakage: prompt_overlap={len(key_overlap)} id_overlap={len(id_overlap)} "
          f"near_duplicate_train_rows={len(near_bad)} (mix screen will drop)")
    print(f"[v34-split] wrote {a.out_train}, {a.out_holdout}, {a.out_holdout_repo}, {sp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
