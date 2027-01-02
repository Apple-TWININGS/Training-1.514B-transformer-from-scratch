#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Reconstruct a Puro-2B-style Tulu-3 mixed-domain SFT mix for the 1.5B CPT line.

Puro-2B paper (arXiv 2608.27370) Appendix E.4 / Table 16:
  * 264,612 source conversations, 82.25M assistant-supervised tokens, 2 epochs,
    packed 39,914 sequences; shares 45.001% general / 24.999% math / 10% code /
    10% instruction / 10% safety.
  * "It uses the English portion of Tulu-3-sft-mixture-0225."
  * Data: https://huggingface.co/datasets/allenai/tulu-3-sft-mixture-0225

This script builds an *approximate* reconstruction for our 1.5B custom model:
  * English filter via langdetect on the first user message (+ system if any);
  * Table-16 source families only (the 240 hard-coded rows are excluded);
  * assistant tokens counted with our 65k tokenizer, target 82.25M total and the
    Table-16 category shares;
  * our SFT trainer expects prompt/answer strings (assistant-only loss). 95.05%
    of Tulu-3-0225 conversations are single-turn, so first assistant turns become
    plain prompt/answer rows; later assistant turns prepend a plain
    User:/Assistant: transcript of the prior turns (context preserved).
  * rows whose prompt+answer+EOS exceed --seq are dropped (Puro reports packing
    with 4096 context; we report the drop count).

Outputs (in --out-dir):
  candidates.parquet   English-filtered flattened rows with token counts
  mix.jsonl            selected rows: prompt/answer/tag/source/conv_id/n_prompt/n_answer
  manifest.json        counts, shares, filter config, source/category table

Usage (local, after downloading Tulu-3-0225 parquet files):
  python ops/sft/_build_tulu3_sft_mix.py \
    --tulu-dir C:/my_projects/.cache/puro2b/tulu3_0225/data \
    --tokenizer C:/my_projects/.cache/puro2b/tokenizer65k/tokenizer.json \
    --out-dir C:/my_projects/.cache/puro2b/mix \
    --workers 12
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import random
import re
import time
from typing import Iterable

import pyarrow as pa
import pyarrow.parquet as pq

# source -> (category, human-readable family)
CATEGORIES = {
    "general": [
        "ai2-adapt-dev/flan_v2_converted",
        "ai2-adapt-dev/tulu_v3.9_wildchat_100k",
        "ai2-adapt-dev/no_robots_converted",
        "ai2-adapt-dev/oasst1_converted",
        "ai2-adapt-dev/tulu_v3.9_aya_100k",
        "ai2-adapt-dev/tulu_v3.9_table_gpt_5k",
        "ai2-adapt-dev/tulu_v3.9_sciriff_10k",
    ],
    "math": [
        "allenai/tulu-3-sft-personas-math-filtered",
        "allenai/tulu-3-sft-personas-math-grade-filtered",
        "ai2-adapt-dev/tulu_v3.9_open_math_2_gsm8k_50k",
        "ai2-adapt-dev/numinamath_tir_math_decontaminated",
        "ai2-adapt-dev/tulu_v3.9_personahub_math_interm_algebra_20k",
    ],
    "code": [
        "ai2-adapt-dev/evol_codealpaca_heval_decontaminated",
        "ai2-adapt-dev/personahub_code_v2_34999",
    ],
    "instruction": [
        "ai2-adapt-dev/personahub_ifdata_manual_seed_v3_29980",
    ],
    "safety": [
        "ai2-adapt-dev/tulu_v3.9_synthetic_finalresp_wildguardmixtrain_decontaminated_50k",
        "ai2-adapt-dev/tulu_v3.9_wildjailbreak_decontaminated_50k",
        "ai2-adapt-dev/coconot_converted",
    ],
}
SRC_CAT = {s: c for c, srcs in CATEGORIES.items() for s in srcs}
TARGET_SHARES = {"general": 0.45001, "math": 0.24999, "code": 0.10, "instruction": 0.10, "safety": 0.10}
TARGET_TOTAL = 82_250_000

# Extra source present in 0225 but absent from Table 16: 240 rows; excluded.
EXCLUDED_SOURCES = {"ai2-adapt-dev/tulu_hard_coded_repeated_10"}


def _detect_lang(text: str) -> str:
    from langdetect import DetectorFactory, detect
    DetectorFactory.seed = 0
    try:
        return detect(text[:1000])
    except Exception:
        return "?"


def _init_worker():
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0


def _first_user_text(msgs, limit=1000) -> str:
    for m in msgs:
        if m["role"] == "user":
            return m["content"][:limit]
    return ""


def _flatten(msgs, conv_id: str, source: str, category: str):
    """One row per assistant turn; first turn is raw prompt, later turns get transcript context."""
    rows = []
    for j, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        prev = msgs[:j]
        has_prior_assistant = any(x["role"] == "assistant" for x in prev)
        if has_prior_assistant:
            parts = []
            for x in prev:
                if x["role"] == "system":
                    parts.append("System: " + x["content"])
                elif x["role"] == "user":
                    parts.append("User: " + x["content"])
                elif x["role"] == "assistant":
                    parts.append("Assistant: " + x["content"])
            prompt = "\n\n".join(parts) + "\n\nAssistant:"
        else:
            # first assistant turn: raw prompt, matching our single-turn SFT-10.2 format
            parts = []
            for x in prev:
                if x["role"] == "system":
                    parts.append("System: " + x["content"])
                elif x["role"] == "user":
                    parts.append(x["content"])
            prompt = "\n\n".join(parts)
        rows.append({
            "conv_id": conv_id,
            "source": source,
            "category": category,
            "prompt": prompt,
            "answer": m["content"],
        })
    return rows


def _tokenize_pair(tok, candidates: list[dict]) -> None:
    """Fill n_prompt / n_answer in-place, batched."""
    n = len(candidates)
    for i in range(0, n, 512):
        chunk = candidates[i:i + 512]
        pe = tok.encode_batch([r["prompt"] for r in chunk])
        ae = tok.encode_batch([r["answer"] for r in chunk])
        for r, p, a in zip(chunk, pe, ae):
            r["n_prompt"] = len(p.ids)
            r["n_answer"] = len(a.ids)


def _qa_prompt(prompt: str) -> str:
    """Adapt a raw/transcript prompt to the 1.5B model's 问：…答： inference format.

    Puro-2B uses Qwen ChatML; our 1.5B board and model card use plain 问/答 completion prompts.
    Single-turn raw prompts get 问： + prompt + 答：; multi-turn transcript prompts use
    问：/答： role labels (and 系统： for a system message).
    """
    if re.search(r"(?m)^(User|Assistant|System):", prompt):
        s = re.sub(r"(?m)^System: ", "系统：", prompt)
        s = re.sub(r"(?m)^User: ", "问：", s)
        s = re.sub(r"(?m)^Assistant: ", "答：", s)
        s = re.sub(r"(?m)^Assistant:$", "答：", s)
        return s
    if prompt.startswith("System: "):
        head, _, rest = prompt.partition("\n\n")
        return head.replace("System: ", "系统：", 1) + "\n" + "问：" + rest + "\n答："
    return "问：" + prompt + "\n答："


def _write_candidates(path: pathlib.Path, rows: list[dict]):
    schema = pa.schema([
        ("conv_id", pa.string()), ("source", pa.string()), ("category", pa.string()),
        ("prompt", pa.string()), ("answer", pa.string()),
        ("n_prompt", pa.int32()), ("n_answer", pa.int32()),
    ])
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tulu-dir", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=20270102)
    ap.add_argument("--target-total", type=int, default=TARGET_TOTAL)
    ap.add_argument("--stage", choices=["all", "candidates", "select"], default="all")
    ap.add_argument("--prompt-style", choices=["raw", "qa"], default="raw",
                    help="qa = adapt to the 1.5B model's 问：…答： completion format")
    a = ap.parse_args()
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cand_path = out / "candidates.parquet"

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)

    if a.stage in ("all", "candidates"):
        from concurrent.futures import ProcessPoolExecutor
        files = sorted(pathlib.Path(a.tulu_dir).glob("*.parquet"))
        print("parquet files", len(files), flush=True)
        t0 = time.time()
        all_count = lang_count = excluded_lang = 0
        kept_rows = dropped_long = 0
        src_rows = collections.Counter()
        writer = None
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init_worker) as ex:
            for fi, f in enumerate(files, 1):
                pf = pq.ParquetFile(f)
                for b in pf.iter_batches(batch_size=20000, columns=["id", "messages", "source"]):
                    d = b.to_pydict()
                    ids, msgs_list, srcs = d["id"], d["messages"], d["source"]
                    texts = [_first_user_text(m) for m in msgs_list]
                    labels = list(ex.map(_detect_lang, texts, chunksize=64))
                    all_count += len(ids)
                    out_rows = []
                    for cid, msgs, src, lab in zip(ids, msgs_list, srcs, labels):
                        if src in EXCLUDED_SOURCES:
                            continue
                        if lab != "en":
                            excluded_lang += 1
                            continue
                        cat = SRC_CAT.get(src)
                        if cat is None:
                            continue
                        lang_count += 1
                        rows = _flatten(msgs, str(cid), src, cat)
                        _tokenize_pair(tok, rows)
                        for r in rows:
                            if r["n_prompt"] + r["n_answer"] + 1 > a.seq:
                                dropped_long += 1
                                continue
                            out_rows.append(r)
                            src_rows[src] += 1
                    kept_rows += len(out_rows)
                    if out_rows:
                        schema = pa.schema([
                            ("conv_id", pa.string()), ("source", pa.string()), ("category", pa.string()),
                            ("prompt", pa.string()), ("answer", pa.string()),
                            ("n_prompt", pa.int32()), ("n_answer", pa.int32()),
                        ])
                        table = pa.Table.from_pylist(out_rows, schema=schema)
                        if writer is None:
                            writer = pq.ParquetWriter(cand_path, schema)
                        writer.write_table(table)
                    if (fi and all_count % 100000 < 20000) or lang_count % 100000 < 20000:
                        print(f"file {fi}/{len(files)} read={all_count:,} en={lang_count:,} kept_rows={kept_rows:,} dropped_long={dropped_long:,} {time.time()-t0:.0f}s", flush=True)
        if writer is not None:
            writer.close()
        print(f"CANDIDATES read={all_count:,} en={lang_count:,} kept_rows={kept_rows:,} dropped_long={dropped_long:,} {time.time()-t0:.0f}s", flush=True)
        (out / "candidates_stats.json").write_text(json.dumps({
            "read": all_count, "en": lang_count, "kept_rows": kept_rows,
            "dropped_long": dropped_long, "seq": a.seq,
            "lang_filter": "langdetect on first user message (seed 0), keep 'en'",
            "src_rows": dict(src_rows),
        }, ensure_ascii=False, indent=1), encoding="utf-8")

    if a.stage in ("all", "select"):
        # group candidate rows by conversation, sum assistant tokens
        tbl = pq.read_table(cand_path, columns=["conv_id", "source", "category", "n_prompt", "n_answer"])
        d = tbl.to_pydict()
        conv_tokens = collections.defaultdict(int)
        conv_cat = {}
        for cid, src, cat, np_, na in zip(d["conv_id"], d["source"], d["category"], d["n_prompt"], d["n_answer"]):
            conv_tokens[cid] += int(na)
            conv_cat[cid] = cat
        by_cat = collections.defaultdict(list)
        for cid, ntok in conv_tokens.items():
            by_cat[conv_cat[cid]].append((cid, ntok))
        rng = random.Random(a.seed)
        targets = {c: int(round(a.target_total * sh)) for c, sh in TARGET_SHARES.items()}
        selected, stats = {}, {}
        for cat, pairs in by_cat.items():
            pairs.sort(key=lambda x: x[0])
            rng.shuffle(pairs)
            tgt = targets[cat]
            got, nconv, nrow = 0, 0, 0
            for cid, ntok in pairs:
                if got >= tgt:
                    break
                selected[cid] = cat
                got += ntok; nconv += 1
            stats[cat] = {"target": tgt, "selected_conversations": nconv, "selected_answer_tokens": got,
                          "available_conversations": len(pairs), "available_answer_tokens": sum(n for _, n in pairs)}
            print(f"select {cat:11s} target={tgt/1e6:.2f}M got={got/1e6:.2f}M convs={nconv}/{len(pairs)}", flush=True)
        # write final JSONL
        mix_path = out / "mix.jsonl"
        out_rows = 0
        out_tokens = 0
        out_prompt = 0
        dropped_style = 0
        cat_tokens = collections.Counter()
        cat_rows = collections.Counter()
        src_conv = collections.Counter()
        with mix_path.open("w", encoding="utf-8") as fo:
            for b in pq.ParquetFile(cand_path).iter_batches(batch_size=20000, columns=["conv_id", "source", "category", "prompt", "answer", "n_prompt", "n_answer"]):
                dd = b.to_pydict()
                for cid, src, cat, prompt, answer, np_, na in zip(dd["conv_id"], dd["source"], dd["category"], dd["prompt"], dd["answer"], dd["n_prompt"], dd["n_answer"]):
                    if cid not in selected:
                        continue
                    if a.prompt_style == "qa":
                        prompt = _qa_prompt(prompt)
                        np_ = len(tok.encode(prompt).ids)
                    if int(np_) + int(na) + 1 > a.seq:
                        dropped_style += 1
                        continue
                    fo.write(json.dumps({"prompt": prompt, "answer": answer, "tag": cat, "source": src,
                                         "conv_id": cid, "n_prompt": int(np_), "n_answer": int(na)}, ensure_ascii=False) + "\n")
                    out_rows += 1; out_tokens += int(na); out_prompt += int(np_)
                    cat_tokens[cat] += int(na); cat_rows[cat] += 1
        manifest = {
            "reconstruction": "Puro-2B arXiv 2608.27370 Appendix E.4 / Table 16; English portion of allenai/tulu-3-sft-mixture-0225",
            "caveat": "Approximate reconstruction: Puro's exact 82.25M-token selection is not released. English filter = langdetect(first user message), token counts = our 65k tokenizer; prompt format adapted to the 1.5B model's 问：…答： completion format for the board's standard prompt.",
            "date": "2027-01-02",
            "seed": a.seed,
            "seq": a.seq,
            "prompt_style": a.prompt_style,
            "target_total_answer_tokens": a.target_total,
            "target_shares": TARGET_SHARES,
            "english_filter": "langdetect on first user message (seed 0); keep 'en'",
            "selected_conversations": len(selected),
            "rows": out_rows,
            "answer_tokens": out_tokens,
            "dropped_after_style": dropped_style,
            "prompt_tokens": out_prompt,
            "total_positions_plus_eos": out_tokens + out_prompt + out_rows,
            "answer_share_by_category": {c: cat_tokens[c] / max(1, out_tokens) for c in TARGET_SHARES},
            "rows_by_category": dict(cat_rows),
            "answer_tokens_by_category": dict(cat_tokens),
            "selection_stats": stats,
            "mix_sha256": hashlib.sha256(mix_path.read_bytes()).hexdigest(),
            "candidate_stats_file": "candidates_stats.json",
        }
        (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({k: manifest[k] for k in ["selected_conversations", "rows", "answer_tokens", "prompt_tokens", "answer_share_by_category", "rows_by_category"]}, ensure_ascii=False, indent=1), flush=True)
        print("MIX_DONE", mix_path, flush=True)


if __name__ == "__main__":
    main()
