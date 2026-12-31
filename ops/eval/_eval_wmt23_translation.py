#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Clean held-out translation eval: WMT23 zh<->en test sets (not used in training).

For each direction we sample N sentences, wrap them in the same zh<->en
instruction templates used for V33 training, generate greedily and store
{source, reference, hypothesis} for COMET-22 / chrF / BLEU scoring in
`_score_wmt23.py` (run in /root/comet_venv).

Why: the 610-v2 translation dim (37 items) is judged by keyword rules and is
very noisy (some wrong translations pass, some correct ones fail).  WMT23 is an
external held-out set so we can see whether V33/DPO really translates better.

Usage:
  python ops/eval/_eval_wmt23_translation.py \
    --ckpt <ckpt> \
    --data-dir /root/autodl-tmp/quality_new_experts/mt_v33/src/wmt23 \
    --out /root/autodl-tmp/eval/wmt23_base.jsonl --n 150 --max-new 160
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import random
import re
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
WS = re.compile(r"\s+")

ZH2EN = [
    "把下面这句译成英文：{body}", "请把下面这句译成英文：{body}", "译成英文：{body}",
    "把这句话翻译成英文：{body}", "把下面这句中文译成英文：{body}",
    "请将下面的句子翻译成英文：{body}", "Translate the following sentence into English: {body}",
    "Translate this sentence into English: {body}",
]
EN2ZH = [
    "把下面这句译成中文：{body}", "请把下面这句译成中文：{body}", "译成中文：{body}",
    "把这句话翻译成中文：{body}", "把下面这句英文译成中文：{body}",
    "请将下面的句子翻译成中文：{body}", "Translate the following sentence into Chinese: {body}",
    "Translate this sentence into Chinese: {body}",
]


def wrap(zh2en: bool, body: str, rng: random.Random) -> str:
    tmpl = rng.choice(ZH2EN if zh2en else EN2ZH)
    return tmpl.format(body=body)


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default="/root/autodl-tmp/quality_new_experts/mt_v33/src/wmt23")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--n", type=int, default=150, help="items per direction")
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--ban", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)

    import pandas as pd
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tok)
    rng = random.Random(a.seed)
    d = pathlib.Path(a.data_dir)

    pairs = []
    for direction, fn, src_key, trg_key in [
        ("zh2en", "zh-en/test-00000-of-00001.parquet", "zh", "en"),
        ("en2zh", "en-zh/test-00000-of-00001.parquet", "en", "zh"),
    ]:
        df = pd.read_parquet(d / fn)
        col = df.columns[0]
        rows = []
        for v in df[col].tolist():
            if not isinstance(v, dict):
                continue
            s, t = str(v.get(src_key, "")).strip(), str(v.get(trg_key, "")).strip()
            if s and t:
                rows.append((s, t))
        rng.shuffle(rows)
        for s, t in rows[: a.n]:
            pairs.append((direction, s, t))
    rng.shuffle(pairs)
    print(f"[data] {len(pairs)} items", flush=True)

    ev = _load("ev610", "ops/eval/_eval610.py")
    model = ev.build(a.ckpt).to(a.device).eval()
    out_path = pathlib.Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for i, (direction, src, ref) in enumerate(pairs, 1):
            prompt = wrap(direction == "zh2en", src, rng)
            hyp = WS.sub(" ", ev.gen(model, tok, prompt, max_new=a.max_new, ban=a.ban)).strip()
            f.write(json.dumps({"id": f"wmt23_{i:04d}", "direction": direction,
                                "source": src, "reference": ref,
                                "prompt": prompt, "hyp": hyp}, ensure_ascii=False) + "\n")
            if i % 25 == 0 or i == len(pairs):
                el = time.time() - t0
                print(f"  [{i}/{len(pairs)}] {el / i:.2f}s/item eta {(len(pairs) - i) * el / i / 60:.1f}min", flush=True)
    print(f"[done] -> {out_path} in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
