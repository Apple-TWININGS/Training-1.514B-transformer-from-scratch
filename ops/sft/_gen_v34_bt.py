#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V34 English-patch stage-1: English-monolingual back-translation (zh->en pseudo pairs).

Pipeline per English monolingual sentence E:
  1) E -> zh (V33 English translation model, greedy)  => C
  2) C -> en (same model, greedy)                     => E'  (round-trip)
The training pair is (prompt = zh->en instruction wrapping C, answer = E).
Filtering of the pseudo pairs happens after COMET + chrF scoring in
`_score_v34_bt.py` / `_build_v34_patch.py` (do not train on raw BT).

English monolingual pool: google/wmt24pp en->zh sources (news/social/literary/
speech), TowerBlocks-MT en->zh sources, plus WMT dev-set English sides.

Usage:
  python ops/sft/_gen_v34_bt.py \
    --ckpt /root/autodl-tmp/experts_v23/reasoning_v33_mt.pt \
    --out /root/autodl-tmp/quality_new_experts/mt_v34/bt_generations.jsonl \
    --num 1200
"""
from __future__ import annotations

import argparse
import collections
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
CJK = re.compile(r"[\u4e00-\u9fff]")
LAT = re.compile(r"[A-Za-z]")

ZH2EN_SINGLE = [
    "把下面这句译成英文：{body}", "请把下面这句译成英文：{body}", "译成英文：{body}",
    "把这句话翻译成英文：{body}", "把下面这句中文译成英文：{body}",
    "请将下面的句子翻译成英文：{body}", "Translate the following sentence into English: {body}",
    "Translate this sentence into English: {body}",
]
ZH2EN_QUOTE = ["把「{body}」翻成英文。", "把“{body}”翻译成英文。", "请把「{body}」译成英文。"]
ZH2EN_PARA = [
    "把下面这段中文翻译成英文：{body}", "请把下面这段中文翻译成英文：{body}",
    "把下面这段话译成英文：{body}", "请将下面这段话翻译成英文：{body}",
    "Translate the following paragraph into English: {body}", "把以下内容翻译成英文：{body}",
]
EN2ZH_SINGLE = [
    "把下面这句译成中文：{body}", "请把下面这句译成中文：{body}", "译成中文：{body}",
    "把这句话翻译成中文：{body}", "把下面这句英文译成中文：{body}",
    "请将下面的句子翻译成中文：{body}", "Translate the following sentence into Chinese: {body}",
    "Translate this sentence into Chinese: {body}",
]
EN2ZH_QUOTE = ["Translate into Chinese: '{body}'", "把「{body}」翻成中文。"]
EN2ZH_PARA = [
    "把下面这段英文翻译成中文：{body}", "请把下面这段英文翻译成中文：{body}",
    "把下面这段话译成中文：{body}", "请将下面这段话翻译成中文：{body}",
    "Translate the following paragraph into Chinese: {body}", "把以下内容翻译成中文：{body}",
]


def norm(s: str) -> str:
    return WS.sub(" ", str(s or "").replace("\u3000", " ")).strip()


def wrap(zh2en: bool, body: str, rng: random.Random) -> str:
    short = len(body) <= 120
    if zh2en:
        if short:
            if rng.random() < 0.35:
                return rng.choice(ZH2EN_QUOTE).format(body=body)
            return rng.choice(ZH2EN_SINGLE).format(body=body)
        if len(body) <= 220 and rng.random() < 0.25:
            return rng.choice(ZH2EN_QUOTE).format(body=body)
        return rng.choice(ZH2EN_PARA).format(body=body)
    if short:
        if rng.random() < 0.25:
            return rng.choice(EN2ZH_QUOTE).format(body=body)
        return rng.choice(EN2ZH_SINGLE).format(body=body)
    if len(body) <= 220 and rng.random() < 0.2:
        return rng.choice(EN2ZH_QUOTE).format(body=body)
    return rng.choice(EN2ZH_PARA).format(body=body)


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--src-dir", default="/root/autodl-tmp/quality_new_experts/mt_v33/src")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--num", type=int, default=1200)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tok)
    rng = random.Random(a.seed)
    src = pathlib.Path(a.src_dir)

    pools: dict[str, list[str]] = collections.defaultdict(list)

    # google/wmt24pp (multi-domain: social/literary/news/speech)
    p = src / "wmt24pp" / "en-zh_CN.jsonl"
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("is_bad_source") or r.get("domain") == "canary":
                continue
            pools["wmt24pp"].append(norm(r.get("source", "")))

    # TowerBlocks-MT en->zh sources (English)
    import pandas as pd
    mt = pd.read_parquet(src / "TowerBlocks-MT" / "data" / "train.parquet")
    for r in mt.itertuples(index=False):
        if str(r.src_lang) == "en" and str(r.trg_lang) == "zh":
            pools["towerblocks"].append(norm(r.src_text))

    dev = src / "wmt25-devset-collections"
    for sub, col, key in [
        ("flores200", "eng_Latn", "flores200"),
        ("ntrex", "eng_Latn", "ntrex"),
        ("newstest2021", "eng_Latn", "newstest2021"),
        ("wmttest2024-en", "eng_Latn", "wmttest2024"),
    ]:
        fp = dev / sub / "dev-00000-of-00001.parquet"
        if fp.is_file():
            d = pd.read_parquet(fp)
            for v in d[col].tolist():
                pools[key].append(norm(v))

    # length / language / dedupe filter
    for k in list(pools):
        seen, out = set(), []
        for s in pools[k]:
            if not s or s in seen:
                continue
            if not (8 <= len(s) <= 220):
                continue
            if len(tok.encode(s).ids) > 110:
                continue
            if not LAT.search(s) or CJK.search(s):
                continue
            seen.add(s)
            out.append(s)
        pools[k] = out
        print(f"[pool] {k:14s} {len(out)}", flush=True)

    # stratified selection
    total_pool = sum(len(v) for v in pools.values())
    picked: list[tuple[str, str]] = []
    taken = {}
    for k, v in sorted(pools.items()):
        n = min(len(v), int(round(a.num * len(v) / max(1, total_pool))))
        rng.shuffle(v)
        picked.extend((k, s) for s in v[:n])
        taken[k] = n
    while len(picked) < a.num:
        room = sorted(((len(pools[k]) - taken[k], k) for k in pools if len(pools[k]) > taken[k]), reverse=True)
        if not room:
            break
        k = room[0][1]
        need = min(a.num - len(picked), len(pools[k]) - taken[k])
        picked.extend((k, s) for s in pools[k][taken[k]: taken[k] + need])
        taken[k] += need
    rng.shuffle(picked)
    print(f"[select] picked={len(picked)} by_src={dict(collections.Counter(k for k, _ in picked))}", flush=True)

    ev = _load("ev610", "ops/eval/_eval610.py")
    model = ev.build(a.ckpt).to(a.device).eval()
    print(f"[model] loaded {a.ckpt}", flush=True)

    out_path = pathlib.Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_ok = 0
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for i, (key, en) in enumerate(picked, 1):
            pt = wrap(False, en, rng)  # en -> zh
            zh = norm(ev.gen(model, tok, pt, max_new=a.max_new, ban=3))
            ok = bool(zh) and bool(CJK.search(zh)) and not zh.startswith(en[:20])
            ratio = len(zh) / max(1, len(en))
            if not (0.25 <= ratio <= 2.5):
                ok = False
            rec = {"id": f"v34bt_{i:05d}", "src": key, "en": en, "zh": zh,
                   "prompt_en2zh": pt, "ok_lang": ok}
            if ok:
                qz = wrap(True, zh, rng)  # zh -> en prompt for the BT pair
                en_back = norm(ev.gen(model, tok, qz, max_new=a.max_new, ban=3))
                rec["prompt_zh2en"] = qz
                rec["en_back"] = en_back
                rec["ok_back"] = bool(en_back) and bool(LAT.search(en_back)) and not CJK.search(en_back)
                n_ok += int(rec["ok_back"])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if i % 25 == 0 or i == len(picked):
                el = time.time() - t0
                print(f"  [{i}/{len(picked)}] ok={n_ok} · {el / i:.2f}s/src · eta {(len(picked) - i) * el / i / 60:.1f}min", flush=True)
    print(f"[done] picked={len(picked)} ok_back={n_ok} in {(time.time() - t0) / 60:.1f} min -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
