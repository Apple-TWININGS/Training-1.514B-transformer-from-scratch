#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V33 translation arm data: TowerBlocks-MT zh<->en + WMT multi-domain zh<->en.

Why only zh<->en: TowerBlocks-MT has 156,287 rows across 10 languages, but the
zh<->en subset is 18,987 rows (en->zh 10,369 + zh->en 8,618).  The 610-v2 and
probe translation items are zh<->en (plus 6 Indonesian items that we do not
train on), so the multilingual pairs would train directions we never evaluate.
V33 uses ALL zh<->en rows from TowerBlocks-MT and adds multi-domain WMT zh<->en
(news / social / literary / speech / web) at ~7:3 (TowerBlocks:WMT) by rows.

Output rows:
  {"prompt": ..., "answer": ..., "tag": "translation_v33", "skill": "translation",
   "src": "towerblocks_mt" | "wmt24pp" | "flores200" | "ntrex" | "newstest2021" | "wmttest2024",
   "direction": "zh2en" | "en2zh", "group": "domain:translation_v33"}

Cleaning:
  * source <= 400 chars, target <= 220 chars and target <= 128 tokens (eval
    translation max_new is 96, V31 used a 220-char cap);
  * direction check (zh->en target must be Latin without CJK; en->zh target
    must contain CJK), exact prompt dedupe;
  * eval-screen (8-gram containment >= 0.90) against 610-v2, probes_v26,
    expert_suite, general140 and HardBench, checking both the wrapped prompt
    and the translation body.

Usage (on 002, sources already under mt_v33/src):
  python ops/sft/_build_v33_mt_data.py
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

WS = re.compile(r"\s+")
CJK = re.compile(r"[\u4e00-\u9fff]")
LAT = re.compile(r"[A-Za-z]")

ZH2EN_SINGLE = [
    "把下面这句译成英文：{body}",
    "请把下面这句译成英文：{body}",
    "译成英文：{body}",
    "把这句话翻译成英文：{body}",
    "把下面这句中文译成英文：{body}",
    "请将下面的句子翻译成英文：{body}",
    "Translate the following sentence into English: {body}",
    "Translate this sentence into English: {body}",
]
EN2ZH_SINGLE = [
    "把下面这句译成中文：{body}",
    "请把下面这句译成中文：{body}",
    "译成中文：{body}",
    "把这句话翻译成中文：{body}",
    "把下面这句英文译成中文：{body}",
    "请将下面的句子翻译成中文：{body}",
    "Translate the following sentence into Chinese: {body}",
    "Translate this sentence into Chinese: {body}",
]
ZH2EN_QUOTE = [
    "把「{body}」翻成英文。",
    "把“{body}”翻译成英文。",
    "请把「{body}」译成英文。",
]
EN2ZH_QUOTE = [
    "Translate into Chinese: '{body}'",
    "把「{body}」翻成中文。",
]
ZH2EN_PARA = [
    "把下面这段中文翻译成英文：{body}",
    "请把下面这段中文翻译成英文：{body}",
    "把下面这段话译成英文：{body}",
    "请将下面这段话翻译成英文：{body}",
    "Translate the following paragraph into English: {body}",
    "把以下内容翻译成英文：{body}",
]
EN2ZH_PARA = [
    "把下面这段英文翻译成中文：{body}",
    "请把下面这段英文翻译成中文：{body}",
    "把下面这段话译成中文：{body}",
    "请将下面这段话翻译成中文：{body}",
    "Translate the following paragraph into Chinese: {body}",
    "把以下内容翻译成中文：{body}",
]


def norm_text(s: str) -> str:
    return WS.sub(" ", str(s or "").replace("\u3000", " ")).strip()


def lang_ok(src: str, trg: str, direction: str) -> bool:
    if direction == "zh2en":
        return bool(CJK.search(src)) and bool(LAT.search(trg)) and not CJK.search(trg)
    return bool(LAT.search(src)) and bool(CJK.search(trg))


def wrap(direction: str, body: str, rng: random.Random) -> str:
    short = len(body) <= 120
    if direction == "zh2en":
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src-dir", default="/root/autodl-tmp/quality_new_experts/mt_v33/src")
    ap.add_argument("--out", default="/root/autodl-tmp/quality_new_experts/mt_v33/translation_v33.gated.jsonl")
    ap.add_argument("--summary", default="/root/autodl-tmp/quality_new_experts/mt_v33/translation_v33.summary.json")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--wmt-share", type=float, default=0.30, help="target WMT share of rows (TowerBlocks:WMT = 7:3)")
    ap.add_argument("--max-src-chars", type=int, default=400)
    ap.add_argument("--max-trg-chars", type=int, default=220)
    ap.add_argument("--max-trg-tokens", type=int, default=128)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--no-eval-screen", action="store_true")
    ap.add_argument("--eval", nargs="*", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tok)
    src = pathlib.Path(a.src_dir)
    rng = random.Random(a.seed)

    def tlen(s: str) -> int:
        return len(tok.encode(s).ids)

    drops: collections.Counter = collections.Counter()
    tb: list[dict] = []
    wmt_pool: list[dict] = []

    def add_row(bucket: list[dict], source: str, direction: str, s: str, t: str) -> None:
        s, t = norm_text(s), norm_text(t)
        if not s or not t:
            drops["empty"] += 1
            return
        if len(s) > a.max_src_chars or len(t) > a.max_trg_chars:
            drops["too_long_chars"] += 1
            return
        if tlen(t) > a.max_trg_tokens:
            drops["too_long_tokens"] += 1
            return
        if not lang_ok(s, t, direction):
            drops["lang_mismatch"] += 1
            return
        if s == t:
            drops["identical"] += 1
            return
        bucket.append({"source": source, "direction": direction, "src_text": s, "trg_text": t})

    # ---- TowerBlocks-MT: all zh<->en rows -----------------------------------
    import pandas as pd
    mt = pd.read_parquet(src / "TowerBlocks-MT" / "data" / "train.parquet")
    for r in mt.itertuples(index=False):
        sl, tl = str(r.src_lang), str(r.trg_lang)
        if sl == "zh" and tl == "en":
            add_row(tb, "towerblocks_mt", "zh2en", r.src_text, r.trg_text)
        elif sl == "en" and tl == "zh":
            add_row(tb, "towerblocks_mt", "en2zh", r.src_text, r.trg_text)
    print(f"[towerblocks] kept={len(tb)} (of {len(mt)} rows; zh<->en subset 18987)", flush=True)

    # ---- WMT multi-domain zh<->en ------------------------------------------
    # google/wmt24pp: domains social/literary/news/speech, en->zh_CN only;
    # the parallel pair is reversible, so both directions are emitted.
    p = src / "wmt24pp" / "en-zh_CN.jsonl"
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("is_bad_source") or r.get("domain") == "canary":
                continue
            en, zh = r.get("source", ""), r.get("target", "")
            add_row(wmt_pool, "wmt24pp", "en2zh", en, zh)
            add_row(wmt_pool, "wmt24pp", "zh2en", zh, en)

    dev = src / "wmt25-devset-collections"
    specs = [
        ("flores200", "eng_Latn", "zho_Hans", "flores200"),
        ("ntrex", "eng_Latn", "zho_Hans", "ntrex"),
        ("newstest2021", "eng_Latn", "zho_Hans_A", "newstest2021"),
        ("wmttest2024-en", "eng_Latn", "zho_Hans", "wmttest2024"),
    ]
    for sub, en_col, zh_col, label in specs:
        p = dev / sub / "dev-00000-of-00001.parquet"
        if not p.is_file():
            print(f"[wmt] missing {p}", flush=True)
            continue
        d = pd.read_parquet(p)
        for r in d.itertuples(index=False):
            en, zh = getattr(r, en_col), getattr(r, zh_col)
            add_row(wmt_pool, label, "en2zh", en, zh)
            add_row(wmt_pool, label, "zh2en", zh, en)

    print(f"[wmt] pool={len(wmt_pool)} before sampling (target share {a.wmt_share:.0%})", flush=True)

    # ---- global dedupe within each pool ------------------------------------
    def dedupe(rows: list[dict]) -> list[dict]:
        seen: set[tuple[str, str, str]] = set()
        out = []
        for r in rows:
            k = (r["direction"], r["src_text"], r["trg_text"])
            if k in seen:
                drops["dup"] += 1
                continue
            seen.add(k)
            out.append(r)
        return out

    tb = dedupe(tb)
    wmt_pool = dedupe(wmt_pool)

    # ---- sample WMT to hit the 7:3 row ratio --------------------------------
    n_wmt = int(round(len(tb) * a.wmt_share / max(1e-9, 1.0 - a.wmt_share)))
    by_key: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for r in wmt_pool:
        by_key[(r["source"], r["direction"])].append(r)
    total_pool = sum(len(v) for v in by_key.values())
    quotas = {k: min(len(v), int(round(n_wmt * len(v) / max(1, total_pool)))) for k, v in by_key.items()}
    # top up any shortfall from the largest remaining pools
    while sum(quotas.values()) < n_wmt:
        room = [(len(v) - quotas[k], k) for k, v in by_key.items() if len(v) > quotas[k]]
        if not room:
            break
        room.sort(reverse=True)
        quotas[room[0][1]] += 1
    wmt: list[dict] = []
    for k, v in sorted(by_key.items()):
        v = list(v)
        rng.shuffle(v)
        wmt.extend(v[: quotas[k]])
    wmt.sort(key=lambda r: (r["source"], r["direction"]))
    rng.shuffle(wmt)

    # ---- wrap + screen + emit ------------------------------------------------
    screen = None
    if not a.no_eval_screen:
        from _build_expert_mix_v23 import EvalScreen, load_eval_prompts
        evals = a.eval
        if evals is None:
            evals = [
                str(ROOT / "docs/bench/bench300-v3-1123.json"),
                str(ROOT / "dist/20261122/bench/tool_125.json"),
                str(ROOT / "dist/20261122/bench/supp_200.json"),
                str(ROOT / "docs/bench/expert_probes_v26/all.jsonl"),
                str(ROOT / "docs/bench/expert_suite_v23.jsonl"),
                str(ROOT / "docs/bench/general140_v24.jsonl"),
                *(str(p) for p in sorted((ROOT / "docs/bench/hardbench").glob("*.json"))),
            ]
        prompts = load_eval_prompts(evals)
        screen = EvalScreen(prompts)
        print(f"[eval] prompts={len(prompts)}", flush=True)

    rows: list[dict] = []
    seen_prompt: set[str] = set()
    for r in tb + wmt:
        prompt = wrap(r["direction"], r["src_text"], rng)
        answer = r["trg_text"]
        nk = WS.sub("", prompt.lower())
        if nk in seen_prompt:
            drops["dup_prompt"] += 1
            continue
        if screen is not None:
            v1, _ = screen.check(prompt)
            v2, _ = screen.check(answer)
            if v1 or v2:
                drops["eval_" + (v1 or v2)] += 1
                continue
        seen_prompt.add(nk)
        rows.append({
            "prompt": prompt, "answer": answer,
            "tag": "translation_v33", "skill": "translation",
            "src": r["source"], "direction": r["direction"],
            "group": "domain:translation_v33",
        })

    tok_total = sum(tlen(r["prompt"]) + tlen(r["answer"]) + 1 for r in rows)
    by_src = collections.Counter(r["src"] for r in rows)
    by_dir = collections.Counter(r["direction"] for r in rows)
    tb_tok = sum(tlen(r["prompt"]) + tlen(r["answer"]) + 1 for r in rows if r["src"] == "towerblocks_mt")
    wmt_tok = tok_total - tb_tok
    summary = {
        "tag": "translation_v33", "rows": len(rows), "tokens": tok_total,
        "towerblocks_rows": by_src.get("towerblocks_mt", 0),
        "wmt_rows": len(rows) - by_src.get("towerblocks_mt", 0),
        "row_share_wmt": (len(rows) - by_src.get("towerblocks_mt", 0)) / max(1, len(rows)),
        "towerblocks_tokens": tb_tok, "wmt_tokens": wmt_tok,
        "token_share_wmt": wmt_tok / max(1, tok_total),
        "by_src": dict(by_src), "by_direction": dict(by_dir),
        "drops": dict(drops),
        "max_src_chars": a.max_src_chars, "max_trg_chars": a.max_trg_chars,
        "max_trg_tokens": a.max_trg_tokens, "seed": a.seed,
        "note": "TowerBlocks-MT zh<->en subset only (18,987/156,287 rows); WMT multi-domain en<->zh from google/wmt24pp + wmt25-devset-collections",
    }
    print(json.dumps({k: summary[k] for k in ["rows", "tokens", "towerblocks_rows", "wmt_rows", "row_share_wmt", "token_share_wmt", "by_src", "by_direction"]}, ensure_ascii=False), flush=True)
    print(f"[drops] {dict(drops)}", flush=True)
    if a.dry_run:
        return 0
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sp = pathlib.Path(a.summary)
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[wrote] {out} rows={len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
