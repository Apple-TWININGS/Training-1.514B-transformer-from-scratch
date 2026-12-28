#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V34 English-patch stage-3: filtered back-translation + general English domain.

Inputs:
  * bt_scores.jsonl (from _score_v34_bt.py): {en, zh, en_back, prompt_zh2en,
    comet_roundtrip, chrf, ...}
  * /root/autodl-tmp/quality_new_experts/english/*.gated.jsonl:
      - english_syn_clean.gated.jsonl  (V28-era general English items)
      - english_vocab / english_grammar / english_qa (explanation-style rows)

Rules (from the 2026-12-29 advisor note):
  * back-translation data must pass a COMET + chrF/BLEU filter (thresholds
    below) before it is used;
  * inside the BT block, ~2-10% random pairs are mixed in to prevent the model
    from collapsing to copy-the-input (--random-frac 0.05);
  * the English patch is a SEPARATE small arm: this domain is capped at
    --max-domain-tokens (default 450k, ~1/3 of the V33 translation domain).

Output domain rows:
  {"prompt","answer","tag":"english_patch_v34"|"english_syn_v34"|"english_explain_v34",
   "src":"bt"|"bt_random"|"english_syn"|"english_explain",
   "group":"domain:bt"|"domain:english"}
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
WS = re.compile(r"\s+")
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


def wrap(body: str, rng: random.Random) -> str:
    if len(body) <= 120:
        if rng.random() < 0.35:
            return rng.choice(ZH2EN_QUOTE).format(body=body)
        return rng.choice(ZH2EN_SINGLE).format(body=body)
    if len(body) <= 220 and rng.random() < 0.25:
        return rng.choice(ZH2EN_QUOTE).format(body=body)
    return rng.choice(ZH2EN_PARA).format(body=body)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bt-scores", required=True)
    ap.add_argument("--english-dir", default="/root/autodl-tmp/quality_new_experts/english")
    ap.add_argument("--out-domain", required=True)
    ap.add_argument("--summary", default="")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--max-domain-tokens", type=int, default=450000)
    ap.add_argument("--bt-frac", type=float, default=0.45, help="BT share of the patch domain tokens")
    ap.add_argument("--random-frac", type=float, default=0.05, help="random (mismatched) pairs inside BT block")
    ap.add_argument("--comet-min", type=float, default=0.70)
    ap.add_argument("--chrf-min", type=float, default=0.45)
    ap.add_argument("--explain-frac", type=float, default=0.25, help="explanation rows share of general English")
    ap.add_argument("--seed", type=int, default=20261230)
    a = ap.parse_args(argv)

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tok)
    rng = random.Random(a.seed)

    def tlen(s: str) -> int:
        return len(tok.encode(s).ids)

    # ---- filtered BT -----------------------------------------------------------
    bt_all = []
    with open(a.bt_scores, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                bt_all.append(json.loads(line))
    passed = [r for r in bt_all if r.get("comet_roundtrip") is not None and r.get("chrf") is not None
              and r["comet_roundtrip"] >= a.comet_min and r["chrf"] >= a.chrf_min]
    passed.sort(key=lambda r: -r["comet_roundtrip"])
    bt_rows = []
    for r in passed:
        p = r.get("prompt_zh2en") or wrap(r["zh"], rng)
        ans = r["en"]
        if not p or not ans:
            continue
        bt_rows.append({"prompt": p, "answer": ans, "zh": r["zh"], "en": ans,
                        "comet": r["comet_roundtrip"], "chrf": r["chrf"]})
    print(f"[bt] total={len(bt_all)} pass_comet>={a.comet_min}&chrf>={a.chrf_min}: {len(bt_rows)}", flush=True)

    # ---- general English --------------------------------------------------------
    gen_rows = []
    files = [
        ("english_syn_clean.gated.jsonl", "english_syn_v34", "english_syn", 0.75),
        ("english_vocab.gated.jsonl", "english_explain_v34", "english_explain", 0.25 / 3),
        ("english_grammar.gated.jsonl", "english_explain_v34", "english_explain", 0.25 / 3),
        ("english_qa.gated.jsonl", "english_explain_v34", "english_explain", 0.25 / 3),
    ]
    edir = pathlib.Path(a.english_dir)
    for fn, tag, src, _w in files:
        fp = edir / fn
        if not fp.is_file():
            print(f"[english] missing {fp}", flush=True)
            continue
        n = 0
        with fp.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                p, ans = str(r.get("prompt", "")), str(r.get("answer", ""))
                if not p.strip() or not ans.strip():
                    continue
                gen_rows.append({"prompt": p, "answer": ans, "tag": tag, "src": src,
                                 "skill": r.get("skill"), "tokens": tlen(p) + tlen(ans) + 1})
                n += 1
        print(f"[english] {fn}: {n}", flush=True)
    rng.shuffle(gen_rows)

    bt_target = int(a.max_domain_tokens * a.bt_frac)
    # take BT up to budget
    bt_sel, used = [], 0
    for r in bt_rows:
        t = tlen(r["prompt"]) + tlen(r["answer"]) + 1
        if used + t > bt_target:
            continue
        bt_sel.append(dict(r, tokens=t))
        used += t
        if used >= bt_target:
            break

    # random pairs inside the BT block (2-10%): replace the Chinese source with
    # another random Chinese sentence (keeping the English answer) so the model
    # cannot learn to copy the input.
    n_rand = int(round(len(bt_sel) * a.random_frac)) if len(bt_sel) > 5 else 0
    rand_idx = set(rng.sample(range(len(bt_sel)), n_rand)) if n_rand else set()
    bt_out = []
    for i, r in enumerate(bt_sel):
        if i in rand_idx:
            j = rng.randrange(len(bt_sel))
            if j == i:
                j = (j + 1) % len(bt_sel)
            zh = bt_sel[j]["zh"]
            bt_out.append({"prompt": wrap(zh, rng), "answer": r["answer"], "tag": "english_patch_v34",
                           "src": "bt_random", "group": "domain:bt", "skill": "translation"})
        else:
            bt_out.append({"prompt": r["prompt"], "answer": r["answer"], "tag": "english_patch_v34",
                           "src": "bt", "group": "domain:bt", "skill": "translation"})

    # ---- general English to fill the rest --------------------------------------
    gen_target = a.max_domain_tokens - sum(tlen(r["prompt"]) + tlen(r["answer"]) + 1 for r in bt_out)
    syn_rows = [r for r in gen_rows if r["src"] == "english_syn"]
    exp_rows = [r for r in gen_rows if r["src"] == "english_explain"]
    exp_budget = int(gen_target * a.explain_frac)
    gen_out, used = [], 0
    for r in exp_rows:
        if used + r["tokens"] > exp_budget + 64:
            continue
        gen_out.append({"prompt": r["prompt"], "answer": r["answer"], "tag": r["tag"],
                        "src": r["src"], "group": "domain:english", "skill": r.get("skill")})
        used += r["tokens"]
        if used >= exp_budget:
            break
    for r in syn_rows:
        if used + r["tokens"] > gen_target + 64:
            continue
        gen_out.append({"prompt": r["prompt"], "answer": r["answer"], "tag": r["tag"],
                        "src": r["src"], "group": "domain:english", "skill": r.get("skill")})
        used += r["tokens"]
        if used >= gen_target:
            break

    rows = bt_out + gen_out
    rng.shuffle(rows)
    tok_total = sum(tlen(r["prompt"]) + tlen(r["answer"]) + 1 for r in rows)
    by_src = collections.Counter(r["src"] for r in rows)
    by_tag = collections.Counter(r["tag"] for r in rows)
    bt_tok = sum(tlen(r["prompt"]) + tlen(r["answer"]) + 1 for r in rows if r["group"] == "domain:bt")
    summary = {
        "rows": len(rows), "tokens": tok_total,
        "bt_rows": len(bt_out), "bt_tokens": bt_tok,
        "english_rows": len(gen_out), "english_tokens": tok_total - bt_tok,
        "bt_share": bt_tok / max(1, tok_total),
        "bt_random_rows": by_src.get("bt_random", 0),
        "bt_total_available": len(bt_all), "bt_passed_filter": len(bt_rows),
        "comet_min": a.comet_min, "chrf_min": a.chrf_min, "random_frac": a.random_frac,
        "by_src": dict(by_src), "by_tag": dict(by_tag),
        "max_domain_tokens": a.max_domain_tokens, "seed": a.seed,
    }
    out = pathlib.Path(a.out_domain)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sp = pathlib.Path(a.summary or (str(out) + ".summary.json"))
    sp.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    print(f"[wrote] {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
