# -*- coding: utf-8 -*-
"""Extra evals for 陈深-chat-7B v2: 610-v3en and WMT23 zh<->en (100/dir), chat template. Runs on 002."""
from __future__ import annotations

import json
import pathlib
import random
import re
import sys
import time

REPO = pathlib.Path("/root/repo")
OUTDIR = pathlib.Path("/root/autodl-tmp/eval/ds7b_chat_v2")
sys.path.insert(0, str(REPO / "ops/eval"))
from _ds7b_model import generate, load_model  # noqa: E402

CHAT = "/root/autodl-tmp/models/ds7b_chat_ms_sd"
ADAPTER = "/root/_ds7b_chat_lora_v2.pt"
WS = re.compile(r"\s+")


def qp(q):
    return f"User: {q}\n\nAssistant:"


def run_v3en(model, tok):
    out = OUTDIR / "ds7b_chat_v2_610v3en.jsonl"
    specs = [("v3", REPO / "docs/bench/bench300-v3-1123.json", True),
             ("tool", REPO / "dist/20261122/bench/tool_125.json", False),
             ("supp", REPO / "dist/20261122/bench/supp_200.json", False)]
    bench = []
    for suite, p, skip_agent in specs:
        items = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(items, dict):
            items = items.get("items") or items.get("questions") or []
        if skip_agent:
            items = [it for it in items if it.get("dim") != "agent"]
        if suite == "supp":
            items = [it for it in items if it.get("dim") != "domain"]
            gp = REPO / "docs/bench/general140_v25.jsonl"
            items += [json.loads(x) for x in gp.read_text(encoding="utf-8").splitlines() if x.strip()]
            rp = REPO / "docs/bench/translation_en_replace6.jsonl"
            repl = {int(it["id"]): it for it in
                    (json.loads(x) for x in rp.read_text(encoding="utf-8").splitlines() if x.strip())}
            items = [repl.get(int(it["id"]), it) for it in items]
        bench += [(suite, it) for it in items]
    print(f"[v3en] {len(bench)} items", flush=True)
    t0 = time.time()
    with out.open("w", encoding="utf-8") as f:
        for i, (suite, it) in enumerate(bench, 1):
            ans = generate(model, tok, qp(it["q"]), max_new=int(it.get("max_tok") or 96))
            f.write(json.dumps({"suite": suite, "qid": int(it["id"]), "dim": it.get("dim"),
                                "q": it["q"], "text": ans}, ensure_ascii=False) + "\n")
            if i % 50 == 0 or i == len(bench):
                print(f"  [v3en] {i}/{len(bench)} {time.time() - t0:.0f}s", flush=True)
    print(f"[v3en] done {out} {time.time() - t0:.0f}s", flush=True)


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


def run_wmt(model, tok, n=100, seed=20261231, data_dir="/root/autodl-tmp/wmt23_data"):
    import pandas as pd
    out = OUTDIR / "ds7b_chat_v2_wmt23.jsonl"
    d = pathlib.Path(data_dir)
    rng = random.Random(seed)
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
        for s, t in rows[:n]:
            pairs.append((direction, s, t))
    rng.shuffle(pairs)
    print(f"[wmt] {len(pairs)} items", flush=True)
    t0 = time.time()
    with out.open("w", encoding="utf-8") as f:
        for i, (direction, src, ref) in enumerate(pairs, 1):
            tmpl = rng.choice(ZH2EN if direction == "zh2en" else EN2ZH)
            prompt = tmpl.format(body=src)
            hyp = WS.sub(" ", generate(model, tok, qp(prompt), max_new=160, ban=3)).strip()
            f.write(json.dumps({"id": f"wmt23_{i:04d}", "direction": direction, "source": src,
                                "reference": ref, "prompt": prompt, "hyp": hyp},
                               ensure_ascii=False) + "\n")
            if i % 25 == 0 or i == len(pairs):
                print(f"  [wmt] {i}/{len(pairs)} {time.time() - t0:.0f}s", flush=True)
    print(f"[wmt] done {out} {time.time() - t0:.0f}s", flush=True)


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    model, tok, _ = load_model(model_dir=CHAT, adapter=ADAPTER)
    print("model loaded", flush=True)
    run_v3en(model, tok)
    run_wmt(model, tok)


if __name__ == "__main__":
    main()
