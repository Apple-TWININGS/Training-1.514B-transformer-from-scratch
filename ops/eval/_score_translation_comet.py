#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Semantic second opinion for the 610 translation dim: COMET-22 against `want`.

The rule-based judge (v5/v6) is keyword matching.  On the 37 translation items it
cannot see meaning errors (e.g. "Data is not available in the internal network"
for 数据不出内网 passes keyword groups; a correct "moved to 3 p.m. today" can fail
on a missing keyword).  COMET-22 (src=source body, mt=model answer, ref=want) is
a reference-based MT metric and is the recommended main signal for translation.

Run in /root/comet_venv (has unbabel-comet; never install there into the
training env).  Example:
  HF_ENDPOINT=https://hf-mirror.com /root/comet_venv/bin/python \
    ops/eval/_score_translation_comet.py \
    --answers base=/root/autodl-tmp/eval/board/base_sft102_610v2.jsonl \
              v31=/root/autodl-tmp/eval/board/v31_english_610v2.jsonl \
              v33=/root/autodl-tmp/eval/board/v33_mt_610v2.jsonl \
              dpo=/root/autodl-tmp/eval/board/v33_mt_dpo_610v2.jsonl \
    --out /root/autodl-tmp/eval/translation_comet.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]


def load_bench(repo: pathlib.Path):
    spec = importlib.util.spec_from_file_location("bscore", str(repo / "ops/eval/_board610_score.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.load_bench(repo, "v2")


def body_of(q: str) -> str:
    p = str(q or "").strip()
    m = re.search(r"把[「“\"'](.+?)[」”\"']\s*(?:翻成|翻译成|译成)", p, re.S)
    if m:
        return m.group(1).strip()
    m = re.search(r"Translate into Chinese:\s*'(.+?)'\s*$", p, re.S | re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"^[^：:\n]*[：:]\s*(.+)$", p, re.S)
    if m:
        return m.group(1).strip()
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", nargs="+", required=True, help="name=path ...")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Unbabel/wmt22-comet-da")
    ap.add_argument("--model-dir", default="/root/autodl-tmp/models/comet")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--thresholds", default="0.60,0.70,0.80,0.90")
    a = ap.parse_args(argv)
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from comet import download_model, load_from_checkpoint

    repo = ROOT
    bench = load_bench(repo)
    items = [(k, it) for k, it in bench.items() if it.get("dim") == "translation"]
    items.sort(key=lambda kv: kv[0][1])
    print(f"[bench] translation items={len(items)}", flush=True)

    models = {}
    for spec in a.answers:
        name, path = spec.split("=", 1)
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        models[name] = {(r["suite"], int(r["qid"])): r["text"] for r in rows}
        print(f"[answers] {name}: {len(models[name])} rows", flush=True)

    flat, owners = [], []
    for name, ans in models.items():
        for k, it in items:
            hyp = ans.get(k)
            if hyp is None:
                continue
            flat.append({"src": body_of(it["q"]), "mt": str(hyp), "ref": str(it.get("want") or "")})
            owners.append((name, k[1]))

    model_path = download_model(a.model, saving_directory=a.model_dir)
    model = load_from_checkpoint(model_path)
    scores = []
    for off in range(0, len(flat), 2048):
        out = model.predict(flat[off: off + 2048], batch_size=a.batch_size, gpus=a.gpus, progress_bar=False)
        scores.extend([float(x) for x in out.scores])

    per = {name: {} for name in models}
    for (name, qid), s, d in zip(owners, scores, flat):
        per[name][qid] = round(s, 5)

    ths = [float(x) for x in a.thresholds.split(",")]
    summary = {}
    for name, ans in models.items():
        valid = [(qid, s) for qid, s in per[name].items()]
        qmap = {k[1]: it for k, it in items}
        non_id = [(qid, s) for qid, s in valid if "印尼" not in qmap[qid]["q"]]
        zh2en = [(qid, s) for qid, s in valid if "印尼" not in qmap[qid]["q"] and "英文" in qmap[qid]["q"] or "into English" in qmap[qid]["q"]]
        en2zh = [(qid, s) for qid, s in valid if "印尼" not in qmap[qid]["q"] and ("中文" in qmap[qid]["q"] or "into Chinese" in qmap[qid]["q"])]
        row = {
            "n": len(valid),
            "comet_mean": round(sum(s for _, s in valid) / max(1, len(valid)), 4),
            "comet_mean_non_id": round(sum(s for _, s in non_id) / max(1, len(non_id)), 4) if non_id else None,
            "n_non_id": len(non_id),
            "by_threshold": {str(t): sum(1 for _, s in valid if s >= t) for t in ths},
            "by_threshold_non_id": {str(t): sum(1 for _, s in non_id if s >= t) for t in ths},
            "zh2en_mean": round(sum(s for _, s in zh2en) / max(1, len(zh2en)), 4) if zh2en else None,
            "en2zh_mean": round(sum(s for _, s in en2zh) / max(1, len(en2zh)), 4) if en2zh else None,
            "n_zh2en": len(zh2en), "n_en2zh": len(en2zh),
            "items": per[name],
        }
        summary[name] = row
        print(f"[score] {name}: mean {row['comet_mean']} (non-id {row['comet_mean_non_id']}), "
              f"ok@0.80 {row['by_threshold']['0.8']}/{row['n']}", flush=True)

    pathlib.Path(a.out).write_text(json.dumps({"thresholds": ths, "models": summary}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[wrote] {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
