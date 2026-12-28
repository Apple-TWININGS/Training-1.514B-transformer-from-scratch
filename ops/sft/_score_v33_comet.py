#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V33 DPO stage-2: score self-generated candidates with COMET-22 (wmt22-comet-da).

Runs in the dedicated `/root/comet_venv` (unbabel-comet downgrades
transformers/tokenizers, so it must NOT be installed in the training env).
Score format: {"src": source_body, "mt": candidate, "ref": reference}.

Usage (on 002):
  HF_ENDPOINT=https://hf-mirror.com /root/comet_venv/bin/python \
    ops/sft/_score_v33_comet.py \
    --gens /root/autodl-tmp/quality_new_experts/mt_v33/dpo_generations.jsonl \
    --out /root/autodl-tmp/quality_new_experts/mt_v33/dpo_comet_scores.jsonl \
    --model-dir /root/autodl-tmp/models/comet
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import sys
import time


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Unbabel/wmt22-comet-da")
    ap.add_argument("--model-dir", default="/root/autodl-tmp/models/comet")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    import torch
    from comet import download_model, load_from_checkpoint

    t0 = time.time()
    model_path = download_model(a.model, saving_directory=a.model_dir)
    model = load_from_checkpoint(model_path)
    print(f"[comet] model loaded {model_path} in {time.time() - t0:.1f}s", flush=True)

    recs = []
    with open(a.gens, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                recs.append(json.loads(line))
    if a.limit:
        recs = recs[: a.limit]

    flat, owners = [], []
    for ri, rec in enumerate(recs):
        for ci, cand in enumerate(rec.get("candidates", [])):
            flat.append({"src": rec["body"], "mt": cand, "ref": rec["reference"]})
            owners.append((ri, ci))
    print(f"[comet] records={len(recs)} candidates={len(flat)}", flush=True)

    t0 = time.time()
    scores = []
    for off in range(0, len(flat), 2048):
        part = flat[off: off + 2048]
        out = model.predict(part, batch_size=a.batch_size, gpus=a.gpus, progress_bar=False)
        scores.extend([float(x) for x in out.scores])
        print(f"  scored {min(len(flat), off + 2048)}/{len(flat)} · {time.time() - t0:.1f}s", flush=True)

    by_rec: dict[int, list[tuple[int, float]]] = collections.defaultdict(list)
    for (ri, ci), s in zip(owners, scores):
        by_rec[ri].append((ci, s))

    out_path = pathlib.Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gaps = []
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for ri, rec in enumerate(recs):
            cs = sorted(by_rec.get(ri, []), key=lambda x: -x[1])
            row = {
                "id": rec.get("id"), "prompt": rec["prompt"], "body": rec["body"],
                "reference": rec["reference"], "direction": rec.get("direction"),
                "src": rec.get("src"),
                "candidates": rec.get("candidates", []),
                "comet": [None] * len(rec.get("candidates", [])),
            }
            for ci, s in cs:
                row["comet"][ci] = round(s, 5)
            if cs:
                row["best"] = {"index": cs[0][0], "text": rec["candidates"][cs[0][0]], "score": round(cs[0][1], 5)}
                row["worst"] = {"index": cs[-1][0], "text": rec["candidates"][cs[-1][0]], "score": round(cs[-1][1], 5)}
                row["gap"] = round(cs[0][1] - cs[-1][1], 5)
                gaps.append(row["gap"])
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    gaps.sort()
    if gaps:
        print(f"[done] pairs={len(gaps)} gap p50={gaps[len(gaps)//2]:.3f} p90={gaps[int(len(gaps)*0.9)]:.3f} max={gaps[-1]:.3f}", flush=True)
    print(f"[done] -> {out_path} ({time.time() - t0:.1f}s scoring)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
