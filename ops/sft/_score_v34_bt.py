#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V34 English-patch stage-2: score back-translation round-trips.

For each English monolingual sentence E we generated zh C (E->zh) and then
E' (C->en).  Score the round-trip with:
  * COMET-22: src=C, mt=E', ref=E   (higher = the zh sentence faithfully
    round-trips to the original English)
  * chrF and sentence BLEU of E' vs E (sacrebleu)
Run in /root/comet_venv (sacrebleu + unbabel-comet).

Usage:
  HF_ENDPOINT=https://hf-mirror.com /root/comet_venv/bin/python \
    ops/sft/_score_v34_bt.py \
    --gens /root/autodl-tmp/quality_new_experts/mt_v34/bt_generations.jsonl \
    --out /root/autodl-tmp/quality_new_experts/mt_v34/bt_scores.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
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
    import sacrebleu
    from comet import download_model, load_from_checkpoint

    recs = []
    with open(a.gens, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                recs.append(json.loads(line))
    if a.limit:
        recs = recs[: a.limit]
    ok = [r for r in recs if r.get("ok_back") and r.get("zh") and r.get("en_back") and r.get("en")]

    t0 = time.time()
    model_path = download_model(a.model, saving_directory=a.model_dir)
    model = load_from_checkpoint(model_path)
    print(f"[comet] model loaded {model_path} in {time.time() - t0:.1f}s; items={len(ok)}", flush=True)

    data = [{"src": r["zh"], "mt": r["en_back"], "ref": r["en"]} for r in ok]
    scores = []
    for off in range(0, len(data), 2048):
        out = model.predict(data[off: off + 2048], batch_size=a.batch_size, gpus=a.gpus, progress_bar=False)
        scores.extend([float(x) for x in out.scores])
        print(f"  scored {min(len(data), off + 2048)}/{len(data)} · {time.time() - t0:.1f}s", flush=True)

    out_path = pathlib.Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cs = []
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for r, s in zip(ok, scores):
            row = dict(r)
            row["comet_roundtrip"] = round(s, 5)
            try:
                row["chrf"] = round(float(sacrebleu.sentence_chrf(r["en_back"], [r["en"]]).score), 3)
            except Exception:
                row["chrf"] = None
            try:
                row["bleu"] = round(float(sacrebleu.sentence_bleu(r["en_back"], [r["en"]]).score), 3)
            except Exception:
                row["bleu"] = None
            cs.append(row["comet_roundtrip"])
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    cs.sort()
    if cs:
        print(f"[done] kept={len(cs)} comet p10={cs[len(cs)//10]:.3f} p50={cs[len(cs)//2]:.3f} p90={cs[int(len(cs)*0.9)]:.3f} -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
