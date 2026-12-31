#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Score WMT23 zh<->en generations with COMET-22 + chrF + BLEU (comet venv)."""
from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hyps", nargs="+", required=True, help="one or more hypothesis jsonl files")
    ap.add_argument("--out", default="", help="optional combined JSON output")
    ap.add_argument("--model", default="Unbabel/wmt22-comet-da")
    ap.add_argument("--model-dir", default="/root/autodl-tmp/models/comet")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--gpus", type=int, default=1)
    a = ap.parse_args(argv)

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    import sacrebleu
    from comet import download_model, load_from_checkpoint

    model_path = download_model(a.model, saving_directory=a.model_dir)
    model = load_from_checkpoint(model_path)

    results = {}
    for hp in a.hyps:
        name = pathlib.Path(hp).stem
        rows = [json.loads(l) for l in open(hp, encoding="utf-8") if l.strip()]
        data = [{"src": r["source"], "mt": r["hyp"], "ref": r["reference"]} for r in rows]
        out = model.predict(data, batch_size=a.batch_size, gpus=a.gpus, progress_bar=False)
        cs = [float(x) for x in out.scores]
        res = {"n": len(rows), "comet_mean": round(sum(cs) / max(1, len(cs)), 4), "by_direction": {}}
        for direction in sorted({r["direction"] for r in rows}):
            idx = [i for i, r in enumerate(rows) if r["direction"] == direction]
            hyps = [rows[i]["hyp"] for i in idx]
            refs = [rows[i]["reference"] for i in idx]
            tok = "zh" if direction == "en2zh" else "13a"
            res["by_direction"][direction] = {
                "n": len(idx),
                "comet": round(sum(cs[i] for i in idx) / max(1, len(idx)), 4),
                "chrf": round(sacrebleu.corpus_chrf(hyps, [refs]).score, 2),
                "bleu": round(sacrebleu.corpus_bleu(hyps, [refs], tokenize=tok).score, 2),
            }
        results[name] = res
        print(json.dumps({name: res}, ensure_ascii=False), flush=True)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
