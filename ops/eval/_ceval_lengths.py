# -*- coding: utf-8 -*-
"""Local (CPU, tokenizer only) prompt-length audit for C-Eval val, 0-shot and 5-shot."""
from __future__ import annotations

import json
import pathlib
import sys

import pandas as pd
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _ceval_lib as L  # noqa: E402

OUT = ROOT / "metrics" / "ceval_v16_20261221"
DATA = OUT / "ceval-exam"


def main() -> int:
    tok = Tokenizer.from_file(str(ROOT / "tokenizer65k" / "tokenizer.json"))
    m = json.loads((OUT / "data_manifest.json").read_text(encoding="utf-8"))
    subs = sorted(m["subjects"])
    lens0, lens5, worst = [], [], []
    for s in subs:
        cn = m["subjects"][s]["cn_name"]
        val = pd.read_parquet(DATA / s / "val-00000-of-00001.parquet")
        dev = pd.read_parquet(DATA / s / "dev-00000-of-00001.parquet")
        demos = [r for _, r in dev.iterrows()][:5]
        for _, r in val.iterrows():
            n0 = len(tok.encode(L.render_prompt(r, cn, ())).ids)
            n5 = len(tok.encode(L.render_prompt(r, cn, demos)).ids)
            lens0.append(n0)
            lens5.append(n5)
            if n0 > 1900 or n5 > 1900:
                worst.append((s, n0, n5))
    def stat(xs):
        xs = sorted(xs)
        return {"min": xs[0], "p50": xs[len(xs) // 2], "p95": xs[int(len(xs) * .95)],
                "max": xs[-1], "n_gt_2048": sum(1 for x in xs if x > 2048),
                "n_gt_4090": sum(1 for x in xs if x > 4090)}
    res = {"n": len(lens0), "zero_shot": stat(lens0), "five_shot": stat(lens5),
           "worst": sorted(worst, key=lambda t: -t[2])[:12]}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    (OUT / "prompt_length_audit.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
