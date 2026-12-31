#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate answers for the 65 new general140_v25 items only.

The 610-v2 board already has answers for the 470 core + 75 retained v24 items;
for 610-v3 we only need the 65 new_v25 items. Prompt/decoding mirrors
ops/eval/_board610_run.py exactly: ``问：{q}\n答：``, greedy, max_new from max_tok.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import sys
import time

import torch

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
spec = importlib.util.spec_from_file_location("ev610", REPO / "ops/eval/_eval610.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    from tokenizers import Tokenizer
    model = ev.build(a.ckpt)
    tok = Tokenizer.from_file(ev.TOK)
    items = [json.loads(l) for l in (REPO / "docs/bench/general140_v25.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    items = [it for it in items if it.get("source") == "new_v25"]
    if a.limit:
        items = items[: a.limit]
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with out.open("w", encoding="utf-8") as f:
        for i, it in enumerate(items, 1):
            ans = ev.gen(model, tok, f"问：{it['q']}\n答：", max_new=int(it.get("max_tok") or 96))
            f.write(json.dumps({"qid": int(it["id"]), "q": it["q"], "text": ans,
                                "dim": it.get("dim"), "cls": it.get("cls")},
                               ensure_ascii=False) + "\n")
            if i % 10 == 0:
                print(f"  {i}/{len(items)} · {time.time() - t0:.0f}s", flush=True)
    print(json.dumps({"ckpt": os.path.basename(a.ckpt), "rows": len(items),
                      "out": str(out), "secs": round(time.time() - t0, 1)},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
