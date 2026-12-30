#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Patch an existing 610-v3 answer JSONL into the English-only 610-v3en board.

Only the 6 legacy Indonesian translation items are regenerated (with the same
runner prompt/decoding as _board610_run.py); the other 604 answers are reused.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--replace", default=str(ROOT / "docs/bench/translation_en_replace6.jsonl"))
    a = ap.parse_args()
    os.environ.setdefault("EVAL_DTYPE", "bf16")
    spec = importlib.util.spec_from_file_location("ev610", ROOT / "ops/eval/_eval610.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    ev.EVAL_DTYPE = os.environ.get("EVAL_DTYPE", "bf16")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
    model = ev.build(a.ckpt)
    repl = [json.loads(l) for l in pathlib.Path(a.replace).read_text(encoding="utf-8").splitlines() if l.strip()]
    old = [json.loads(l) for l in pathlib.Path(a.answers).read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = {int(it["id"]) for it in repl}
    kept = [r for r in old if not (r.get("suite") == "supp" and int(r.get("qid", -1)) in ids)]
    new = []
    for it in repl:
        ans = ev.gen(model, tok, f"问：{it['q']}\n答：", max_new=int(it.get("max_tok") or 96))
        new.append({"suite": "supp", "qid": int(it["id"]), "dim": "translation",
                    "q": it["q"], "text": ans})
    rows = kept + new
    pathlib.Path(a.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                                   encoding="utf-8")
    print(f"patched {len(old)} -> {len(rows)} rows ({len(new)} regenerated) -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
