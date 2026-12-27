# -*- coding: utf-8 -*-
"""GSM8K-CN 评测：中文多步算术，生成后抽最终数字，exact match（支持小数/分数等价）。"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

import torch

sys.path.insert(0, "<HOME>/repo")
sys.path.insert(0, "<HOME>/repo/ops/eval")
import importlib.util

spec = importlib.util.spec_from_file_location("ev610", "<HOME>/repo/ops/eval/_eval610.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

from tokenizers import Tokenizer  # noqa: E402

TOK = "<CKPT_DIR>/tokenizer65k/tokenizer.json"

from _arith_extract import extract_answer, extract_gold  # noqa: E402


def norm_num(s: str) -> str:
    s = s.strip().replace(",", "").replace("，", "")
    m = re.search(r"-?\d+(?:\.\d+)?(?:/\d+)?", s)
    return m.group(0) if m else ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", default="model")
    ap.add_argument("--data", default="<CKPT_DIR>/gsm8k_cn_eval.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=512)
    a = ap.parse_args()
    rows = [json.loads(l) for l in pathlib.Path(a.data).open(encoding="utf-8")]
    tok = Tokenizer.from_file(TOK)
    model = ev.build(a.ckpt)
    ok = 0
    recs = []
    for i, r in enumerate(rows):
        prompt = f"问：{r['q']}\n答："
        ans = ev.gen(model, tok, prompt, max_new=a.max_new)
        got = extract_answer(ans)
        gold = extract_gold(str(r["ans"]))
        good = got != "" and got == gold
        ok += good
        recs.append({"i": i, "q": r["q"], "gold": gold, "got": got, "ok": good, "raw": ans[:800]})
        if (i + 1) % 25 == 0:
            print(f"[{i+1}/{len(rows)}] ok={ok}", flush=True)
    out = {"name": a.name, "n": len(rows), "ok": ok, "rate": ok / max(1, len(rows)), "records": recs}
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"{a.name}: GSM8K-CN {ok}/{len(rows)} = {ok/max(1,len(rows))*100:.1f}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
