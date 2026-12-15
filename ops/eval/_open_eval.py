# -*- coding: utf-8 -*-
"""开放题评测（open20 / open20-v2）：同 ckpt 逐题生成。

用法：
  python ops/eval/_open_eval.py --ckpt /root/autodl-tmp/ckpt.pt \
      --questions docs/bench/open20_v2.jsonl --out out.jsonl --name arm
题面沿用旧 open20 脚本：`问题：{q}\n答`（max_new 取题面 max_tok，默认 220）。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys

import torch

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
spec = importlib.util.spec_from_file_location("ev610", REPO / "ops/eval/_eval610.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--questions", default=str(REPO / "docs/bench/open20_v2.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--max-new", type=int, default=220)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    model = ev.build(a.ckpt)
    tok = Tokenizer.from_file(ev.TOK)
    items = []
    for line in pathlib.Path(a.questions).read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(json.loads(line))
    if a.limit:
        items = items[:a.limit]
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    name = a.name or pathlib.Path(a.ckpt).stem
    with out.open("w", encoding="utf-8") as f:
        for it in items:
            q = it.get("q") or it.get("question") or ""
            ans = ev.gen(model, tok, "问题：" + q + "\n答",
                         max_new=int(it.get("max_tok") or a.max_new))
            rec = {"model": name, "q": q, "a": ans.strip()}
            if it.get("id") is not None:
                rec["id"] = it["id"]
            if it.get("dim"):
                rec["dim"] = it["dim"]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{name}] {q[:24]} -> {len(ans)}", flush=True)
    print("DONE", out, len(items), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
