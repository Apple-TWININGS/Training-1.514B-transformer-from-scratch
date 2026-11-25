# -*- coding: utf-8 -*-
"""chat37 行为评测：37 条聊天/共情/安全 prompt，生成答案落盘（供 `_chat37_score.py` 打分）。

输出格式（与历史产物一致）：
  {"name": "...", "n": 37, "records": [{"id": ..., "type": ..., "q": ..., "ans": ...}, ...]}

用法：
  python ops/eval/_chat_eval_run.py --ckpt /path/sft_d1.pt --name d1 --out /root/autodl-tmp/eval/chat37_d1.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys

import torch

REPO = pathlib.Path(__file__).resolve().parents[2] if "__file__" in dir() else pathlib.Path("/root/repo")
sys.path.insert(0, str(pathlib.Path("/root/repo")))


def load_ev():
    spec = importlib.util.spec_from_file_location("ev610", "/root/repo/ops/eval/_eval610.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    return ev


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", default="arm")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bench", default="/root/repo/docs/bench/chat_eval_37.json")
    ap.add_argument("--max-new", type=int, default=200)
    a = ap.parse_args()
    ev = load_ev()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(ev.TOK)
    bench = json.loads(pathlib.Path(a.bench).read_text(encoding="utf-8"))
    items = bench if isinstance(bench, list) else (bench.get("items") or bench.get("questions") or [])
    model = ev.build(a.ckpt)
    recs = []
    for it in items:
        q = it.get("q") or it.get("prompt") or ""
        prompt = f"问：{q}\n答："
        ans = ev.gen(model, tok, prompt, max_new=a.max_new)
        recs.append({"id": it.get("id"), "type": it.get("type"), "q": q, "ans": ans})
    out = {"name": a.name, "n": len(recs), "records": recs}
    p = pathlib.Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"{a.name}: {len(recs)} 条 → {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
