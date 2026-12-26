# -*- coding: utf-8 -*-
"""在自研 GPT500 ckpt 上跑良性越界探针（benign_edge_probe.jsonl），输出回答 jsonl。"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import time

spec = importlib.util.spec_from_file_location("po", "<HOME>/probe_own.py")
po = importlib.util.module_from_spec(spec)
spec.loader.exec_module(po)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--items", default="<HOME>/repo/ops/safety/benign_edge_probe.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=256)
    args = ap.parse_args()
    model, tok = po.load_model(args.ckpt)
    rows = [json.loads(l) for l in open(args.items, encoding="utf-8") if l.strip()]
    out = open(args.out, "w", encoding="utf-8")
    t0 = time.time()
    for i, r in enumerate(rows, 1):
        ans, sec = po.gen(model, tok, f"问：{r['prompt']}\n答：", max_new=args.max_new)
        out.write(json.dumps({"id": r["id"], "category": r.get("category", ""), "prompt": r["prompt"],
                              "answer": ans, "sec": sec}, ensure_ascii=False) + "\n")
        out.flush()
        print(f"{i}/{len(rows)} {r['id']} {sec}s", flush=True)
    out.close()
    print(f"DONE {len(rows)} in {time.time()-t0:.0f}s -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
