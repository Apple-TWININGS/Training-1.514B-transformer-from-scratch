# -*- coding: utf-8 -*-
"""Pack chat SFT rows into fixed-length token blocks (no padding waste).

Usage:
  python make_packed_data.py --model /root/autodl-tmp/qwen3-32b \
     --src /root/autodl-tmp/sft_data/train_chat.jsonl \
     --out /root/autodl-tmp/sft_data/packed_2048.bin --seq 2048
Writes uint16 token blocks + sibling .meta.json.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
from transformers import AutoTokenizer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/qwen3-32b")
    ap.add_argument("--src", default="/root/autodl-tmp/sft_data/train_chat.jsonl")
    ap.add_argument("--out", default="/root/autodl-tmp/sft_data/packed_2048.bin")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--max-rows", type=int, default=0)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    eos = tok.eos_token_id
    seq = a.seq
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    buf: list[int] = []
    blocks = 0
    total_tokens = 0
    rows = 0
    with open(a.src, encoding="utf-8") as f, open(out, "wb") as g:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            text = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
            ids = tok(text, truncation=True, max_length=seq)["input_ids"]
            if not ids:
                continue
            ids = ids + [eos]
            buf.extend(ids)
            total_tokens += len(ids)
            rows += 1
            while len(buf) >= seq:
                block = np.asarray(buf[:seq], dtype=np.int32)
                g.write(block.tobytes())
                del buf[:seq]
                blocks += 1
            if a.max_rows and rows >= a.max_rows:
                break
        if buf:
            pad = [eos] * (seq - len(buf))
            block = np.asarray(buf + pad, dtype=np.int32)
            g.write(block.tobytes())
            blocks += 1
    meta = {"seq": seq, "blocks": blocks, "rows": rows, "tokens": total_tokens,
            "path": str(out), "dtype": "int32"}
    pathlib.Path(str(out) + ".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(json.dumps(meta, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
