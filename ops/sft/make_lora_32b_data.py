# -*- coding: utf-8 -*-
"""Convert cleaned SFT rows into Qwen chat-format jsonl for 32B LoRA.

Usage: python make_lora_32b_data.py --src cleaned.jsonl --out train.jsonl [--max-rows N]
"""
from __future__ import annotations

import argparse
import json
import pathlib

SYSTEM = "你是企业风控合规审计助手。回答要严谨、克制、有依据；不确定时明确说明，不要编造。"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/root/autodl-tmp/sft_data/cleaned.jsonl")
    ap.add_argument("--out", default="/root/autodl-tmp/sft_data/train_chat.jsonl")
    ap.add_argument("--max-rows", type=int, default=0)
    a = ap.parse_args()
    src = pathlib.Path(a.src)
    dst = pathlib.Path(a.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    chars = 0
    with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as g:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            prompt = (r.get("prompt") or "").strip()
            answer = (r.get("answer") or "").strip()
            if len(prompt) < 5 or len(answer) < 5:
                continue
            row = {
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": answer},
                ],
                "tag": r.get("tag", ""),
                "src": r.get("src", ""),
            }
            g.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
            chars += len(prompt) + len(answer)
            if a.max_rows and n >= a.max_rows:
                break
    print(json.dumps({"rows": n, "chars": chars, "out": str(dst)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
