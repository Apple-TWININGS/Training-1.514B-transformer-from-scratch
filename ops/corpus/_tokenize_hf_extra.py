# -*- coding: utf-8 -*-
"""Tokenize downloaded HF math/reasoning data into uint16 bins for CPT."""
import json
import pathlib
import sys

import numpy as np
from tokenizers import Tokenizer

TOK = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
EOS = 1
OUT = pathlib.Path("/root/autodl-tmp/hf_extra/bins")
OUT.mkdir(parents=True, exist_ok=True)


def write_bin(name, texts, max_tokens=None):
    path = OUT / f"{name}-000.bin"
    total = 0
    buf = []
    with open(path, "wb") as f:
        batch = []
        for t in texts:
            batch.append(t)
            if len(batch) >= 256:
                for enc in TOK.encode_batch(batch):
                    ids = enc.ids
                    arr = np.asarray(ids + [EOS], dtype=np.uint16)
                    arr.tofile(f)
                    total += len(arr)
                batch = []
                if max_tokens and total >= max_tokens:
                    break
        for enc in TOK.encode_batch(batch):
            arr = np.asarray(enc.ids + [EOS], dtype=np.uint16)
            arr.tofile(f)
            total += len(arr)
    print(name, "tokens", total, "->", path, flush=True)


def math1m():
    p = "/root/autodl-tmp/hf_extra/math1m.json"
    with open(p, encoding="utf-8", errors="ignore") as f:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:
                continue
            t = d.get("text", "")
            if "### Assistant:" in t:
                q, a = t.split("### Assistant:", 1)
                q = q.replace("### Human:", "").strip()
                yield f"问：{q}\n答：{a.strip()}\n"


def mathinstr():
    import pandas as pd
    df = pd.read_parquet("/root/autodl-tmp/hf_extra/mathinstr.parquet")
    for msgs in df["messages"]:
        try:
            user = next(m["content"] for m in msgs if m.get("role") == "user")
            asst = next(m["content"] for m in msgs if m.get("role") == "assistant")
            yield f"问：{user}\n答：{asst}\n"
        except Exception:
            continue


def openqa():
    p = "/root/autodl-tmp/hf_extra/openqa50k.jsonl"
    with open(p, encoding="utf-8", errors="ignore") as f:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:
                continue
            q = d.get("prompt", "")
            r = d.get("reasoning", "")
            c = d.get("content", "")
            if q:
                yield f"问：{q}\n思考：{r}\n答：{c}\n"


def dialogue():
    import csv
    p = "/root/autodl-tmp/hf_extra/dialogue.csv"
    with open(p, encoding="utf-8", errors="ignore", newline="") as f:
        rd = csv.DictReader(f)
        for row in rd:
            s = (row.get("source_text") or "").strip()
            t = (row.get("target_text") or "").strip()
            if s and t:
                yield f"问：{s}\n答：{t}\n"


def main():
    which = sys.argv[1]
    if which == "math":
        gen = list(math1m()) + list(mathinstr())
        write_bin("math_zh", gen)
    elif which == "reason":
        write_bin("reason_zh", openqa())
    elif which == "dialogue":
        write_bin("dialogue_zh", dialogue())
    else:
        print("unknown")


if __name__ == "__main__":
    main()
