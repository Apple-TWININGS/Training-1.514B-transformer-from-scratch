# -*- coding: utf-8 -*-
"""英文数学语料：open-web-math（流式，防 OOM：分段重建迭代器）

目标 17 亿字符（约 5 亿 token）。输出 /root/autodl-tmp/_stage_math/owm.jsonl.gz
"""
import gzip
import json
import os
import pathlib
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from datasets import load_dataset  # noqa: E402

OUT = pathlib.Path("/root/autodl-tmp/_stage_math")
OUT.mkdir(parents=True, exist_ok=True)
TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 1_700_000_000
CHUNK = 4000
NAME = "open-web-math/open-web-math"


def main():
    chars, ndoc = 0, 0
    fo = gzip.open(OUT / "owm.jsonl.gz", "wt", encoding="utf-8")
    offset = 0
    while chars < TARGET:
        try:
            ds = load_dataset(NAME, split="train", streaming=True)
        except Exception as e:  # noqa: BLE001
            print("加载失败", type(e).__name__, str(e)[:150], flush=True)
            break
        got = 0
        for i, ex in enumerate(ds):
            if i < offset:
                continue
            t = ex.get("text") or ""
            if len(t) < 500:
                continue
            fo.write(json.dumps({"source": "owm:" + str(ex.get("url", ""))[:80],
                                 "text": t}, ensure_ascii=False) + "\n")
            chars += len(t)
            ndoc += 1
            got += 1
            if got >= CHUNK or chars >= TARGET:
                break
        fo.flush()
        offset += CHUNK
        print(f"  offset={offset} · 本段 {got} · 总 {chars/1e6:.0f}M 字符", flush=True)
        del ds
        if got == 0:
            break
    fo.close()
    p = OUT / "owm.jsonl.gz"
    print(f"完成 {ndoc} 篇 · {chars:,} 字符 · {p.stat().st_size/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
