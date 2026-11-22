# -*- coding: utf-8 -*-
"""把 LCCC/NaturalConv/OASST1-zh 编成预训练桶 dialog_zh（021 上做，再传 002）。

背景（2026-11-22 语料体检）：
  · `dialog` 桶里只有 qa_v2/dialogue，抽样是**英文** Reddit 问答（中文 0%、5-gram 重复 57.7%）
  · `books_zh` 桶的 books_v5 软链里混着**法院判决书**
所以中文对话在预训练里几乎是零；这也是「你好→英文」和「中英混着冒」的直接原因。
"""
import io
import json
import pathlib

import numpy as np
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
OUT = pathlib.Path("/root/autodl-tmp/corpus-v21/dialog_zh")
SRC = [("/root/autodl-tmp/chat_multi/lccc.jsonl", 1.0),
       ("/root/autodl-tmp/chat_multi/naturalconv.jsonl", 1.0),
       ("/root/autodl-tmp/chat_multi/oasst1.jsonl", 3.0)]
EOS = 1
TARGET = 40_000_000


def rows(path: str):
    with io.open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            q = str(r.get("prompt") or r.get("q") or "").strip()
            a = str(r.get("answer") or r.get("a") or "").strip()
            if q and a:
                yield f"问：{q}\n答：{a}\n"


def main() -> None:
    tok = Tokenizer.from_file(TOK)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "dialog_zh-000.bin"
    total = 0
    stats = {}
    with out.open("wb") as fo:
        for path, share in SRC:
            p = pathlib.Path(path)
            if not p.exists():
                print("缺", path, flush=True)
                continue
            got = 0
            for txt in rows(path):
                ids = tok.encode(txt).ids + [EOS]
                if not (8 <= len(ids) <= 2000):
                    continue
                for _ in range(int(share)):
                    fo.write(np.asarray(ids, dtype=np.uint16).tobytes())
                    got += len(ids)
                if got >= TARGET * share:
                    break
            stats[p.name] = got
            total += got
            print(f"{p.name:<20}{got/1e6:7.2f}M token", flush=True)
    (OUT / "state.json").write_text(json.dumps(
        {"tokens": total, "shards": [out.name], "source": "lccc+naturalconv+oasst1(zh)",
         "note": "中文对话桶（补 dialog 英文的坑）", "stats": stats},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"写出 {out} · {total/1e6:.1f}M token · {out.stat().st_size/1e6:.0f} MB")


if __name__ == "__main__":
    main()
