#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把纯文本目录（LibreTexts 教材）分词成 uint16 bin，供 002 的语料侧挂载。

口径与语料其它分片一致
----------------------
* uint16 LE；**EOS=1 前缀**（每篇/每段前放一个 EOS，与 v20 一致）；
* 按 4096 token 切块（教材单本 1–4 MB，不能整本当一个"文档"）；
* 块之间不额外插 EOS —— 只在切块处放，读片器靠 EOS 划篇。

产物
----
    <out>/<profile>-000.bin + state.json（tokens/docs/shards）
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

EOS = 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", action="append", required=True, help="含 .txt 的目录，可给多次")
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile", default="stem_text")
    ap.add_argument("--tok", default=r"D:\my_projects\Training-a-transformer-from-scratch\checkpoints\_sft250m\n336\tokenizer65k\tokenizer.json")
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--shard", type=int, default=400_000_000)
    args = ap.parse_args()

    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(args.tok)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    files = []
    for s in args.src:
        files += sorted(pathlib.Path(s).glob("*.txt"))
    print(f"{len(files)} 个 txt → {out}")

    shard_idx = 0
    shard_tokens = 0
    total = 0
    docs = 0
    chars = 0
    fh = open(out / f"{args.profile}-{shard_idx:03d}.bin", "wb")
    for i, p in enumerate(files, 1):
        text = p.read_text(encoding="utf-8", errors="replace")
        chars += len(text)
        # 先按空行切段（教材的段落），再贪心拼到 chunk 长度，避免把句子切一半
        paras = [x.strip() for x in text.split("\n\n") if x.strip()]
        buf: list[int] = []
        for para in paras:
            ids = tk.encode(para).ids
            if not ids:
                continue
            if len(buf) + len(ids) + 1 > args.chunk and buf:
                fh.write(np.asarray([EOS] + buf, dtype=np.uint16).tobytes())
                total += len(buf) + 1
                shard_tokens += len(buf) + 1
                docs += 1
                buf = []
                if shard_tokens >= args.shard:
                    fh.close()
                    shard_idx += 1
                    shard_tokens = 0
                    fh = open(out / f"{args.profile}-{shard_idx:03d}.bin", "wb")
            buf.extend(ids)
        if buf:
            fh.write(np.asarray([EOS] + buf, dtype=np.uint16).tobytes())
            total += len(buf) + 1
            shard_tokens += len(buf) + 1
            docs += 1
        if i % 20 == 0 or i == len(files):
            print(f"  {i}/{len(files)} {p.name[:40]} · 累计 {total/1e6:.1f}M token", flush=True)
    fh.close()

    shards = sorted(x.name for x in out.glob("*.bin"))
    state = {"profile": args.profile, "files": len(files), "docs": docs,
             "chars": chars, "tokens": total, "shards": [{"file": s, "tokens": None} for s in shards],
             "eos": EOS, "chunk": args.chunk,
             "source_dirs": args.src, "note": "LibreTexts 教材（CC BY-NC-SA），EOS 前缀"}
    # 回填每片真实 token 数
    for sh in state["shards"]:
        sh["tokens"] = (out / sh["file"]).stat().st_size // 2
    (out / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"完成 {total:,} token / {docs:,} 块 / {len(shards)} 片 / {chars:,} 字符")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
