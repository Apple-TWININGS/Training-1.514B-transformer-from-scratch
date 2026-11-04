"""MNBVC 联合国平行语料 → 预训练分片。

为什么用这个源而不用 OPUS 的 txt.zip
------------------------------------
MNBVC 的这份**段落级已对齐**：每段自带 `zh_text` + `en_text`，
还有 `行号`、`zh_text_md5`、`是否重复`/`是否跨文件重复` 标记。
比从两个平行 txt 文件按行号盲拼可靠得多。

用法
----
    python _ingest_un_parallel.py --target-tokens 1400000000
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import pathlib

import numpy as np
from tokenizers import Tokenizer

SRC = pathlib.Path("/root/autodl-tmp/dl/un_parallel")
OUT = pathlib.Path("/root/autodl-tmp/un_parallel_bins")
TOK = pathlib.Path("/root/autodl-tmp/tokenizer65k/tokenizer.json")
EOS = 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-tokens", type=int, default=1_400_000_000)
    ap.add_argument("--shard-tokens", type=int, default=50_000_000)
    ap.add_argument("--shard-offset", type=int, default=0)
    a = ap.parse_args()

    tk = Tokenizer.from_file(str(TOK))
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(SRC.glob("*.jsonl.gz"))
    print(f"分片 {len(files)} 个 · 目标 {a.target_tokens/1e6:.0f}M token")

    stat = collections.Counter()
    seen_md5: set[str] = set()
    got = 0
    chunks: list[np.ndarray] = []
    buf_tokens = 0
    shard_i = a.shard_offset
    _eos = np.array([EOS], dtype=np.uint16)
    shards: list[tuple[str, int]] = []
    pending: list[str] = []

    def flush() -> None:
        nonlocal shard_i, chunks, buf_tokens
        if not chunks:
            return
        arr = np.concatenate(chunks, dtype=np.uint16)
        shard_i += 1
        p = OUT / f"un_parallel_{shard_i:04d}.bin"
        arr.tofile(p)
        shards.append((p.name, int(arr.size)))
        print(f"  写出 {p.name}: {arr.size:,} token", flush=True)
        chunks.clear()
        buf_tokens = 0

    def drain() -> None:
        nonlocal got, buf_tokens
        if not pending:
            return
        for e in tk.encode_batch(pending):
            if len(e.ids) < 8:
                stat["token太少"] += 1
                continue
            arr = np.asarray(e.ids, dtype=np.uint16)
            chunks.append(arr)
            chunks.append(_eos)          #: 每段一个 EOS，训练按此切文档
            buf_tokens += arr.size + 1
            got += arr.size + 1
            stat["收下"] += 1
            if buf_tokens >= a.shard_tokens:
                flush()
        pending.clear()

    for fi, f in enumerate(files, 1):
        if got >= a.target_tokens:
            break
        n_par = 0
        with gzip.open(f, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if got >= a.target_tokens:
                    break
                try:
                    d = json.loads(line)
                except Exception:
                    stat["坏行"] += 1
                    continue
                if d.get("是否重复文件") or d.get("是否待查文件"):
                    stat["重复/待查文件"] += 1
                    continue
                for p in (d.get("段落") or []):
                    if got >= a.target_tokens:
                        break
                    if p.get("是否重复") or p.get("是否跨文件重复"):
                        stat["重复段"] += 1
                        continue
                    md5 = p.get("zh_text_md5")
                    if md5:
                        if md5 in seen_md5:
                            stat["跨文档重复段"] += 1
                            continue
                        seen_md5.add(md5)
                    zh = (p.get("zh_text") or "").strip()
                    en = (p.get("en_text") or "").strip()
                    #: 两侧都要有，否则不是平行句对
                    if not zh or not en:
                        stat["缺一侧"] += 1
                        continue
                    if not (3 <= len(zh) <= 2000 and 3 <= len(en) <= 4000):
                        stat["长度不合"] += 1
                        continue
                    #: 奇偶交替方向，让模型两边都见
                    text = (f"{en}\n{zh}\n\n" if (len(seen_md5) % 2)
                            else f"{zh}\n{en}\n\n")
                    pending.append(text)
                    n_par += 1
                    if len(pending) >= 4096:
                        drain()
        drain()
        print(f"[{fi}/{len(files)}] {f.name[:26]} · {n_par:,} 段 · 累计 {got/1e6:.1f}M token",
              flush=True)

    flush()
    meta = {"profile": "parallel_zh_en", "tokens": int(got), "segments": int(stat["收下"]),
            "shards": shards, "dropped": dict(stat), "eos": EOS}
    (OUT / "_stat.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n合计 {got:,} token · {stat['收下']:,} 段 · {len(shards)} 分片")
    print(f"剔除 {dict(stat)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
