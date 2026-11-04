"""中英平行语料 → 预训练 .bin 分片。

语料
----
`/root/autodl-tmp/dl/parallel2/`
  · `en-zh_train-0000*-of-00010.parquet`  UN Parallel Corpus（联合国文件）
  · `nc_en-zh_train-00000-of-00001.parquet`  News Commentary

每条是一个句对，字段形如 `{"translation": {"en": ..., "zh": ...}}`。

怎么变成预训练文本
------------------
平行语料直接喂给语言模型不能只用一侧，**两侧要拼接**，让模型在同一段上下文里
看到两种语言的对齐 —— 这就是"翻译能力"的来源：

    英文句 \n 中文句 \n\n     （正向）
    中文句 \n 英文句 \n\n     （反向，各占一半）

只放一侧等于把平行语料浪费成单语语料。

过滤
----
· 两侧长度 3–400 字符
· 长度比 0.4–2.5（防对不齐）
· 去重（源句 md5）

    python _ingest_parallel.py --target-tokens 420000000
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

SRC = pathlib.Path("/root/autodl-tmp/dl/parallel2")
OUT = pathlib.Path("/root/autodl-tmp/parallel_bins")
TOK = pathlib.Path("/root/autodl-tmp/tokenizer65k/tokenizer.json")
EOS = 1


def pairs_from(p: pathlib.Path):
    """从 parquet 里产出 (en, zh) 句对。

    ⚠️ 2026-11-04：**只取 `translation` 这一列**，不要 `batch.to_pylist()`。
    整批 to_pylist 会把嵌套 struct 全转成 Python dict，277MB 的分片要几分钟；
    只取一列快得多。
    """
    pf = pq.ParquetFile(str(p))
    cols = pf.schema_arrow.names
    col = "translation" if "translation" in cols else None
    for batch in pf.iter_batches(batch_size=8192, columns=[col] if col else None):
        if col:
            for tr in batch.column(0).to_pylist():
                if isinstance(tr, dict):
                    yield tr.get("en"), tr.get("zh")
        else:
            for r in batch.to_pylist():
                yield (r.get("en") or r.get("en_text") or r.get("source"),
                       r.get("zh") or r.get("zh_text") or r.get("target"))


def ok_pair(en: str, zh: str) -> bool:
    if not en or not zh:
        return False
    a, b = en.strip(), zh.strip()
    if not (3 <= len(a) <= 400 and 3 <= len(b) <= 400):
        return False
    ratio = len(a) / max(len(b), 1)
    return 0.4 <= ratio <= 2.5


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-tokens", type=int, default=420_000_000)
    ap.add_argument("--shard-tokens", type=int, default=50_000_000)
    a = ap.parse_args()

    tk = Tokenizer.from_file(str(TOK))
    OUT.mkdir(parents=True, exist_ok=True)

    files = sorted(SRC.glob("en-zh_*.parquet")) + sorted(SRC.glob("nc_*.parquet"))
    print(f"分片 {len(files)} 个 · 目标 {a.target_tokens/1e6:.0f}M token")

    stat = collections.Counter()
    seen: set[str] = set()
    got = 0
    #: ⭐ 2026-11-04 第二处提速：**不要每篇都 np.concatenate**。
    #: `buf = np.concatenate((buf, arr))` 每处理一篇就把整个 buf 重新拷贝，
    #: 一个 50M token 分片要 append 约 20 万次 → 累计 10^12 级元素拷贝。
    #: 实测就是它让 2 个文件跑了 100 分钟（分词本身并不慢）。
    #: 改成 list 攒块，写分片时合并一次：O(n²) → O(n)。
    chunks: list[np.ndarray] = []
    buf_tokens = 0
    shard_i = 0
    shards = []
    _eos = np.array([EOS], dtype=np.uint16)

    def flush() -> None:
        nonlocal shard_i, chunks, buf_tokens
        if not chunks:
            return
        arr = np.concatenate(chunks, dtype=np.uint16)
        shard_i += 1
        p = OUT / f"parallel_zh_en_{shard_i:04d}.bin"
        arr.tofile(p)
        shards.append((p.name, int(arr.size)))
        print(f"  写出 {p.name}: {arr.size:,} token", flush=True)
        chunks.clear()
        buf_tokens = 0

    for fi, f in enumerate(files, 1):
        if got >= a.target_tokens:
            break
        n_pair = 0
        #: 批量分词：逐条 `tk.encode()` 是单线程，`encode_batch` 走 rayon 多核。
        pending_text: list[str] = []

        def drain() -> None:
            nonlocal got, n_pair, buf_tokens
            if not pending_text:
                return
            for e in tk.encode_batch(pending_text):
                if len(e.ids) < 6:
                    stat["token太少"] += 1
                    continue
                arr = np.asarray(e.ids, dtype=np.uint16)
                chunks.append(arr)       #: O(1)，不再拷贝整个 buf
                chunks.append(_eos)      #: ⚠️ 每篇都要带 EOS，否则整片连成一篇
                buf_tokens += arr.size + 1
                got += arr.size + 1
                n_pair += 1
                stat["收下"] += 1
                if buf_tokens >= a.shard_tokens:
                    flush()
            pending_text.clear()

        for en, zh in pairs_from(f):
            if got >= a.target_tokens:
                break
            if not ok_pair(en, zh):
                stat["长度/比例不合"] += 1
                continue
            h = hashlib.md5((en.strip() + "\x00" + zh.strip()).encode()).hexdigest()
            if h in seen:
                stat["重复"] += 1
                continue
            seen.add(h)
            #: 一半正向（en→zh）、一半反向，保持对齐方向均衡
            text = (f"{en.strip()}\n{zh.strip()}\n\n" if (len(seen) % 2)
                    else f"{zh.strip()}\n{en.strip()}\n\n")
            pending_text.append(text)
            if len(pending_text) >= 4096:
                drain()
        drain()
        print(f"[{fi}/{len(files)}] {f.name[:38]} · {n_pair:,} 句对 · 累计 {got/1e6:.1f}M token",
              flush=True)

    if chunks:
        flush()

    meta = {"profile": "parallel_zh_en", "tokens": int(got), "pairs": int(stat["收下"]),
            "shards": shards, "dropped": dict(stat), "eos": EOS}
    (OUT / "_stat.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n合计 {got:,} token · {stat['收下']:,} 句对 · {len(shards)} 分片")
    print(f"剔除 {dict(stat)}")
    print(f"→ {OUT}（{sum(p.stat().st_size for p in OUT.glob('*.bin'))/1e6:.0f} MB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
