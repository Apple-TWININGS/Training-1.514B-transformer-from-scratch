"""把 hf-mirror 下下来的原始语料切成分片 bin（uint16 + EOS=1）。

支持三种落盘格式（下游统一切分片，按 `--tag` 分目录）：
  · parquet  → fineweb-edu / wikipedia（列 `text`）
  · json.gz  → codeparrot-clean（行 JSON 的 `content`）
  · jsonl.zst→ proof-pile-2（行 JSON 的 `text`）

每个数据集有 token 上限（`--cap`），按缺口给，不把盘撑爆。

    python _ingest_dl.py --root /root/autodl-tmp/dl --tok .../tokenizer.json \
        --out /root/autodl-tmp/corpus-v21 --report /root/repo/docs/_ingest_dl.md
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import pathlib
import time

import numpy as np
from tokenizers import Tokenizer

EOS = 1
#: 数据集目录 → (tag, 每个分片最多多少 token, 文本字段候选)
PLAN = {
    "code": ("dl_code", 4_500_000_000, ("content", "text")),
    "math": ("dl_math", 1_000_000_000, ("text", "content")),
    "wiki_zh": ("dl_wiki_zh", 1_000_000_000, ("text",)),
    "fineweb-edu": ("dl_en", 2_000_000_000, ("text",)),
    "textlayer": ("dl_ref", 60_000_000, ("text",)),
}
SHARD_TOK = 200_000_000          #: 单分片 ~400MB（uint16）


def texts_from_txt(path: str, fields: tuple[str, ...]):
    yield pathlib.Path(path).read_text(encoding="utf-8", errors="replace")



def texts_from_parquet(path: str, fields: tuple[str, ...]):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    names = set(pf.schema_arrow.names)
    field = next((f for f in fields if f in names), None)
    if field is None:
        print(f"    [warn] {os.path.basename(path)} 没有 {fields}，跳过")
        return
    for batch in pf.iter_batches(batch_size=2048, columns=[field]):
        for t in batch.column(0).to_pylist():
            if t:
                yield t


def texts_from_json_gz(path: str, fields: tuple[str, ...]):
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            t = next((d.get(f) for f in fields if d.get(f)), None)
            if t:
                yield t


def texts_from_jsonl_zst(path: str, fields: tuple[str, ...]):
    import zstandard as zstd
    dctx = zstd.ZstdDecompressor()
    with open(path, "rb") as raw, dctx.stream_reader(raw) as rd:
        import io
        for line in io.TextIOWrapper(rd, encoding="utf-8", errors="replace"):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            t = next((d.get(f) for f in fields if d.get(f)), None)
            if t:
                yield t


def iter_texts(path: str, fields: tuple[str, ...]):
    if path.endswith(".parquet"):
        return texts_from_parquet(path, fields)
    if path.endswith((".json.gz", ".jsonl.gz")):
        return texts_from_json_gz(path, fields)
    if path.endswith((".jsonl.zst", ".zst")):
        return texts_from_jsonl_zst(path, fields)
    if path.endswith(".txt"):
        return texts_from_txt(path, fields)
    return iter(())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/root/autodl-tmp/dl")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--out", default="/root/autodl-tmp/corpus-v21")
    ap.add_argument("--report", default="/root/repo/docs/_ingest_dl.md")
    a = ap.parse_args()

    tk = Tokenizer.from_file(a.tok)
    root, out = pathlib.Path(a.root), pathlib.Path(a.out)
    done_dirs = {p.name for p in out.iterdir() if p.is_dir()} if out.is_dir() else set()
    rows = []

    for sub, (tag, cap, fields) in PLAN.items():
        files = sorted([f for f in (root / sub).glob("*") if f.is_file()])
        if not files:
            print(f"[{sub}] 没有文件，跳过")
            continue
        d = out / tag
        d.mkdir(parents=True, exist_ok=True)
        fh, shard, si, tot, docs = None, None, 0, 0, 0
        t0 = time.time()
        for f in files:
            if tot >= cap:
                break
            print(f"[{tag}] {f.name} ({f.stat().st_size/1e6:.0f}MB)", flush=True)
            for text in iter_texts(str(f), fields):
                if tot >= cap:
                    break
                ids = tk.encode(text, add_special_tokens=False).ids
                if not ids:
                    continue
                if fh is None or tot - si * SHARD_TOK >= SHARD_TOK:
                    if fh:
                        fh.close()
                    fh = open(d / f"{tag}-{si:03d}.bin", "wb")
                    si += 1
                fh.write(np.asarray(ids, dtype="<u2").tobytes())
                fh.write(np.array([EOS], dtype="<u2").tobytes())
                tot += len(ids)
                docs += 1
            print(f"  累计 {tot/1e9:.3f}B token / {docs:,} 篇  "
                  f"{(time.time()-t0)/60:.1f} 分钟", flush=True)
        if fh:
            fh.close()
        (d / "state.json").write_text(json.dumps(
            {"tag": tag, "docs": docs, "tokens": tot, "shards": si,
             "ts": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False), encoding="utf-8")
        rows.append((tag, docs, tot, si))
        print(f"[{tag}] 完成 {tot/1e9:.3f}B token / {docs:,} 篇 / {si} 片")

    md = ["# 增量语料切分（step 2）", "", "| 目录 | 篇数 | token | 分片 |", "|---|---:|---:|---:|"]
    for tag, docs, tot, si in rows:
        md.append(f"| {tag} | {docs:,} | {tot:,} | {si} |")
    md.append(f"| **合计** | **{sum(r[1] for r in rows):,}** | **{sum(r[2] for r in rows):,}** | "
              f"{sum(r[3] for r in rows)} |")
    pathlib.Path(a.report).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
