# -*- coding: utf-8 -*-
"""长文桶过滤/扩量（2026-11-26）：books_zh 扩量 + ultrafine_zh 清洗。

背景（见 docs/scaling/长文桶治理-20261126.md）：
  · books_zh 只有 23M token（太小、技术书混杂 30% ASCII），decay 权重却 4.0；
  · ultrafine_zh 1.06B token，但 decay 权重仅 0.3，且混入大量农业/地方统计长尾。

做法：按 <|eos|>(id=1) 切文档，逐文档做规则过滤后写回 u16 token 流；
      books_zh2 = books_zh(全保留) + books_v5 中文 + guten_books 中文；
      ultrafine_clean = ultrafine_zh 过滤（CJK/ASCII/数字/URL/长度/去重）。
用法：
  python ops/data/_build_longform_buckets.py --what books --out /root/autodl-tmp/corpus-v23/books_zh2
  python ops/data/_build_longform_buckets.py --what ultrafine --out /root/autodl-tmp/corpus-v23/ultrafine_clean
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import pathlib
import re

import numpy as np
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
EOS = 1
ROOT = pathlib.Path("/root/autodl-tmp/corpus-v21")
URL = re.compile(r"https?://|www\.", re.I)
CODE = re.compile(r"\{\s*$|\}\s*$|\bdef\s+\w+\(|\bimport\s+\w+|\bclass\s+\w+", re.M)


def _tok() -> Tokenizer:
    return Tokenizer.from_file(TOK)


def doc_ok(text: str, *, cjk_min: float, ascii_max: float, digit_max: float,
           url_max: int, min_chars: int, code_max: int) -> tuple[bool, dict]:
    n = len(text)
    if n < min_chars:
        return False, {"reason": "short"}
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    ascii_ch = sum(1 for ch in text if ord(ch) < 128)
    digit = sum(1 for ch in text if ch.isdigit())
    urls = len(URL.findall(text))
    codes = len(CODE.findall(text))
    stats = {"cjk": cjk / n, "ascii": ascii_ch / n, "digit": digit / n, "url": urls, "code": codes}
    ok = (stats["cjk"] >= cjk_min and stats["ascii"] <= ascii_max
          and stats["digit"] <= digit_max and urls <= url_max and codes <= code_max)
    return ok, stats


def filter_file(args: tuple) -> tuple[str, int, int, int]:
    path, out_dir, mode = args
    tok = _tok()
    arr = np.fromfile(str(path), dtype=np.uint16)
    # 切文档（EOS 分隔），不足 min 的尾部忽略
    idx = np.flatnonzero(arr == EOS)
    if idx.size == 0:   # 无 EOS 分隔的原始 token 流：按 2048 token 固定窗当文档
        idx = np.arange(min(2048, arr.size), arr.size, 2048)
    out_paths = []
    kept_tokens = 0
    kept_docs = 0
    dropped_tokens = 0
    seen: set[str] = set()
    chunk: list[np.ndarray] = []
    if mode == "books":
        kw = dict(cjk_min=0.50, ascii_max=0.30, digit_max=0.20, url_max=2, min_chars=150, code_max=2)
    else:
        kw = dict(cjk_min=0.60, ascii_max=0.25, digit_max=0.15, url_max=0, min_chars=200, code_max=0)
    prev = 0
    for end in idx:
        ids = arr[prev:end + 1]
        prev = end + 1
        if ids.size < 50:
            continue
        text = tok.decode(ids.tolist())
        ok, _st = doc_ok(text, **kw)
        if ok and mode != "books":
            h = hashlib.md5(text[:160].encode("utf-8", "ignore")).hexdigest()
            if h in seen:
                ok = False
            seen.add(h)
        if ok:
            chunk.append(ids)
            kept_tokens += ids.size
            kept_docs += 1
        else:
            dropped_tokens += ids.size
        if len(chunk) >= 2000:      # 每 2000 篇落一个分片
            out = pathlib.Path(out_dir) / f"{path.stem}_{len(out_paths):03d}.bin"
            np.concatenate(chunk).astype(np.uint16).tofile(str(out))
            out_paths.append(str(out))
            chunk = []
    if chunk:
        out = pathlib.Path(out_dir) / f"{path.stem}_{len(out_paths):03d}.bin"
        np.concatenate(chunk).astype(np.uint16).tofile(str(out))
    return path.name, kept_tokens, kept_docs, dropped_tokens


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["books", "ultrafine"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    if a.what == "books":
        for d in ["books_zh", "books_v5", "guten_books"]:
            for p in sorted((ROOT / d).glob("*.bin")):
                if p.is_file() and p.stat().st_size > 1_000_000:
                    jobs.append((p.resolve(), out, "books"))
    else:
        for p in sorted((ROOT / "ultrafine_zh").glob("*.bin")):
            if p.is_file() and p.stat().st_size > 1_000_000:
                jobs.append((p.resolve(), out, "ultrafine"))
    print(f"{a.what}: {len(jobs)} 个文件 → {out}", flush=True)
    totals = [0, 0, 0]
    with mp.Pool(a.workers) as pool:
        for name, kept, docs, dropped in pool.imap_unordered(filter_file, jobs):
            totals[0] += kept
            totals[1] += docs
            totals[2] += dropped
            print(f"  {name}: kept {kept/1e6:.1f}M tok / {docs} docs（丢 {dropped/1e6:.1f}M）", flush=True)
    print(f"合计：保留 {totals[0]/1e6:.1f}M token / {totals[1]} docs；丢弃 {totals[2]/1e6:.1f}M token",
          flush=True)
    (out / "_summary.json").write_text(json.dumps(
        {"what": a.what, "kept_tokens": totals[0], "kept_docs": totals[1], "dropped_tokens": totals[2]},
        ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
