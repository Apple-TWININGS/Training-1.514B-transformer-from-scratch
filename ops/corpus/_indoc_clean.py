#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""篇内清洗：删重复句段 + 去噪声行，重写分片。

为什么需要
----------
文档级去重只保证「文档之间不重复」，但**同一本书/同一份法规里**常有大段重复
（页眉页脚残留、目录重复、表格跨页重复）。这些小模型会直接背成"复读机"。

规则
----
1. 按句号/换行切句，长度 ≥20 的句子在**本篇内**出现 ≥2 次 → 只留第一次
2. 噪声行删：纯数字/纯符号、URL、页码、「第X页」、「返回顶部」
3. 清洗后 <200 token 的文档整篇丢
4. 输出到 `<out>/<profile>/<file>.bin`，原目录不动（可对比）

用法
----
    CUDA_VISIBLE_DEVICES="" python _indoc_clean.py --profile books_zh \
        --src /root/autodl-tmp/corpus-v21 --out /root/autodl-tmp/corpus-clean-v2
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
NOISE = re.compile(r"^\s*(?:\d{1,4}|第\s*\d+\s*页|返回顶部|https?://\S+|[^\w\u4e00-\u9fff]{1,10})\s*$")
SPLIT = re.compile(r"(?<=[。！？；\n])")


def clean_doc(text: str) -> str:
    sents = [s.strip() for s in SPLIT.split(text) if s.strip()]
    seen: set[str] = set()
    out: list[str] = []
    for s in sents:
        if NOISE.match(s):
            continue
        key = s if len(s) < 20 else s[:200]
        if len(s) >= 20:
            if key in seen:
                continue
            seen.add(key)
        out.append(s)
    return "".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--src", default="/root/autodl-tmp/corpus-v21")
    ap.add_argument("--out", default="/root/autodl-tmp/corpus-clean-v2")
    ap.add_argument("--min-tokens", type=int, default=200)
    a = ap.parse_args()

    import numpy as np
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(TOK)
    srcs = []
    for root in (pathlib.Path(a.src), pathlib.Path("/root/autodl-tmp/corpus-v20")):
        d = root / a.profile
        if d.is_dir():
            srcs = sorted(d.glob("*.bin"))
            break
    if not srcs:
        print(f"没有分片：{a.profile}")
        return 1

    dst = pathlib.Path(a.out) / a.profile
    dst.mkdir(parents=True, exist_ok=True)
    tot_docs = kept = tin = tout = 0
    for src in srcs:
        data = np.fromfile(src, dtype=np.uint16)
        idx = np.flatnonzero(data == 1)
        prev = 0
        out_ids: list[int] = []
        for i in idx:
            seg = data[prev:i]
            prev = i + 1
            if seg.size < 32:
                continue
            tot_docs += 1
            text = tk.decode(seg.tolist())
            cleaned = clean_doc(text)
            ids = tk.encode(cleaned).ids if cleaned else []
            if len(ids) < a.min_tokens:
                continue
            out_ids.extend([1] + ids)
            kept += 1
            tin += int(seg.size)
            tout += len(ids)
        (dst / src.name).write_bytes(np.asarray(out_ids, dtype=np.uint16).tobytes())
        print(f"  {src.name}: 累计 {kept:,}/{tot_docs:,} 篇 · "
              f"token {tin/1e6:.1f}M → {tout/1e6:.1f}M", flush=True)

    st = {"profile": a.profile, "docs_in": tot_docs, "docs_out": kept,
          "tokens_in": tin, "tokens_out": tout,
          "ratio": round(tout / max(tin, 1), 4)}
    (dst / "state.json").write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{a.profile}: {tot_docs:,} → {kept:,} 篇 · token {tin/1e6:.1f}M → {tout/1e6:.1f}M"
          f"（{tout / max(tin, 1):.1%}）→ {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
