# -*- coding: utf-8 -*-
"""通用 profile 编码器（在 019 / b1b 上跑）。

输入：gzip jsonl，每行 {"source": "...", "text": "..."}
输出：<out>/<profile>.bin（uint16 LE，每篇末尾补 EOS=1）+ manifest.json

四断言（不过就**不写 manifest、不 replace**）：
  1. 文件字节 == token 数 × 2
  2. EOS 个数 == 保留篇数
  3. 末 token == 1
  4. token 数 == Σ(len(ids)+1)（边写边加，与落盘对账）

第五项（与已知真值对账）：
  - 篇数 == 源行数 − 被过滤的短篇
  - 若给了 --expect-tokens，则必须相等（重跑同一份数据时用）

写法：先写 .tmp，四断言全过才 os.replace；单进程串行（规矩 4）。
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pathlib
import sys
import time

import numpy as np
from tokenizers import Tokenizer

TOK_PATH = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
VOCAB = 65536
EOS = 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--profile", required=True)
    ap.add_argument("--min-chars", type=int, default=40)
    ap.add_argument("--max-chars", type=int, default=20000, help="超长单篇先切段")
    ap.add_argument("--expect-tokens", type=int, default=None)
    ap.add_argument("--tok", default=TOK_PATH)
    a = ap.parse_args()

    tok = Tokenizer.from_file(a.tok)
    out_dir = pathlib.Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / f"{a.profile}.bin"
    tmp = out_dir / f"{a.profile}.bin.tmp"

    t0 = time.time()
    n_lines = 0
    n_kept = 0          #: 段数（每段落一个 EOS，落盘原子单位）
    docs_kept = 0       #: 源文档数（一篇超长会切多段）
    n_dropped_short = 0
    n_dropped_bad = 0
    tokens = 0
    chars = 0
    eos_written = 0
    h = hashlib.sha256()

    with open(tmp, "wb") as fo, gzip.open(a.jsonl, "rt", encoding="utf-8") as fi:
        buf = bytearray()
        for line in fi:
            line = line.strip()
            if not line:
                continue
            n_lines += 1
            try:
                d = json.loads(line)
                text = d["text"]
            except Exception:
                n_dropped_bad += 1
                continue
            if not isinstance(text, str):
                n_dropped_bad += 1
                continue
            text = text.strip()
            #: 字面特殊 token 先打散 —— 否则 tokenizers 会把它编码成 id 1，
            #: 文件里凭空多出 EOS（2026-10-26 实证：my_docs 2 篇讲 tokenizer 的文档）
            for _k, _v in (("<|pad|>", "<pad>"), ("<|eos|>", "<eos>"),
                           ("<|user|>", "<user>"), ("<|assistant|>", "<assistant>")):
                if _k in text:
                    text = text.replace(_k, _v)
            if len(text) < a.min_chars:
                n_dropped_short += 1
                continue
            # 超长篇按 max_chars 切段（尊重段落边界优先）
            pieces = []
            if len(text) <= a.max_chars:
                pieces = [text]
            else:
                cur = []
                curlen = 0
                for para in text.split("\n"):
                    pl = len(para) + 1
                    if curlen + pl > a.max_chars and cur:
                        pieces.append("\n".join(cur))
                        cur, curlen = [], 0
                    if pl > a.max_chars:  # 单段就超长，硬切
                        for i in range(0, len(para), a.max_chars):
                            pieces.append(para[i:i + a.max_chars])
                    else:
                        cur.append(para)
                        curlen += pl
                if cur:
                    pieces.append("\n".join(cur))

            if pieces:
                docs_kept += 1
            for piece in pieces:
                ids = tok.encode(piece, add_special_tokens=False).ids
                if not ids:
                    continue
                if max(ids) >= VOCAB:
                    raise SystemExit(f"token id {max(ids)} >= vocab {VOCAB}")
                arr = np.asarray(ids, dtype=np.uint16)
                buf += arr.tobytes()
                buf += np.asarray([EOS], dtype=np.uint16).tobytes()
                tokens += len(ids) + 1
                chars += len(piece)
                eos_written += 1
                n_kept += 1
            if len(buf) >= 64 * 1024 * 1024:
                fo.write(buf)
                h.update(buf)
                buf = bytearray()
        if buf:
            fo.write(buf)
            h.update(buf)
        fo.flush()
        os.fsync(fo.fileno())

    size = tmp.stat().st_size
    # ── 四断言 ──────────────────────────────────────────────
    ok = True
    if size != tokens * 2:
        print(f"❌ 断言1 size {size:,} != tokens*2 {tokens*2:,}")
        ok = False
    # 回读 EOS 计数 + 末 token（分块，别 memmap）
    eos_cnt = 0
    last = None
    with open(tmp, "rb") as f:
        while True:
            b = f.read(64 * 1024 * 1024)
            if not b:
                break
            arr = np.frombuffer(b, dtype=np.uint16)
            eos_cnt += int(np.count_nonzero(arr == EOS))
            last = int(arr[-1])
    if eos_cnt != n_kept:
        print(f"❌ 断言2 EOS {eos_cnt:,} != 篇数 {n_kept:,}")
        ok = False
    if last != EOS:
        print(f"❌ 断言3 末 token {last} != EOS")
        ok = False
    # ── 第五项：与源对账 ────────────────────────────────────
    if n_lines != docs_kept + n_dropped_short + n_dropped_bad:
        print(f"❌ 断言5 源行 {n_lines} != 文档 {docs_kept} + 丢 {n_dropped_short}+{n_dropped_bad}")
        ok = False
    if a.expect_tokens is not None and tokens != a.expect_tokens:
        print(f"❌ 断言5 token {tokens:,} != 期望 {a.expect_tokens:,}")
        ok = False

    if not ok:
        print("❌ 断言未过 → 不 replace、不写 manifest")
        return 1

    os.replace(tmp, bin_path)
    man = {
        "profile": a.profile,
        "train_tokens": tokens,
        "docs": docs_kept,
        "segments": n_kept,
        "chars": chars,
        "source_lines": n_lines,
        "dropped_short": n_dropped_short,
        "dropped_bad": n_dropped_bad,
        "shards": [{"file": bin_path.name, "tokens": tokens, "bytes": size}],
        "sha256": h.hexdigest(),
        "eos": EOS,
        "vocab_size": VOCAB,
        "tokenizer": a.tok,
        "min_chars": a.min_chars,
        "max_chars": a.max_chars,
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"✅ {a.profile}: {tokens:,} token · {n_kept:,} 篇 · {chars:,} 字符 · "
          f"{size/1e6:.1f} MB · {man['seconds']}s")
    print(f"   EOS {eos_cnt:,} == 篇数 · 末 token {last} · sha256 {h.hexdigest()[:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
