# -*- coding: utf-8 -*-
"""把「下了但没进桶」的 Belle 多轮对话编成 dialog 分片（2026-11-24）。

背景
----
`dialog_zh3/state.json` 写着 per_src 只有 lccc（269 万轮 / 120M token）——
Belle 的 945MB `multiturn_chat_0.8M.json` **根本没进桶**。dialog 配额 0.81B，
池子只有 0.143B，所以采样器要过 5.6 遍。

这个脚本只做增量：写成**新分片** `dialog_zh3-1xx.bin`，采样器每块重新 glob，
正在跑的 run 会直接吃到；不改、不覆盖任何现有分片。

清洗（用户 2026-11-24 要求）
----------------------------
1. 纯笑/高笑密度：一条对话里「哈」字占比 > 12% 或整轮就是「哈哈哈哈」→ 丢。
2. 隐私：手机号 / 18 位身份证 / 邮箱 / 银行卡 → 整条丢（不是脱敏后保留，
   因为预训练不该学这些数字的形状）。
3. 去重：sha1（本批内）。
4. 语言：CJK 占比 < 0.3、长度 < 20 或 > 2000 字符 → 丢。
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import pathlib
import re
import time

import numpy as np
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
OUT = pathlib.Path("/root/autodl-tmp/corpus-v21/dialog_zh3")
SRC = pathlib.Path("/root/autodl-tmp/_dl/multiturn_chat_0.8M.json")
EOS = 1

CJK = re.compile(r"[\u4e00-\u9fff]")
CJK_SPACE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")
PHONE = re.compile(r"1[3-9]\d{9}")
IDCARD = re.compile(r"\b\d{17}[\dXx]\b")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
CARD = re.compile(r"\b\d{16,19}\b")
LAUGH = re.compile(r"哈{2,}|嘿嘿|233")
SPACE = re.compile(r"\s+")

seen: set[str] = set()


def clean_conversation(ins: str) -> str | None:
    turns = []
    for line in str(ins).split("\n"):
        line = line.strip()
        if line.startswith("Human:"):
            turns.append("问：" + line[6:].strip())
        elif line.startswith("Assistant:"):
            turns.append("答：" + line[10:].strip())
    return _finish(turns)


def clean_lccc(obj) -> str | None:
    """LCCC：一行是 list[str]，偶数位问、奇数位答。"""
    if not isinstance(obj, list) or len(obj) < 2:
        return None
    turns = []
    for i, u in enumerate(obj):
        u = str(u).strip()
        if not u:
            return None
        turns.append(("问：" if i % 2 == 0 else "答：") + u)
    return _finish(turns)


def _finish(turns: list[str]) -> str | None:
    if len(turns) < 2:
        return None
    #: LCCC 是空格分词的：去掉汉字之间的空格，否则 tokenizer 会把「这个 手表」切成带空格的形状
    for i, t in enumerate(turns):
        turns[i] = CJK_SPACE.sub("", t)
    #: 助手纯笑/近乎纯笑：整条丢（V9 的「对坏消息笑」就是从这种数据学来的）
    for t in turns:
        if t.startswith("答：") and LAUGH.search(t) and len(LAUGH.sub("", t[2:])) < 6:
            return None
    text = " ".join(turns)
    text = SPACE.sub(" ", text).strip()
    if not (20 <= len(text) <= 2000):
        return None
    cjk = len(CJK.findall(text))
    if cjk / max(len(text), 1) < 0.3:
        return None
    #: 高笑密度：整段里「哈」字占比
    if text.count("哈") / max(len(text), 1) > 0.08:
        return None
    if LAUGH.search(text) and len(LAUGH.sub("", text)) < 12:
        return None
    #: 隐私：整条丢
    if PHONE.search(text) or IDCARD.search(text) or EMAIL.search(text) or CARD.search(text):
        return None
    h = hashlib.sha1(text.encode("utf-8")).hexdigest()
    if h in seen:
        return None
    seen.add(h)
    return text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--target-tokens", type=int, default=150_000_000)
    ap.add_argument("--limit", type=int, default=0, help=">0 时只处理这么多行（调试）")
    ap.add_argument("--format", choices=["belle", "lccc"], default="belle")
    ap.add_argument("--skip-rows", type=int, default=0, help="跳过前 N 行（LCCC 续编用）")
    ap.add_argument("--shard", default="dialog_zh3-100.bin")
    a = ap.parse_args()

    tok = Tokenizer.from_file(TOK)
    out_dir = pathlib.Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / a.shard
    if path.exists():
        raise SystemExit(f"❌ {path} 已存在，换 --shard 名，别覆盖正在读的分片")

    n_line = n_keep = 0
    n_tok = 0
    t0 = time.time()
    opener = gzip.open if str(a.src).endswith(".gz") else open
    with opener(a.src, "rt", encoding="utf-8", errors="ignore") as f, open(path, "wb") as fo:
        for line in f:
            n_line += 1
            if a.skip_rows and n_line <= a.skip_rows:
                continue
            if a.limit and n_line > a.skip_rows + a.limit:
                break
            try:
                obj = json.loads(line)
            except Exception:
                continue
            text = (clean_lccc(obj) if a.format == "lccc"
                    else clean_conversation(obj.get("instruction") or ""))
            if not text:
                continue
            ids = tok.encode(text).ids
            if len(ids) < 8:
                continue
            if n_tok + len(ids) + 1 > a.target_tokens:
                break
            np.asarray(ids + [EOS], dtype=np.uint16).tofile(fo)
            n_tok += len(ids) + 1
            n_keep += 1
            if n_keep % 50_000 == 0:
                print(f"  已写 {n_keep:,} 条 / {n_tok/1e6:.1f}M token · "
                      f"{n_line:,} 行 · {time.time()-t0:.0f}s", flush=True)

    print(f"✓ {a.shard}: {n_keep:,} 条 / {n_tok/1e6:.1f}M token（读 {n_line:,} 行）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
