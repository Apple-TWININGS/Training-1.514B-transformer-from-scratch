# -*- coding: utf-8 -*-
"""造 code_gold 桶：把「真跑通过的仓库代码 + 执行验证题库」重复到 ~2 亿 token（2026-11-14 20:40）

用途：只在 1.5B 的**退火段**（75% 之后）给低权重，当作「代码格式化剂」。
产物：
  /root/autodl-tmp/corpus-v21/code_gold/code_gold-000.bin   （uint16）
  /root/autodl-tmp/corpus-v21/code_gold/state.json
配额与 mix 的改动**不自动应用**，另存成 patch 脚本供重启前执行。
"""
from __future__ import annotations

import io
import json
import pathlib
import random

from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
API = pathlib.Path("/root/autodl-tmp/sft/api_gen")
OUT = pathlib.Path("/root/autodl-tmp/corpus-v21/code_gold")
TARGET_TOKENS = 200_000_000
EOS = 1


def load_rows() -> list[str]:
    """取三类数据的**代码本体**（不要题面），拼成纯代码文本。"""
    texts: list[str] = []

    p = API / "code_repo.jsonl"
    if p.is_file():
        for line in io.open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                texts.append(r["answer"].strip())
    print(f"  code_repo {len(texts)} 条")

    p = API / "code_bank300.jsonl"
    n0 = len(texts)
    if p.is_file():
        for line in io.open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                texts.append(r["answer"].strip())
    print(f"  code_bank300 {len(texts) - n0} 条")

    p = API / "code_textbook.jsonl"
    n0 = len(texts)
    if p.is_file():
        for line in io.open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                texts.append(r["answer"].strip())
    print(f"  code_textbook {len(texts) - n0} 条")
    return texts


def main() -> int:
    tok = Tokenizer.from_file(TOK)
    texts = load_rows()
    #: 去重（同一段代码只留一份，重复靠后面的 round-robin 做）
    uniq = list(dict.fromkeys(texts))
    print(f"去重后 {len(uniq)} 段代码")

    #: 先算一遍总量
    per_copy = 0
    ids_cache = []
    for t in uniq:
        ids = tok.encode(t).ids + [EOS]
        ids_cache.append(ids)
        per_copy += len(ids)
    print(f"一份拷贝 {per_copy:,} token · 目标 {TARGET_TOKENS:,}")

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "code_gold-000.bin"
    written = 0
    total = 0
    import numpy as np
    with out.open("wb") as f:
        while total < TARGET_TOKENS:
            order = list(range(len(ids_cache)))
            random.shuffle(order)
            for i in order:
                arr = np.asarray(ids_cache[i], dtype=np.uint16)
                f.write(arr.tobytes())
                total += len(arr)
                if total >= TARGET_TOKENS:
                    break
    (OUT / "state.json").write_text(json.dumps({"tokens": total, "shards": [out.name],
                                                "source": "code_repo+code_bank300+code_textbook",
                                                "note": "退火期专用，权重 1.0"}, ensure_ascii=False,
                                               indent=1), encoding="utf-8")
    print(f"写出 {out} · {total/1e9:.3f}B token · {out.stat().st_size/1024**2:.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
