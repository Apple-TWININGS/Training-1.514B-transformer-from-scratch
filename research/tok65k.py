# -*- coding: utf-8 -*-
"""65k 分词器的统一入口（给 modern 架构的 SFT / 评测用）。

为什么单独写：`research.sample.resolve_tokenizer(meta)` 是按**老 line 的 meta 字段**
（`tokenizer_name` / `corpus` / `corpus_version`）去找 `corpus/<名>/tokenized-<版本>/...` 的产物；
而 `pretrain500` 这条线的 checkpoint 只记了语料目录，分词器实际就一份：
`corpus-65k/manifest.json` 里的 `tokenizer` 字段指向的 `tokenizer.json`（md5 d35c19...）。

所以这里按"**manifest → 常见路径 → 报错说清缺什么**"的顺序找，并给一个最小 bundle 适配层。
"""
from __future__ import annotations

import json
import pathlib


class Bundle:
    """最小适配：encode / decode / eos_id / vocab_size —— 和旧 bundle 的接口一致。"""

    def __init__(self, tok, eos_id: int):
        self.tok = tok
        self.eos_id = eos_id
        self.vocab_size = tok.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)


def find_tokenizer(hint: str | None = None) -> pathlib.Path:
    cands = []
    if hint:
        cands.append(pathlib.Path(hint))
    cands += [pathlib.Path("/root/autodl-tmp/tokenizer65k/tokenizer.json"),
              pathlib.Path("/root/autodl-tmp/tok65k/tokenizer.json")]
    for corpus in ("/root/autodl-tmp/corpus-65k", "corpus-65k"):
        man = pathlib.Path(corpus) / "manifest.json"
        if man.is_file():
            try:
                cands.append(pathlib.Path(json.loads(man.read_text(encoding="utf-8"))["tokenizer"]))
            except Exception:                      # noqa: BLE001
                pass
    for p in cands:
        if p.is_file():
            return p
    raise SystemExit("✗ 找不到 65k 分词器：需要在盒子上放 /root/autodl-tmp/tokenizer65k/tokenizer.json"
                     "（md5 d35c190f4e43d3ce8c15b1fb470ddb77）")


def load(hint: str | None = None, eos_id: int = 1) -> Bundle:
    from tokenizers import Tokenizer
    p = find_tokenizer(hint)
    return Bundle(Tokenizer.from_file(str(p)), eos_id)
