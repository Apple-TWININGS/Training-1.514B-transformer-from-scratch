# -*- coding: utf-8 -*-
"""统一的分词入口（2026-11-11）

为什么要有这一层：我们踩过两类坑
  ① 500M 用 char 分词、336M 用 XL BPE、1.5B 用 65k —— 一个模型一套编码，比较和蒸馏时容易混；
  ② 训练、评测、web 服务各自调 `tokenizers` 库，EOS 处理与「什么时候停」写了好几遍，
     出现过「评测按句号停、服务按 EOS 停」这种不一致。

所以：**所有**编码/解码都走这里。它只做四件事：
  · encode(text) -> ids        （不自动加 BOS，训练脚本自己控制）
  · decode(ids) -> text
  · is_stop(text) -> bool      （句末标点；服务端用它决定是否停在句子上）
  · eos() -> int               （65k 词表的 EOS=1）

注意：不同模型的词表不同，**必须显式传 tokenizer 路径**，不提供全局默认。
"""
from __future__ import annotations

import pathlib

TOK65K = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
EOS65K = 1
STOP_CHARS = "。！？…；\n"


class Unified:
    def __init__(self, path: str = TOK65K, eos: int = EOS65K):
        from tokenizers import Tokenizer
        p = pathlib.Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"找不到分词器: {path}")
        self.path = str(p)
        self.tok = Tokenizer.from_file(str(p))
        self.eos_id = eos
        self.vocab = self.tok.get_vocab_size()

    #: ── 编解码 ──────────────────────────────────────────
    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        return self.tok.encode(text, add_special_tokens=allow_special).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self.tok.encode_batch(texts)]

    def decode(self, ids) -> str:
        return self.tok.decode(list(int(i) for i in ids), skip_special_tokens=True)

    def decode_batch(self, batch) -> list[str]:
        return self.tok.decode_batch([[int(i) for i in b] for b in batch])

    #: ── 停止判定 ────────────────────────────────────────
    def is_stop(self, text: str, min_len: int = 8) -> bool:
        """生成侧「该不该停」。与 webchat 的 ENDERS 同口径：够长且落在句末标点。"""
        t = text.rstrip()
        return len(t) >= min_len and t[-1:] in STOP_CHARS

    def is_eos(self, token_id: int) -> bool:
        return int(token_id) == self.eos_id

    def __repr__(self):
        return f"Unified(path={self.path}, vocab={self.vocab}, eos={self.eos_id})"


def get(path: str = TOK65K) -> Unified:
    """带进程内缓存（同一路径只加载一次，4 MB 词表加载约 60 ms）。"""
    global _CACHE
    if path not in _CACHE:
        _CACHE[path] = Unified(path)
    return _CACHE[path]


_CACHE: dict[str, Unified] = {}
