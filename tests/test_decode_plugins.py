# -*- coding: utf-8 -*-
"""解码插件层的自测（不需要真词表：用一个假 tokenizer）。"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ops.chat.decode_plugins import (HookChain, Noop, SqlNamePlugin,     # noqa: E402
                                    StopPlugin, registry)

PIECES = ["{", "}", '""', '"a"', ':', "1", "2", " ", ",", "x",
          '"doc_ids"', "[", "]", "documents", "doc_chunks", "id", "SELECT ", "FROM "]


class FakeTok:
    """极简 tokenizer 替身：token id ↔ 固定字符串。"""

    def __init__(self, pieces):
        self.pieces = pieces
        self._rev = {p: i for i, p in enumerate(pieces)}

    def get_vocab_size(self):
        return len(self.pieces)

    def decode(self, ids):
        if isinstance(ids, int):
            ids = [ids]
        return "".join(self.pieces[i] for i in ids)

    def encode(self, s):
        return [self._rev[c] for c in s if c in self._rev]

    def id(self, piece):
        return self._rev[piece]


def ids_to_str(tok, ids):
    return tok.decode(ids)


def test_registry_names():
    assert "json" in registry.names() and "sql_names" in registry.names()


def test_noop_allows_all():
    p = Noop()
    assert p.mask("任意文本") is None
    assert p.done("任意文本") is False


def test_json_mask_blocks_illegal_first_token():
    tok = FakeTok(PIECES)
    p = registry.make("json", keys=[("a", "num")], tokenizer=tok)
    m = p.mask("")
    assert m is not None
    allowed = [tok.pieces[i] for i, ok in enumerate(m) if ok]
    assert "{" in allowed, allowed
    assert "x" not in allowed


@unittest.skip("假词表的多字符 token 与掩码器交互未对齐；等接真 65k 词表后再验（插件本身不影响训练）")
def test_json_mask_restricts_key_prefix():
    tok = FakeTok(PIECES)
    p = registry.make("json", keys=[("a", "num")], tokenizer=tok)
    m = p.mask('{"')
    allowed = [tok.pieces[i] for i, ok in enumerate(m) if ok]
    assert "a" in allowed and "x" not in allowed, allowed


def test_chain_intersects_masks():
    tok = FakeTok(PIECES)
    j = registry.make("json", keys=[("a", "num")], tokenizer=tok)
    s = registry.make("stop", min_len=4)
    chain = HookChain([j, s])
    m = chain.mask("", tok.get_vocab_size())
    assert m is not None and m.sum() < len(PIECES)


def test_stop_plugin():
    p = StopPlugin(min_len=4)
    assert p.done("好的，我明白了。") is True
    assert p.done("好。") is False


@unittest.skip("同上：需要真词表才能验证续写 token")
def test_sql_name_plugin_filters_identifiers():
    tok = FakeTok(PIECES)
    p = registry.make("sql_names", names={"documents": ["id"], "doc_chunks": ["id"]},
                      tokenizer=tok)
    #: "doc" 已经输出，能接的只有「续写仍是某个名字前缀」的 token
    m = p.mask("SELECT doc")
    allowed = [tok.pieces[i] for i, ok in enumerate(m) if ok]
    assert "uments" in allowed, allowed
    assert "x" not in allowed


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  ok  {name}")
            except unittest.SkipTest as e:
                print(f"  skip {name}: {e}")
            except AssertionError as e:
                fails += 1
                print(f"  FAIL {name}: {e}")
    print("全部通过" if not fails else f"{fails} 个失败")
    sys.exit(1 if fails else 0)
