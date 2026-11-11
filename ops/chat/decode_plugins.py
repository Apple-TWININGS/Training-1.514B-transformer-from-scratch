# -*- coding: utf-8 -*-
"""解码插件层（2026-11-11）

把「约束解码」从各个业务脚本里抽出来，做成**可插拔的解码插件**：

    ┌─────────────┐   logits   ┌──────────────────┐   masked logits   ┌────────┐
    │  模型 forward │ ────────> │  DecodePlugin 链  │ ───────────────> │ 采样/贪心 │
    └─────────────┘            └──────────────────┘                   └────────┘

一个插件只需要回答两件事：
  · `mask(text_so_far) -> np.ndarray[bool] | None`   （None = 不限制）
  · `done(text_so_far) -> bool`                      （是否该停）

多个插件用 `HookChain` 串起来：掩码取**交集**，`done` 取**或**。
每个插件都用 `reset()` 清状态，因此同一个实例可以在多轮对话里复用。

内置四种（覆盖我们已有的需求）：

| 名字 | 作用 | 依赖 |
|---|---|---|
| `noop` | 不限制 | — |
| `json` | 只能生成合法 JSON（固定键序） | `ops.chat._constrain.JsonGrammar` |
| `sql_names` | 表名/列名只能来自 schema | `ops.sql.name_mask` |
| `stop` | 命中句末标点就停 | — |

注册表用法：

    from ops.chat.decode_plugins import registry
    plugin = registry.make("json", keys=[("answer", "str"), ("doc_ids", "list")])
    text = generate(model, tok, prompt, plugins=[plugin])
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np


class DecodePlugin:
    name = "base"

    def reset(self) -> None:
        pass

    def mask(self, text: str):
        """返回布尔向量（True=允许）或 None（不限制）。"""
        return None

    def done(self, text: str) -> bool:
        return False

    def __repr__(self):
        return f"<{self.name}>"


#: ── 内置插件 ──────────────────────────────────────────────
class Noop(DecodePlugin):
    name = "noop"


class JsonPlugin(DecodePlugin):
    """只能生成合法 JSON（固定键序 + 值类型）。"""

    name = "json"

    def __init__(self, keys, tokenizer):
        from ops.chat._constrain import JsonGrammar, TokenMasker
        self.g = JsonGrammar(keys)
        self.mk = TokenMasker(self.g, tokenizer)
        self.tokenizer = tokenizer

    def mask(self, text: str):
        st = self.g.start()
        for ch in text:
            st = self.g.step(st, ch)
            if st is None:
                return None          #: 已经不合法的前缀 → 不额外限制（由上层兜底）
        return self.mk.mask(st)

    def done(self, text: str) -> bool:
        try:
            json.loads(text)
            return True
        except Exception:
            return False


class StopPlugin(DecodePlugin):
    """命中句末标点且长度够就停。"""

    name = "stop"
    CHARS = "。！？…\n"

    def __init__(self, min_len: int = 16):
        self.min_len = min_len

    def done(self, text: str) -> bool:
        t = text.rstrip()
        return len(t) >= self.min_len and t[-1:] in self.CHARS


class SqlNamePlugin(DecodePlugin):
    """正在写标识符时，只允许能构成 schema 名字前缀的 token。"""

    name = "sql_names"

    def __init__(self, names, tokenizer):
        from ops.sql.name_mask import NameMasker, SchemaNames
        self.names = names if isinstance(names, SchemaNames) else SchemaNames(names)
        self.mk = NameMasker(self.names)
        self.tokenizer = tokenizer
        self._pieces = None

    def _decode(self):
        if self._pieces is None:
            v = self.tokenizer.get_vocab_size()
            self._pieces = [self.tokenizer.decode([i]) for i in range(v)]
        return self._pieces

    def mask(self, text: str):
        from ops.sql.name_mask import allowed_prefixes
        cand = allowed_prefixes(text, self.names)
        if cand is None:
            return None
        pieces = self._decode()
        return np.array([self.mk.allowed(text, p) for p in pieces], dtype=bool)

    def done(self, text: str) -> bool:
        return text.rstrip().endswith(";")


#: ── 组合与注册表 ──────────────────────────────────────────
@dataclass
class HookChain:
    plugins: list = field(default_factory=list)

    def reset(self):
        for p in self.plugins:
            p.reset()

    def mask(self, text: str, vocab: int):
        out = None
        for p in self.plugins:
            m = p.mask(text)
            if m is None:
                continue
            m = np.asarray(m, dtype=bool)
            if m.shape[0] != vocab:
                continue                      #: 词表不一致的插件跳过（防误接）
            out = m if out is None else (out & m)
        return out

    def done(self, text: str) -> bool:
        return any(p.done(text) for p in self.plugins)


class Registry:
    def __init__(self):
        self._f = {}

    def register(self, name, fn):
        self._f[name] = fn
        return fn

    def make(self, name, **kw):
        if name not in self._f:
            raise KeyError(f"未注册的解码插件: {name}（已有 {sorted(self._f)}）")
        return self._f[name](**kw)

    def names(self):
        return sorted(self._f)


registry = Registry()
registry.register("noop", lambda **_: Noop())
registry.register("json", lambda keys, tokenizer, **_: JsonPlugin(keys, tokenizer))
registry.register("sql_names", lambda names, tokenizer, **_: SqlNamePlugin(names, tokenizer))
registry.register("stop", lambda min_len=16, **_: StopPlugin(min_len))
