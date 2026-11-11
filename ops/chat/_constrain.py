# -*- coding: utf-8 -*-
"""约束解码（结构化输出）：让模型只能生成合法 JSON（2026-11-11）

背景：DeepSeek 在 DeepInfer 里把「结构化输出」列为生产特性。我们工业场景（合同要素抽取、
制度问答）用 prompt 写「请输出 JSON」并不可靠 —— 模型会漏括号、加解释、把数字写成中文。

本模块提供**词表级 token mask**：
  1. `JsonGrammar(keys=[...])` 定义目标 JSON（固定键顺序 + 每键值类型）
  2. `TokenMasker(grammar, tokenizer)` 把「当前状态」映射成词表上的布尔掩码
  3. 解码时 `logits[~mask] = -inf`

状态机（字符级）：
  PH_OPEN  --'{'--> PH_KEY --"key":--> PH_STR_OPEN --'"'--> PH_STR_BODY --'"'--> PH_AFTER
                                  \\-> PH_VALUE (num/bool/list) --','/'}'--> PH_AFTER
  PH_AFTER --','--> PH_KEY（下一个键）   --'}'--> PH_DONE（仅最后一个键之后）

细节约定（每一条都是被自测打出来的）：
  · 空白：允许出现在 '{' 后、键前后、值前；**数字/布尔一旦开始，空白即表示该值结束**
  · 数字只认 ASCII `0-9 . + -`（`isdigit()` 会把全角 ９ 和上标 ² 也算进来）
  · 布尔按 true/false 前缀逐字匹配
  · 字符串允许空串；不支持嵌套对象
"""
from __future__ import annotations

from dataclasses import dataclass

PH_OPEN = 0
PH_KEY = 1
PH_VALUE = 2
PH_AFTER = 3
PH_DONE = 4
PH_STR_OPEN = 5
PH_STR_BODY = 6

TYPES = ("str", "num", "bool", "list")
NUM_CHARS = "0123456789.-+"
WORD_TRUE = "true"
WORD_FALSE = "false"


@dataclass(frozen=True)
class State:
    phase: int
    ki: int
    off: int
    aux: int = 0        # bool 取值：0=true / 1=false
    depth: int = 0      # list 嵌套深度（只允许一层）


def _bucket(n: int) -> int:
    if n < 8:
        return n
    if n < 512:
        return 8 + (n - 8) // 8
    return 999


class JsonGrammar:
    def __init__(self, keys):
        for name, t in keys:
            if t not in TYPES:
                raise ValueError(f"不支持的类型 {t}")
            if not name.replace("_", "").isalnum():
                raise ValueError(f"键名只允许字母数字下划线: {name}")
        self.keys = list(keys)

    def start(self) -> State:
        return State(PH_OPEN, 0, 0)

    #: ── 状态转移 ────────────────────────────────────────
    def step(self, st: State, text: str):
        for ch in text:
            st = self._char(st, ch)
            if st is None:
                return None
        return st

    def _char(self, st: State, ch: str):
        ph = st.phase
        if ph == PH_OPEN:
            if ch == "{":
                return State(PH_KEY, 0, 0)
            return st if ch.isspace() else None

        if ph == PH_KEY:
            if not self.keys:
                return State(PH_DONE, 0, 0) if ch == "}" else None
            if ch.isspace():
                return st
            target = '"' + self.keys[st.ki][0] + '":'
            if st.off < len(target) and ch == target[st.off]:
                off = st.off + 1
                if off < len(target):
                    return State(PH_KEY, st.ki, off)
                t = self.keys[st.ki][1]
                return State(PH_STR_OPEN if t == "str" else PH_VALUE, st.ki, 0)
            return None

        if ph == PH_STR_OPEN:
            if ch == '"':
                return State(PH_STR_BODY, st.ki, 0)
            return st if ch.isspace() else None

        if ph == PH_STR_BODY:
            if ch == '"':
                return State(PH_AFTER, st.ki, 0)
            return State(PH_STR_BODY, st.ki, _bucket(st.off + 1))

        if ph == PH_VALUE:
            return self._value(st, ch)

        if ph == PH_AFTER:
            if ch == ",":
                if st.ki + 1 >= len(self.keys):
                    return None
                return State(PH_KEY, st.ki + 1, 0)
            if ch == "}":
                if st.ki + 1 < len(self.keys):
                    return None
                return State(PH_DONE, st.ki, 0)
            return st if ch.isspace() else None

        return st if ch.isspace() else None          #: PH_DONE

    def _value(self, st: State, ch: str):
        t = self.keys[st.ki][1]
        if t == "num":
            if st.off == 0:
                if ch.isspace():
                    return st
                if ch == "0":
                    return State(PH_VALUE, st.ki, 1, 1)      #: aux=1 表示「首位是 0」
                if ch in "123456789-+":
                    return State(PH_VALUE, st.ki, 1, 0)
                return None
            if ch in NUM_CHARS:
                if st.aux == 1 and ch.isdigit():
                    return None                              #: 不许 03 / 007 这种前导零
                if ch == ".":
                    return State(PH_VALUE, st.ki, _bucket(st.off + 1), 0)
                return State(PH_VALUE, st.ki, _bucket(st.off + 1), st.aux)
            return self._close(st, ch)

        if t == "bool":
            word = WORD_TRUE if st.aux == 0 else WORD_FALSE
            if st.off == 0:
                if ch.isspace():
                    return st
                if ch == "t":
                    return State(PH_VALUE, st.ki, 1, 0)
                if ch == "f":
                    return State(PH_VALUE, st.ki, 1, 1)
                return None
            if st.off < len(word) and ch == word[st.off]:
                off = st.off + 1
                return State(PH_VALUE, st.ki, off, st.aux)
            if st.off == len(word):
                return self._close(st, ch)
            return None

        if t == "list":
            if st.off == 0:
                if ch.isspace():
                    return st
                #: off=1 表示已看到 '['；depth=1 表示列表还开着
                return State(PH_VALUE, st.ki, 1, 0, 1) if ch == "[" else None
            if ch == "[" and st.depth == 0:
                return State(PH_VALUE, st.ki, _bucket(st.off + 1), st.aux, 1)
            if ch == "]":
                return State(PH_VALUE, st.ki, _bucket(st.off + 1), st.aux, max(0, st.depth - 1))
            if st.depth > 0 and (ch in ',"' or ch.isalnum() or ch in " -_./"):
                return State(PH_VALUE, st.ki, _bucket(st.off + 1), st.aux, st.depth)
            return self._close(st, ch)

        return None                                   #: str 走 PH_STR_*

    def _close(self, st: State, ch: str):
        if st.off == 0:
            return None
        if st.depth != 0:                             # list 未闭合
            return None
        if ch == ",":
            if st.ki + 1 >= len(self.keys):
                return None
            return State(PH_KEY, st.ki + 1, 0)
        if ch == "}":
            if st.ki + 1 < len(self.keys):
                return None
            return State(PH_DONE, st.ki, 0)
        #: 值后面出现空白 = 这个值结束了（否则会变成 `81 13744724` 这种非法数字）
        return State(PH_AFTER, st.ki, 0) if ch.isspace() else None

    #: ── 判定 ────────────────────────────────────────────
    def finished(self, st: State) -> bool:
        return st.phase == PH_DONE

    def can_end(self, st: State) -> bool:
        if st.phase == PH_DONE:
            return True
        return st.phase == PH_AFTER and st.ki + 1 >= len(self.keys)


class TokenMasker:
    """把「词表里哪些 token 在当前状态合法」缓存成布尔向量。"""

    def __init__(self, grammar: JsonGrammar, tok):
        self.g = grammar
        self.tok = tok
        self._pieces = None
        self._cache: dict = {}

    def _decode_all(self):
        vocab = self.tok.get_vocab_size()
        out = []
        for i in range(vocab):
            try:
                out.append(self.tok.decode([i]))
            except Exception:
                out.append("")
        return out

    def mask(self, st: State):
        import numpy as np
        hit = self._cache.get(st)
        if hit is not None:
            return hit
        if self._pieces is None:
            self._pieces = self._decode_all()
        m = np.zeros(len(self._pieces), dtype=bool)
        for i, s in enumerate(self._pieces):
            if s and self.g.step(st, s) is not None:
                m[i] = True
        self._cache[st] = m
        return m

    @property
    def cached_states(self) -> int:
        return len(self._cache)
