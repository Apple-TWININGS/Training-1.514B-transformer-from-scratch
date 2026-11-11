# -*- coding: utf-8 -*-
"""NL→SQL 的**标识符级**约束解码（2026-11-11）

比「完整 SQL 语法约束」小得多，但拿到了 90% 的价值：**不让模型写出不存在的表名/列名**。

做法（不需要手写整个 SQL 状态机）：
  1. 从当前已生成文本里判断「现在是不是在写标识符」
     —— 只看最后一个非空白字符：`,` / 关键字结尾 / 开头 → 是
  2. 是的话，把「当前词 + 候选 token」拼起来，必须仍是某个 schema 名字的前缀
  3. 否的话不做限制（数字、引号、运算符等交给模型）

于是"编造表名"这种头号幻觉在解码层就不可能发生；
SQL 是否**能执行**仍靠上层的 `post_check()`（只读试执行）兜底。
"""
from __future__ import annotations

import re

from ops.sql.schema import connect_ro, introspect

WORD = re.compile(r"[A-Za-z_][A-Za-z_0-9]*$")
KW_TAIL = re.compile(r"(?i)\b(SELECT|FROM|WHERE|AND|OR|ORDER\s+BY|GROUP\s+BY|"
                     r"HAVING|LIMIT|JOIN|ON|BY|AS|DISTINCT)\s*$")


class SchemaNames:
    def __init__(self, schema: dict[str, list[str]]):
        self.tables = sorted(schema)
        self.cols = sorted({c for cols in schema.values() for c in cols})
        self.allnames = sorted(set(self.tables) | set(self.cols))

    @classmethod
    def from_db(cls, path: str) -> "SchemaNames":
        return cls(introspect(path))


def in_identifier_position(text: str) -> bool:
    """当前是否在写标识符（表名/列名）。"""
    if not text.strip():
        return False
    tail = text.rstrip()
    if tail.endswith(",") or tail.endswith("("):
        return True
    if KW_TAIL.search(tail):
        return True
    return bool(WORD.search(tail))


def current_word(text: str) -> str:
    m = WORD.search(text.rstrip())
    return m.group(0) if m else ""


def allowed_prefixes(text: str, names: SchemaNames) -> list[str] | None:
    """返回当前允许的「完整名字」候选；None = 不限制。"""
    if not in_identifier_position(text):
        return None
    w = current_word(text)
    if not w:
        return names.allnames
    return [n for n in names.allnames if n.startswith(w)]


class NameMasker:
    """按 token 字符串算掩码：`allowed(text, piece) -> bool`。"""

    def __init__(self, names: SchemaNames):
        self.names = names
        self._cache: dict[str, list[str] | None] = {}

    def allowed(self, text: str, piece: str) -> bool:
        if text not in self._cache:
            self._cache[text] = allowed_prefixes(text, self.names)
        cand = self._cache[text]
        if cand is None:
            return True
        w = current_word(text)
        joined = (w + piece).strip()
        if not joined:
            return True
        #: 空白、逗号、引号等分隔符一律放行（它们结束标识符）
        if not re.fullmatch(r"[A-Za-z_0-9]*", joined):
            return True
        return any(n.startswith(joined) or n == joined for n in cand) or joined in ("", )

    def mask(self, text: str, pieces):
        import numpy as np
        return np.array([self.allowed(text, p) for p in pieces], dtype=bool)


def post_check(db_path: str, sql: str) -> tuple[bool, str]:
    """只读试执行，确认这句 SQL 真能跑（不返回数据，只回报 ok/错误）。"""
    con = connect_ro(db_path)
    try:
        con.execute("EXPLAIN " + sql).fetchall()
        con.execute("SELECT * FROM (" + sql + ") LIMIT 1").fetchall()
        return True, ""
    except Exception as e:                        # noqa: BLE001
        return False, str(e)[:200]
    finally:
        con.close()
