# -*- coding: utf-8 -*-
"""从 SQLite 库读 schema，给约束解码用（只读）。

只做两件事：
  · `introspect(path)` → {表: [列...]}（+ 每列是否像枚举）
  · `trie(名字们)` → 字符前缀匹配器（约束解码在字符级走它）

不做任何写入，也不碰 -wal/-shm。
"""
from __future__ import annotations

import sqlite3


def connect_ro(path: str) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def introspect(path: str) -> dict[str, list[str]]:
    con = connect_ro(path)
    cur = con.cursor()
    tables = [r[0] for r in cur.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' "
        "AND name NOT LIKE '%_fts_%' ORDER BY name")]
    out = {}
    for t in tables:
        cols = [r[1] for r in cur.execute(f'PRAGMA table_info("{t}")')]
        out[t] = cols
    con.close()
    return out


def enum_values(path: str, table: str, col: str, limit: int = 12) -> list[str]:
    """取某列的高频取值（给「= 'xxx'」这类条件做候选）。"""
    con = connect_ro(path)
    try:
        rows = con.execute(
            f'SELECT "{col}" FROM "{table}" WHERE "{col}" IS NOT NULL '
            f'GROUP BY "{col}" ORDER BY COUNT(*) DESC LIMIT {limit}').fetchall()
    except Exception:
        rows = []
    con.close()
    return [str(r[0]) for r in rows if r[0] is not None]


class Trie:
    """字符前缀匹配：`advance(ch)` 返回新节点或 None。"""

    def __init__(self, words):
        self.root = {}
        for w in words:
            node = self.root
            for ch in w:
                node = node.setdefault(ch, {})
            node["$"] = True

    def start(self):
        return self.root

    def advance(self, node, ch):
        if node is None:
            return None
        return node.get(ch)

    def is_word(self, node) -> bool:
        return bool(node) and node.get("$") is True

    def words(self) -> list[str]:
        out, stack = [], [("", self.root)]
        while stack:
            prefix, node = stack.pop()
            for ch, nxt in node.items():
                if ch == "$":
                    out.append(prefix)
                else:
                    stack.append((prefix + ch, nxt))
        return sorted(out)


def sample_schema(path: str, max_cols: int = 8) -> str:
    """给人看的一行摘要，方便写进 prompt。"""
    sch = introspect(path)
    lines = []
    for t, cols in sch.items():
        lines.append(f"{t}({', '.join(cols[:max_cols])})")
    return "\n".join(lines)
