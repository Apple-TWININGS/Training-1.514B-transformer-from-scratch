# -*- coding: utf-8 -*-
"""标识符约束 + 只读执行 的自测（不需要模型，直接拿 hub.db 的 schema）。

跑法：python tests/test_sql_name_mask.py
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ops.sql.name_mask import (SchemaNames, allowed_prefixes,     # noqa: E402
                               current_word, in_identifier_position, post_check)

DB = r"D:\My Works\oss_compliance_hub\data\hub.db"
pytestmark = pytest.mark.skipif(not os.path.exists(DB), reason="本机没有 hub.db（外部仓库数据），跳过 SQL 名称掩码测试")


def test_position_and_word():
    assert in_identifier_position("SELECT ") is True
    assert in_identifier_position("SELECT doc") is True
    assert in_identifier_position("SELECT * FROM documents WHERE ") is True
    assert in_identifier_position("SELECT * FROM documents WHERE id = 1") is False
    assert current_word("SELECT doc") == "doc"


def test_prefix_filtering():
    names = SchemaNames.from_db(DB)
    assert "documents" in names.tables
    #: 输入 "SELECT doc" → 只允许 documents/doc_chunks 这类前缀
    cand = allowed_prefixes("SELECT doc", names)
    assert cand is not None and all(c.startswith("doc") for c in cand), cand[:5]
    #: 不在标识符位置 → 不限制
    assert allowed_prefixes("SELECT * FROM documents WHERE id = 12", names) is None
    #: 输入 "SELECT zzz" → 没有候选（模型不可能再往下写）
    assert allowed_prefixes("SELECT zzz", names) == []


def test_post_check_rejects_hallucination():
    names = SchemaNames.from_db(DB)
    ok, _ = post_check(DB, "SELECT id FROM documents LIMIT 3")
    assert ok
    bad, msg = post_check(DB, "SELECT not_a_column FROM documents LIMIT 3")
    assert not bad and msg


def test_union_of_names_is_small():
    names = SchemaNames.from_db(DB)
    assert 20 <= len(names.tables) <= 200, len(names.tables)
    assert len(names.allnames) < 2000


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  ok  {name}")
            except AssertionError as e:
                fails += 1
                print(f"  FAIL {name}: {e}")
    print("全部通过" if not fails else f"{fails} 个失败")
    sys.exit(1 if fails else 0)
