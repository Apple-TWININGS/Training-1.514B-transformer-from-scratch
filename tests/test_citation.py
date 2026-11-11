# -*- coding: utf-8 -*-
"""RAG 引用式回答的自测：形状约束 + id 集合校验。"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ops.chat.citation import extract_ids, grammar, prompt, validate   # noqa: E402


def test_grammar_accepts_valid_shape():
    g = grammar()
    doc = '{"answer": "出差需提前三个工作日申请。", "doc_ids": ["12"], "regulation_ids": ["7"]}'
    st = g.start()
    for ch in doc:
        st = g.step(st, ch)
        assert st is not None, ch
    assert g.finished(st)


def test_validate_catches_fake_ids():
    ok, issues = validate('{"answer": "x", "doc_ids": ["12", "99"], "regulation_ids": ["7"]}',
                          doc_ids=["12"], reg_ids=["7"])
    assert not ok and any("99" in i for i in issues), issues


def test_validate_rejects_empty_answer():
    ok, issues = validate('{"answer": "   ", "doc_ids": [], "regulation_ids": []}',
                          doc_ids=[], reg_ids=[])
    assert not ok and any("answer" in i for i in issues)


def test_extract_ids_from_freetext():
    d, r = extract_ids("参考 [doc 12] 与 [reg 7]，另外 [doc A3] 也提到了")
    assert d == ["12", "A3"] and r == ["7"]


def test_prompt_mentions_json_and_ids():
    p = prompt("出差几天前申请？", [("12", "制度原文……")], [("7", "印尼法规……")])
    assert "JSON" in p and "[doc 12]" in p and "[reg 7]" in p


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
