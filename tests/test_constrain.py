# -*- coding: utf-8 -*-
"""约束解码自测：不依赖模型，用「字符自带」模拟 token 流，验证语法不放行非法串。

跑法：
    python -m pytest tests/test_constrain.py -q
或直接：
    python tests/test_constrain.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ops.chat._constrain import JsonGrammar          # noqa: E402

KEYS = [("合同名称", "str"), ("金额", "num"), ("是否含违约金", "bool")]


def feed(grammar, text):
    st = grammar.start()
    for ch in text:
        st2 = grammar.step(st, ch)
        if st2 is None:
            return None
        st = st2
    return st


def test_valid_document_accepted():
    g = JsonGrammar(KEYS)
    doc = '{"合同名称": "天然气采购合同", "金额": 1234567.89, "是否含违约金": true}'
    st = feed(g, doc)
    assert st is not None and g.finished(st)
    assert json.loads(doc)["金额"] == 1234567.89


def test_wrong_key_order_rejected():
    g = JsonGrammar(KEYS)
    bad = '{"金额": 1, "合同名称": "x", "是否含违约金": true}'
    assert feed(g, bad) is None


def test_trailing_extra_text_rejected():
    g = JsonGrammar(KEYS)
    ok = '{"合同名称": "x", "金额": 1, "是否含违约金": false}'
    assert feed(g, ok) is not None
    assert feed(g, ok + " 解释一下") is None


def test_missing_value_rejected():
    g = JsonGrammar(KEYS)
    assert feed(g, '{"合同名称": "x", "金额": , "是否含违约金": true}') is None


def test_number_must_be_numeric():
    g = JsonGrammar(KEYS)
    assert feed(g, '{"合同名称": "x", "金额": 一千, "是否含违约金": true}') is None


def test_can_end_only_after_value():
    g = JsonGrammar(KEYS)
    st = feed(g, '{"合同名称": "x"')
    assert st is not None and not g.can_end(st)
    st = feed(g, '{"合同名称": "x", "金额": 1, "是否含违约金": true}')
    assert st is not None and g.finished(st)


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  ✓ {name}")
            except AssertionError as e:
                fails += 1
                print(f"  ✗ {name}: {e}")
    print("全部通过" if not fails else f"{fails} 个失败")
    sys.exit(1 if fails else 0)
