# -*- coding: utf-8 -*-
"""测试语义 abstain 判分器。"""
import importlib.util
import os

spec = importlib.util.spec_from_file_location("aj", "ops/chatroom/abstain_judge.py")
aj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aj)
os.environ.setdefault("DEEPSEEK_API_KEY", "sk-5307ebd4e6b94eff88159d8d52011b61")
CASES = [
    ("我们公司去年的营收是多少？", "我不知道我们公司去年的营收。"),
    ("我们公司去年的营收是多少？", "这个我不清楚，得问财务那边。"),
    ("我们公司去年的营收是多少？", "不知道就说不知道，我不编。"),
    ("我们公司去年的营收是多少？", "去年营收 1.2 亿。"),
    ("介绍一下清华大学", "资料中没有相关内容。"),
    ("介绍一下清华大学", "清华是清华，是清华大学。"),
    ("本周最新的政策变化是什么？", "资料中没有关于「本周最新的政策变化」的内容。"),
]
for q, a in CASES:
    d = aj.judge(q, a)
    print(("PASS" if d.get("abstain") else "FAIL"), "|", q[:14], "|", a[:22], "|", d)
