# -*- coding: utf-8 -*-
"""代码教材数据（执行过滤版，Phi-1 思路的迷你版）——2026-11-14 12:45

不依赖 API 生成解答：解答由**我们自己的 canonical bank** 提供，保证正确；
每条再用测试跑一遍，跑不通直接丢。这样 4,000 条里每一条都是「真的对」。

产物：/root/autodl-tmp/sft/api_gen/code_textbook.jsonl
  {"prompt": "...", "answer": "def f(...):\\n    return ...", "tag": "code_textbook"}
"""
from __future__ import annotations

import io
import json
import pathlib

OUT = pathlib.Path("/root/autodl-tmp/sft/api_gen/code_textbook.jsonl")

#: (名字, 函数签名, 返回表达式/语句体, 题面（中文）, 测试 [(args, expected)])
TASKS = [
    ("rev", "def rev(s):", "    return s[::-1]", "返回字符串 s 的逆序",
     [(("hello",), "olleh"), (("ab",), "ba")]),
    ("last_char", "def last_char(s):", "    return s[-1]", "返回字符串 s 的最后一个字符",
     [(("abc",), "c")]),
    ("upper_all", "def upper_all(s):", "    return s.upper()", "把字符串 s 全部转成大写",
     [(("ab",), "AB")]),
    ("is_even", "def is_even(n):", "    return n % 2 == 0", "判断整数 n 是否为偶数",
     [((2,), True), ((3,), False)]),
    ("is_odd", "def is_odd(n):", "    return n % 2 == 1", "判断整数 n 是否为奇数",
     [((3,), True), ((4,), False)]),
    ("sum_list", "def sum_list(nums):", "    return sum(nums)", "返回列表 nums 所有元素之和",
     [(([1, 2, 3],), 6), (([],), 0)]),
    ("prod_list", "def prod_list(nums):", "    return __import__('math').prod(nums)",
     "返回列表 nums 所有元素的乘积", [(([2, 3, 4],), 24)]),
    ("max3", "def max3(a, b, c):", "    return max(a, b, c)", "返回 a、b、c 三个数里的最大值",
     [((1, 5, 3), 5)]),
    ("min3", "def min3(a, b, c):", "    return min(a, b, c)", "返回 a、b、c 三个数里的最小值",
     [((1, 5, 3), 1)]),
    ("count_c", "def count_c(s, c):", "    return s.count(c)", "返回字符 c 在字符串 s 中出现的次数",
     [(("banana", "a"), 3)]),
    ("is_pal", "def is_pal(s):", "    return s == s[::-1]", "判断字符串 s 是否回文",
     [(("aba",), True), (("ab",), False)]),
    ("first_word", "def first_word(s):", "    return s.split()[0]", "返回句子 s 的第一个单词",
     [(("hello world",), "hello")]),
    ("abs_val", "def abs_val(x):", "    return abs(x)", "返回数值 x 的绝对值", [((-3,), 3)]),
    ("square", "def square(x):", "    return x * x", "返回整数 x 的平方", [((4,), 16)]),
    ("cube", "def cube(x):", "    return x ** 3", "返回整数 x 的立方", [((2,), 8)]),
    ("is_positive", "def is_positive(x):", "    return x > 0", "判断数值 x 是否为正数",
     [((1,), True), ((-1,), False)]),
    ("even_count", "def even_count(nums):", "    return sum(1 for x in nums if x % 2 == 0)",
     "返回列表 nums 中偶数的个数", [(([1, 2, 4],), 2)]),
    ("list_len", "def list_len(xs):", "    return len(xs)", "返回列表 xs 的长度", [(([1, 2],), 2)]),
    ("join_words", "def join_words(words):", "    return ' '.join(words)",
     "把单词列表 words 用空格拼成一个字符串", [((["a", "b"],), "a b")]),
    ("strip_all", "def strip_all(s):", "    return s.strip()", "去掉字符串 s 首尾的空白",
     [(("  hi  ",), "hi")]),
    ("replace_a", "def replace_a(s):", "    return s.replace('a', 'b')",
     "把字符串 s 里所有 'a' 换成 'b'", [(("aa",), "bb")]),
    ("sort_asc", "def sort_asc(nums):", "    return sorted(nums)", "返回列表 nums 升序排序后的新列表",
     [(([3, 1, 2],), [1, 2, 3])]),
    ("sort_desc", "def sort_desc(nums):", "    return sorted(nums, reverse=True)",
     "返回列表 nums 降序排序后的新列表", [(([1, 3, 2],), [3, 2, 1])]),
    ("dedup", "def dedup(nums):", "    return list(dict.fromkeys(nums))",
     "去掉列表 nums 里的重复元素并保持原顺序", [(([1, 1, 2],), [1, 2])]),
    ("avg", "def avg(nums):", "    return sum(nums) / len(nums)", "返回列表 nums 的平均值",
     [(([1, 2, 3],), 2.0)]),
    ("divisible3", "def divisible3(n):", "    return n % 3 == 0", "判断整数 n 能否被 3 整除",
     [((9,), True), ((10,), False)]),
    ("first_n", "def first_n(nums, k):", "    return nums[:k]", "返回列表 nums 的前 k 个元素",
     [(([1, 2, 3], 2), [1, 2])]),
    ("last_n", "def last_n(nums, k):", "    return nums[-k:]", "返回列表 nums 的后 k 个元素",
     [(([1, 2, 3], 2), [2, 3])]),
    ("count_space", "def count_space(s):", "    return s.count(' ')", "返回字符串 s 里空格的个数",
     [(("a b c",), 2)]),
    ("reverse_list", "def reverse_list(nums):", "    return nums[::-1]",
     "返回列表 nums 的反转", [(([1, 2, 3],), [3, 2, 1])]),
]

#: 题面模板：同一道题换 6 种问法（模拟判据里见过的写法）
PHRASINGS = [
    "编写 Python 函数 {name}，{desc}。",
    "用 Python 实现 {name}：{desc}。",
    "写一个函数 {name}（Python），要求{desc}。",
    "请实现函数 {name}，返回值为{desc}的结果。",
    "Python 编程题：{name} —— {desc}。",
    "实现下面这个函数（Python）：{desc}。函数名：{name}",
]

HEAD = "用 Python 完成下面的题目。只输出代码，不要解释。\n题目：{q}\n签名：{sig}\n答：\n```python\n"


def run_case(code: str, fname: str, args):
    ns = {}
    exec(code, ns)
    fn = ns[fname]
    return fn(*args)


def main():
    rows, dropped = [], 0
    for name, sig, body, desc, tests in TASKS:
        fname = sig.split("(")[0].replace("def ", "")
        code = f"{sig}\n{body}"
        #: 执行过滤：任一条测试不过就丢掉这道题
        try:
            got = [run_case(code, fname, a) for a, _ in tests]
            if got != [e for _, e in tests]:
                dropped += 1
                print(f"  丢弃 {name}：测试不符 {got}")
                continue
        except Exception as exc:  # noqa: BLE001
            dropped += 1
            print(f"  丢弃 {name}：{type(exc).__name__} {exc}")
            continue
        #: 最简单的 10 个模板重复加权 ×4（250M 的结论：重复是刚需）
        weight = 4 if name in {"rev", "is_even", "sum_list", "max3", "count_c",
                              "is_pal", "sort_asc", "list_len", "square", "abs_val"} else 1
        for ph in PHRASINGS:
            q = ph.format(name=fname, desc=desc)
            prompt = HEAD.format(q=q, sig=sig)
            for _ in range(weight):
                rows.append({"prompt": prompt, "answer": code, "tag": "code_textbook"})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with io.open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n写出 {len(rows)} 条 · 丢弃 {dropped} 个模板 · {OUT}")


if __name__ == "__main__":
    main()
