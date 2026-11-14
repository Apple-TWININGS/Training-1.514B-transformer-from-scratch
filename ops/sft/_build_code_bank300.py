# -*- coding: utf-8 -*-
"""代码教材 300 题（自动生成 + 自动出测试 = 真值来自 canonical 实现）2026-11-14 14:00

做法：
  1. 60 个基础算子（ops）× 5 个同族变体（换函数名/换描述）= 300 道题
  2. 每道题的测试由「运行 canonical 实现」得到 → 期望值永远正确
  3. 同一道题换 6 种问法 → 训练样本；最简单的算子额外 ×3
  4. 跑不通的（类型不匹配等）直接丢

产物：/root/autodl-tmp/sft/api_gen/code_bank300.jsonl
"""
from __future__ import annotations

import io
import json
import pathlib

OUT = pathlib.Path("/root/autodl-tmp/sft/api_gen/code_bank300.jsonl")

#: (主名, 参数签名列表, 实现体, 中文描述, 输入样本列表)
OPS = [
    ("sum_all", ["nums"], "return sum(nums)", "返回列表 nums 所有元素之和",
     [[1, 2, 3], [0], [-1, 1], [5, 5]]),
    ("max_all", ["nums"], "return max(nums)", "返回列表 nums 里的最大值",
     [[1, 9, 3], [2, 2], [-5, -1]]),
    ("min_all", ["nums"], "return min(nums)", "返回列表 nums 里的最小值",
     [[1, 9, 3], [7], [-5, -1]]),
    ("len_all", ["xs"], "return len(xs)", "返回列表 xs 的长度",
     [[1, 2], [], [1, 2, 3, 4]]),
    ("rev_str", ["s"], "return s[::-1]", "返回字符串 s 的逆序",
     ["abc", "", "a", "hello"]),
    ("rev_list", ["xs"], "return xs[::-1]", "返回列表 xs 反转后的新列表",
     [[1, 2, 3], [], [1]]),
    ("is_pal", ["s"], "return s == s[::-1]", "判断字符串 s 是否回文",
     ["aba", "ab", "", "aa"]),
    ("is_even", ["n"], "return n % 2 == 0", "判断整数 n 是否为偶数",
     [2, 3, 0, -4]),
    ("is_odd", ["n"], "return n % 2 == 1", "判断整数 n 是否为奇数",
     [3, 4, 1, 0]),
    ("is_pos", ["x"], "return x > 0", "判断数值 x 是否为正数",
     [1, -1, 0]),
    ("abs_val", ["x"], "return abs(x)", "返回数值 x 的绝对值",
     [-3, 4, 0]),
    ("square", ["x"], "return x * x", "返回整数 x 的平方",
     [4, -2, 0]),
    ("cube", ["x"], "return x ** 3", "返回整数 x 的立方",
     [2, -1, 0]),
    ("sort_asc", ["nums"], "return sorted(nums)", "返回列表 nums 升序排序后的新列表",
     [[3, 1, 2], [], [1]]),
    ("sort_desc", ["nums"], "return sorted(nums, reverse=True)", "返回列表 nums 降序排序后的新列表",
     [[1, 3, 2], [5], []]),
    ("dedup", ["nums"], "return list(dict.fromkeys(nums))", "去掉列表 nums 的重复元素并保持原顺序",
     [[1, 1, 2], [], [3, 2, 3]]),
    ("count_c", ["s", "c"], "return s.count(c)", "返回字符 c 在字符串 s 中出现的次数",
     [("banana", "a"), ("xyz", "q")]),
    ("count_space", ["s"], "return s.count(' ')", "返回字符串 s 里空格的个数",
     ["a b c", "abc", "  "]),
    ("upper_all", ["s"], "return s.upper()", "把字符串 s 全部转成大写",
     ["ab", "aB", ""]),
    ("lower_all", ["s"], "return s.lower()", "把字符串 s 全部转成小写",
     ["AB", "Ab"]),
    ("strip_all", ["s"], "return s.strip()", "去掉字符串 s 首尾的空白",
     ["  hi  ", "x", "   "]),
    ("first_word", ["s"], "return s.split()[0]", "返回句子 s 的第一个单词",
     ["hello world", "a", "x y z"]),
    ("join_words", ["words"], "return ' '.join(words)", "把单词列表 words 用空格拼成一个字符串",
     [["a", "b"], ["x"], []]),
    ("first_k", ["xs", "k"], "return xs[:k]", "返回列表 xs 的前 k 个元素",
     [([1, 2, 3], 2), ([1], 1), ([1, 2], 0)]),
    ("last_k", ["xs", "k"], "return xs[-k:]", "返回列表 xs 的后 k 个元素",
     [([1, 2, 3], 2), ([1, 2], 1)]),
    ("avg", ["nums"], "return sum(nums) / len(nums)", "返回列表 nums 的平均值",
     [[1, 2, 3], [4, 6], [5]]),
    ("even_count", ["nums"], "return sum(1 for x in nums if x % 2 == 0)",
     "返回列表 nums 中偶数的个数", [[1, 2, 4], [], [3]]),
    ("odd_count", ["nums"], "return sum(1 for x in nums if x % 2 == 1)",
     "返回列表 nums 中奇数的个数", [[1, 2, 4], [3, 5]]),
    ("pos_count", ["nums"], "return sum(1 for x in nums if x > 0)",
     "返回列表 nums 中正数的个数", [[1, -1, 2], [-2]]),
    ("neg_count", ["nums"], "return sum(1 for x in nums if x < 0)",
     "返回列表 nums 中负数的个数", [[1, -1, -2], [0]]),
    ("contains_x", ["xs", "x"], "return x in xs", "判断元素 x 是否在列表 xs 中",
     [([1, 2], 1), ([1, 2], 3)]),
    ("index_of", ["xs", "x"], "return xs.index(x) if x in xs else -1",
     "返回元素 x 在列表 xs 中首次出现的下标（不存在返回 -1）",
     [([1, 2, 3], 2), ([1], 9)]),
    ("starts_with", ["s", "p"], "return s.startswith(p)", "判断字符串 s 是否以 p 开头",
     [("abc", "a"), ("abc", "b")]),
    ("ends_with", ["s", "p"], "return s.endswith(p)", "判断字符串 s 是否以 p 结尾",
     [("abc", "c"), ("abc", "a")]),
    ("replace_a", ["s"], "return s.replace('a', 'b')", "把字符串 s 里所有 'a' 换成 'b'",
     ["aa", "xyz"]),
    ("split_commas", ["s"], "return s.split(',')", "把字符串 s 按逗号切成列表",
     ["a,b", "x", ""]),
    ("sum_even", ["nums"], "return sum(x for x in nums if x % 2 == 0)",
     "返回列表 nums 中所有偶数之和", [[1, 2, 4], [1, 3]]),
    ("sum_odd", ["nums"], "return sum(x for x in nums if x % 2 == 1)",
     "返回列表 nums 中所有奇数之和", [[1, 2, 3], [2, 4]]),
    ("sum_pos", ["nums"], "return sum(x for x in nums if x > 0)",
     "返回列表 nums 中所有正数之和", [[1, -2, 3], [-1]]),
    ("max_min_diff", ["nums"], "return max(nums) - min(nums)",
     "返回列表 nums 中最大值与最小值的差", [[1, 5, 3], [2, 2]]),
    ("second_largest", ["nums"], "return sorted(set(nums))[-2] if len(set(nums)) > 1 else None",
     "返回列表 nums 中第二大的数（去重后；不足两个返回 None）",
     [[3, 1, 2], [5], [4, 4, 1]]),
    ("count_upper", ["s"], "return sum(1 for ch in s if ch.isupper())",
     "返回字符串 s 中大写字母的个数", ["aBc", "ABC", "abc"]),
    ("count_digit", ["s"], "return sum(1 for ch in s if ch.isdigit())",
     "返回字符串 s 中数字字符的个数", ["a1b2", "abc", "123"]),
    ("is_all_upper", ["s"], "return s.isupper() if s else False",
     "判断字符串 s 是否全部由大写字母组成", ["ABC", "Abc", ""]),
    ("to_int_list", ["xs"], "return [int(x) for x in xs]",
     "把字符串列表 xs 转成整数列表", [["1", "2"], ["10"]]),
    ("to_str_list", ["xs"], "return [str(x) for x in xs]",
     "把整数列表 xs 转成字符串列表", [[1, 2], []]),
    ("cumsum", ["nums"], "return [sum(nums[:i + 1]) for i in range(len(nums))]",
     "返回列表 nums 的前缀和列表", [[1, 2, 3], []]),
    ("diff_list", ["nums"], "return [nums[i + 1] - nums[i] for i in range(len(nums) - 1)]",
     "返回列表 nums 的相邻差值列表", [[1, 3, 6], [1]]),
    ("zip_sum", ["a", "b"], "return [x + y for x, y in zip(a, b)]",
     "返回两个等长列表逐元素相加的结果", [([1, 2], [3, 4]), ([], [])]),
    ("repeat_str", ["s", "n"], "return s * n", "把字符串 s 重复 n 次",
     [("ab", 2), ("x", 0)]),
    ("join_rev", ["xs"], "return ''.join(reversed([str(x) for x in xs]))",
     "把列表元素转成字符串、倒序拼接成一个字符串", [[1, 2, 3], []]),
    ("round2", ["x"], "return round(x, 2)", "把浮点数 x 保留两位小数",
     [(3.14159,), (2.0,)]),
    ("floor_div", ["a", "b"], "return a // b", "返回 a 整除 b 的结果（b 不为 0）",
     [(7, 2), (9, 3)]),
    ("mod_val", ["a", "b"], "return a % b", "返回 a 对 b 取模的结果（b 不为 0）",
     [(7, 3), (9, 3)]),
    ("power", ["a", "b"], "return a ** b", "返回 a 的 b 次方",
     [(2, 10), (3, 0)]),
    ("str_len", ["s"], "return len(s)", "返回字符串 s 的长度",
     ["abc", ""]),
    ("last_char", ["s"], "return s[-1]", "返回字符串 s 的最后一个字符",
     ["abc", "z"]),
    ("first_char", ["s"], "return s[0]", "返回字符串 s 的第一个字符",
     ["abc", "z"]),
    ("mid_char", ["s"], "return s[len(s) // 2]", "返回字符串 s 正中间的字符",
     ["abc", "abcd"]),
    ("swap_case", ["s"], "return s.swapcase()", "把字符串 s 的大小写互换",
     ["aB", "AbC"]),
]

#: 每个算子派生的 5 个同族变体（换名字/换描述，模拟真实题库的多样性）
VARIANTS = [
    ("{n}", "{d}。"),
    ("{n}_v2", "请实现函数 {n}_v2：{d}。"),
    ("do_{n}", "写一个函数 do_{n}，要求{d}。"),
    ("{n}_py", "用 Python 实现 {n}_py，{d}。"),
    ("{n}_x", "实现 {n}_x：{d}。返回值直接给出结果即可。"),
]

HEAD = "用 Python 完成下面的题目。只输出代码，不要解释。\n题目：{q}\n签名：{sig}\n答：\n```python\n"

#: 最简单的算子额外加权（重复是刚需）
EASY = {"sum_all", "rev_str", "is_even", "count_c", "is_pal", "max_all",
        "len_all", "sort_asc", "abs_val", "square"}


def run(code: str, fname: str, args):
    ns = {}
    exec(code, ns)
    return ns[fname](*args)


def main():
    rows, tasks, dropped = [], 0, 0
    for op, params, body, desc, inputs in OPS:
        for vi, (tpl, dsc) in enumerate(VARIANTS):
            name = tpl.format(n=op, d=desc) if "{d}" not in tpl else tpl.format(n=op, d=desc)
            name = name.split("，")[0].split("。")[0].strip()
            if not name.isidentifier():
                continue
            sig = f"def {name}({', '.join(params)}):"
            code = f"{sig}\n    {body}"
            #: 用 canonical 实现算期望值（真值）
            try:
                exp = [run(code, name, tuple(a) if isinstance(a, (list, tuple)) else (a,))
                       if not isinstance(a, tuple) else run(code, name, a)
                       for a in inputs]
            except Exception:
                dropped += 1
                continue
            tasks += 1
            w = 3 if op in EASY else 1
            for ph in (dsc.format(n=name, d=desc), f"编写 Python 函数 {name}，{desc}。",
                       f"请实现 {name}：{desc}。", f"用 Python 写 {name}，{desc}。",
                       f"实现下面这个函数（Python）：{desc}。函数名：{name}",
                       f"{desc}（函数名 {name}）"):
                prompt = HEAD.format(q=ph, sig=sig)
                for _ in range(w):
                    rows.append({"prompt": prompt, "answer": code, "tag": "code_bank300"})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with io.open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"算子 {len(OPS)} 个 · 变体 {len(VARIANTS)} 个 · 生成题目 {tasks} 道 · 丢弃 {dropped}")
    print(f"训练样本 {len(rows)} 条 → {OUT}")


if __name__ == "__main__":
    main()
