# -*- coding: utf-8 -*-
"""20 道 LeetCode Easy：难度降一档，看 500M 能不能写出可运行的代码（2026-11-14 10:20）"""
from __future__ import annotations

import argparse
import json
import sys

import torch

sys.path.insert(0, "/root/repo")
sys.path.insert(0, "/root/repo/ops/eval")
from research.pretrain500 import GPT500                      # noqa: E402
from tokenizers import Tokenizer                             # noqa: E402
from _lc20_hard import build, extract_code, gen              # noqa: E402

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"

PROBLEMS = [
    ("TwoSum", "给定整数数组 nums 和目标 target，返回和为 target 的两个数的下标。",
     "def twoSum(self, nums, target):",
     [(([2, 7, 11, 15], 9), [0, 1]), (([3, 2, 4], 6), [1, 2])]),
    ("PalindromeNumber", "判断整数 x 是否是回文数，返回 bool。",
     "def isPalindrome(self, x):",
     [((121,), True), ((-121,), False), ((10,), False)]),
    ("RomanToInt", "把罗马数字字符串转成整数。",
     "def romanToInt(self, s):",
     [(("III",), 3), (("LVIII",), 58), (("MCMXCIV",), 1994)]),
    ("LongestCommonPrefix", "给定字符串数组，返回最长公共前缀；没有则返回空串。",
     "def longestCommonPrefix(self, strs):",
     [((["flower", "flow", "flight"],), "fl"), ((["dog", "racecar"],), "")]),
    ("ValidParentheses", "判断只含 ()[]{} 的字符串是否括号有效。",
     "def isValid(self, s):",
     [(("()[]{}",), True), (("(]",), False), (("([{}])",), True)]),
    ("MergeTwoList", "合并两个升序链表（用列表代替链表），返回升序列表。",
     "def mergeTwoLists(self, l1, l2):",
     [(([1, 2, 4], [1, 3, 4]), [1, 1, 2, 3, 4, 4]), (([], []), [])]),
    ("RemoveDuplicates", "删除升序数组中的重复项，返回新长度。",
     "def removeDuplicates(self, nums):",
     [(([1, 1, 2],), 2), (([0, 0, 1, 1, 1, 2, 2, 3, 3, 4],), 5)]),
    ("PlusOne", "给定表示非负整数的数字数组，返回加一后的数组。",
     "def plusOne(self, digits):",
     [(([1, 2, 3],), [1, 2, 4]), (([9, 9],), [1, 0, 0])]),
    ("SqrtX", "返回 x 的整数平方根（向下取整）。",
     "def mySqrt(self, x):",
     [((4,), 2), ((8,), 2), ((0,), 0)]),
    ("ClimbStairs", "每次可走 1 或 2 阶，返回爬 n 阶的方法数。",
     "def climbStairs(self, n):",
     [((2,), 2), ((3,), 3), ((5,), 8)]),
    ("MaxProfit", "给定股票每日价格，返回一次买入卖出的最大利润。",
     "def maxProfit(self, prices):",
     [(([7, 1, 5, 3, 6, 4],), 5), (([7, 6, 4, 3, 1],), 0)]),
    ("SingleNumber", "除了一个数只出现一次，其余都出现两次，找出它。",
     "def singleNumber(self, nums):",
     [(([2, 2, 1],), 1), (([4, 1, 2, 1, 2],), 4)]),
    ("MajorityElement", "返回出现次数超过一半的元素。",
     "def majorityElement(self, nums):",
     [(([3, 2, 3],), 3), (([2, 2, 1, 1, 1, 2, 2],), 2)]),
    ("MoveZeroes", "把所有 0 移到末尾，其余保持相对顺序（原地修改并返回）。",
     "def moveZeroes(self, nums):",
     [(([0, 1, 0, 3, 12],), [1, 3, 12, 0, 0])]),
    ("ReverseString", "反转字符数组并返回。",
     "def reverseString(self, s):",
     [((["h", "e", "l", "l", "o"],), ["o", "l", "l", "e", "h"])]),
    ("FizzBuzz", "返回 1..n 的 FizzBuzz 列表。",
     "def fizzBuzz(self, n):",
     [((3,), ["1", "2", "Fizz"]), ((5,), ["1", "2", "Fizz", "4", "Buzz"])]),
    ("MaxSubArray", "返回连续子数组的最大和。",
     "def maxSubArray(self, nums):",
     [(([-2, 1, -3, 4, -1, 2, 1, -5, 4],), 6), (([1],), 1)]),
    ("ContainsDuplicate", "数组中有重复元素返回 True。",
     "def containsDuplicate(self, nums):",
     [(([1, 2, 3, 1],), True), (([1, 2, 3, 4],), False)]),
    ("ExcelColumn", "把 Excel 列标题转成列号（A→1，AB→28）。",
     "def titleToNumber(self, columnTitle):",
     [(("A",), 1), (("AB",), 28), (("ZY",), 701)]),
    ("PowerOfTwo", "判断 n 是否是 2 的幂。",
     "def isPowerOfTwo(self, n):",
     [((1,), True), ((16,), True), ((3,), False)]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="ms5")
    ap.add_argument("--max-new", type=int, default=300)
    a = ap.parse_args()

    tok = Tokenizer.from_file(TOK)
    model = build(a.ckpt)
    results = []
    for name, desc, sig, cases in PROBLEMS:
        prompt = (f"用 Python 完成下面题目，只输出代码。\n题目：{desc}\n"
                  f"签名：{sig}\n答：\n```python\n")
        out = gen(model, tok, prompt, max_new=a.max_new)
        code = extract_code(out)
        if not code.lstrip().startswith(("class", "def")):
            code = "class Solution:\n" + "\n".join("    " + l for l in out.splitlines())
        passed = 0
        detail = ""
        for args, exp in cases:
            ns = {}
            try:
                exec(code, ns)
                cls = ns.get("Solution")
                inst = cls() if cls else None
                fname = sig.split("def ")[1].split("(")[0]
                fn = getattr(inst, fname, None) if inst else None
                if fn is None:
                    cand = [v for k, v in ns.items() if callable(v) and k == fname]
                    fn = cand[0] if cand else None
                if fn is None:
                    raise RuntimeError("函数名不对")
                got = fn(*args)
                passed += 1 if got == exp else 0
            except Exception as exc:
                detail = f"{type(exc).__name__}: {str(exc)[:50]}"
        results.append(dict(name=name, passed=passed, total=len(cases),
                            detail=detail, raw=out[:300], code=code[:300]))
        print(f"[{a.tag}] {name:<20}{passed}/{len(cases)}  {detail}", flush=True)

    full = sum(1 for r in results if r["passed"] == r["total"])
    print(f"\n=== {a.tag} easy: 完全通过 {full}/20 · 用例 {sum(r['passed'] for r in results)}/{sum(r['total'] for r in results)} ===")
    json.dump(results, open(f"/root/_lcE20_{a.tag}.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
