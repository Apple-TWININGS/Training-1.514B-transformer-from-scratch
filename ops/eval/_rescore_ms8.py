# -*- coding: utf-8 -*-
"""重判 ms8 的 Easy 结果：尝试多种调用约定（2026-11-14 13:45）

背景：ms8 的输出已经是「函数名正确 + 语法合法」，但错误全是
`plusOne() missing 1 required positional argument` —— 说明模型写的是
`def plusOne(self, digits)`（带 self），而我的评测脚本按「模块级函数」直接调。
这不是模型不会，是**我们的数据签名（无 self）和评测签名（有 self）不一致**。
"""
from __future__ import annotations

import json
import pathlib
import re

E = pathlib.Path(r"D:\from-laptop\_021_eval")
SRC = pathlib.Path(r"D:\from-laptop\_021_eval\_lcE20_ms8.json")

#: 与 _lc20_easy.py 里完全一致的用例
CASES = {
    "TwoSum": ([([2, 7, 11, 15], 9), ([3, 2, 4], 6)], [[0, 1], [1, 2]]),
    "PalindromeNumber": ([(121,), (-121,), (10,)], [True, False, False]),
    "RomanToInt": ([("III",), ("LVIII",), ("MCMXCIV",)], [3, 58, 1994]),
    "LongestCommonPrefix": ([(["flower", "flow", "flight"],), (["dog", "racecar"],)], ["fl", ""]),
    "ValidParentheses": ([("()[]{}",), ("(]",), ("([{}])",)], [True, False, True]),
    "MergeTwoList": ([([1, 2, 4], [1, 3, 4]), ([], [])], [[1, 1, 2, 3, 4, 4], []]),
    "RemoveDuplicates": ([([1, 1, 2],), ([0, 0, 1, 1, 1, 2, 2, 3, 3, 4],)], [2, 5]),
    "PlusOne": ([([1, 2, 3],), ([9, 9],)], [[1, 2, 4], [1, 0, 0]]),
    "SqrtX": ([(4,), (8,), (0,)], [2, 2, 0]),
    "ClimbStairs": ([(2,), (3,), (5,)], [2, 3, 8]),
    "MaxProfit": ([([7, 1, 5, 3, 6, 4],), ([7, 6, 4, 3, 1],)], [5, 0]),
    "SingleNumber": ([([2, 2, 1],), ([4, 1, 2, 1, 2],)], [1, 4]),
    "MajorityElement": ([([3, 2, 3],), ([2, 2, 1, 1, 1, 2, 2],)], [3, 2]),
    "MoveZeroes": ([([0, 1, 0, 3, 12],)], [[1, 3, 12, 0, 0]]),
    "ReverseString": ([(["h", "e", "l", "l", "o"],)], [["o", "l", "l", "e", "h"]]),
    "FizzBuzz": ([(3,), (5,)], [["1", "2", "Fizz"], ["1", "2", "Fizz", "4", "Buzz"]]),
    "MaxSubArray": ([([-2, 1, -3, 4, -1, 2, 1, -5, 4],), ([1],)], [6, 1]),
    "ContainsDuplicate": ([([1, 2, 3, 1],), ([1, 2, 3, 4],)], [True, False]),
    "ExcelColumn": ([("A",), ("AB",), ("ZY",)], [1, 28, 701]),
    "PowerOfTwo": ([(1,), (16,), (3,)], [True, True, False]),
}


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.+?)(?:```|$)", text, re.S)
    code = m.group(1) if m else text
    m2 = re.search(r"(class\s+Solution.*|def\s+[a-zA-Z_]\w*\(.*)", code, re.S)
    return (m2.group(1) if m2 else code).strip()


def try_run(code: str, name: str, args, exp):
    """三种调用约定都试：模块级 / 类方法(带 self) / 类方法(去 self)"""
    got, err = None, ""
    for variant in ("asis", "class_self", "class_noself"):
        src = code
        if variant != "asis" and "class Solution" not in src:
            body = "\n".join("    " + l for l in src.splitlines())
            src = "class Solution:\n" + body
        if variant == "class_noself":
            src = re.sub(r"def\s+(\w+)\s*\(\s*self\s*,?\s*", r"def \1(", src)
            src = re.sub(r"def\s+(\w+)\s*\(\s*self\s*\)", r"def \1()", src)
        ns = {}
        try:
            exec(src, ns)
            fn = None
            if "class Solution" in src and ns.get("Solution"):
                inst = ns["Solution"]()
                fn = getattr(inst, name[0].lower() + name[1:], None) or getattr(inst, name, None)
                if fn is None:
                    #: 方法名可能被改成别的
                    cands = [v for k, v in vars(ns["Solution"]).items() if callable(v)]
                    fn = cands[0] if len(cands) == 1 else None
            if fn is None:
                fn = ns.get(name)
            if fn is None:
                continue
            got = fn(*args)
            if got == exp:
                return True, got, variant, ""
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {str(exc)[:60]}"
    return False, got, "none", err


def main():
    rows = json.loads(SRC.read_text(encoding="utf-8"))
    full = 0
    for r in rows:
        name = r["name"]
        if name not in CASES:
            continue
        args_list, exp_list = CASES[name]
        code = r.get("code") or extract_code(r.get("raw", ""))
        ok_all, notes = True, []
        for args, exp in zip(args_list, exp_list):
            ok, got, variant, err = try_run(code, name, args, exp)
            ok_all &= ok
            notes.append(f"{args}→{got}{'✓' if ok else f'✗({variant},{err})'}")
        full += 1 if ok_all else 0
        print(f"  {name:<20}{'✅' if ok_all else '❌'}  " + " | ".join(notes)[:150])
    print(f"\n=== ms8 重判（三约定）：{full}/{len(rows)} 完全通过 ===")


if __name__ == "__main__":
    main()
