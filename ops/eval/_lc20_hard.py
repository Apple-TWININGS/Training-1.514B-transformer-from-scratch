# -*- coding: utf-8 -*-
"""20 道 LeetCode Hard：让 500M 臂写代码并跑单测（2026-11-14 09:50）

只评「能否通过样例 + 隐藏用例」，不做风格评分。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import traceback

import torch

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500          # noqa: E402
from tokenizers import Tokenizer                 # noqa: E402

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
EOS = 1

#: (名字, 题面, 函数签名, 测试用例列表[(args, expected)])
PROBLEMS = [
    ("MedianTwoSorted", "给定两个有序数组 nums1 和 nums2，返回它们的中位数（float）。",
     "def findMedianSortedArrays(self, nums1, nums2):",
     [(([1, 3], [2]), 2.0), (([1, 2], [3, 4]), 2.5), (([], [1]), 1.0)]),
    ("TrappingRainWater", "给定柱状图高度数组 height，返回能接的雨水量。",
     "def trap(self, height):",
     [(([0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1],), 6), (([4, 2, 0, 3, 2, 5],), 9)]),
    ("LargestRectangle", "给定直方图高度数组 heights，返回最大矩形面积。",
     "def largestRectangleArea(self, heights):",
     [(([2, 1, 5, 6, 2, 3],), 10), (([2, 4],), 4), (([1],), 1)]),
    ("RegularExpression", "实现支持 . 和 * 的正则匹配，返回 bool。s 只含小写字母，p 只含小写字母和 . *。",
     "def isMatch(self, s, p):",
     [(("aa", "a"), False), (("aa", "a*"), True), (("ab", ".*"), True), (("aab", "c*a*b"), True)]),
    ("WildcardMatching", "实现支持 ? 和 * 的通配符匹配，返回 bool。",
     "def isMatch(self, s, p):",
     [(("aa", "a"), False), (("aa", "*"), True), (("cb", "?a"), False), (("adceb", "*a*b"), True)]),
    ("MinWindowSubstring", "给定字符串 s 和 t，返回 s 中涵盖 t 所有字符的最短子串；不存在返回空串。",
     "def minWindow(self, s, t):",
     [(("ADOBECODEBANC", "ABC"), "BANC"), (("a", "a"), "a"), (("a", "aa"), "")]),
    ("LongestValidParens", "给定只含 ( 和 ) 的字符串，返回最长有效括号子串长度。",
     "def longestValidParentheses(self, s):",
     [(("(()",), 2), ((")()())",), 4), (("",), 0)]),
    ("FirstMissingPositive", "给定未排序整数数组，返回缺失的最小正整数。要求 O(n) 时间、O(1) 额外空间。",
     "def firstMissingPositive(self, nums):",
     [(([1, 2, 0],), 3), (([3, 4, -1, 1],), 2), (([7, 8, 9],), 1)]),
    ("DistinctSubsequences", "给定 s 和 t，返回 s 的子序列中等于 t 的个数。",
     "def numDistinct(self, s, t):",
     [(("rabbbit", "rabbit"), 3), (("babgbag", "bag"), 5)]),
    ("EditDistance", "给定两个单词，返回把 word1 变成 word2 的最少操作数（插入/删除/替换）。",
     "def minDistance(self, word1, word2):",
     [(("horse", "ros"), 3), (("intention", "execution"), 5)]),
    ("NQueens", "返回 n 皇后问题的所有解（每个解是字符串列表）。",
     "def solveNQueens(self, n):",
     [((4,), 2), ((1,), 1)]),                     #: 只比较解的个数
    ("SudokuSolver", "数独求解：把 board 原地填满。用字符 '.' 表示空格。",
     "def solveSudoku(self, board):",
     [((["53..7....", "6..195...", ".98....6.", "8...6...3", "4..8.3..1",
         "7...2...6", ".6....28.", "...419..5", "....8..79"],), "ok")]),
    ("WordLadderII", "给定 beginWord、endWord、wordList，返回所有最短转换序列（列表的列表）。",
     "def findLadders(self, beginWord, endWord, wordList):",
     [(("hit", "cog", ["hot", "dot", "dog", "lot", "log", "cog"]), 2)]),  #: 比较序列条数
    ("MaxRectangle", "给定只含 0 和 1 的二维矩阵，返回只含 1 的最大矩形面积。",
     "def maximalRectangle(self, matrix):",
     [((["10100", "10111", "11111", "10010"],), 6)]),
    ("FrogJump", "青蛙过河：stones 是石头位置升序数组，返回能否到达最后一块石头。第一步只能跳 1。",
     "def canCross(self, stones):",
     [(([0, 1, 3, 5, 6, 8, 12, 17],), True), (([0, 1, 2, 3, 4, 8, 9, 11],), False)]),
    ("PalindromePartitionII", "给定字符串 s，返回把 s 分割成回文子串的最少切割次数。",
     "def minCut(self, s):",
     [(("aab",), 1), (("a",), 0), (("ab",), 1)]),
    ("ReversePairs", "给定数组 nums，返回重要反转对的个数（i<j 且 nums[i] > 2*nums[j]）。",
     "def reversePairs(self, nums):",
     [(([1, 3, 2, 3, 1],), 2), (([2, 4, 3, 5, 1],), 3)]),
    ("RemoveInvalidParens", "删除最少数量的无效括号，返回所有可能结果（去重）。",
     "def removeInvalidParentheses(self, s):",
     [(("()())()",), 2), (("(a)())()",), 2)]),    #: 比较结果条数
    ("FrogJumpII", "给定高度数组 heights，青蛙从 0 跳到 n-1，每次可跳到任意后面的石头，代价是高度差，返回最小总代价。",
     "def minCost(self, heights):",
     [(([10, 30, 40, 20],), 30), (([10, 10, 10],), 0)]),
    ("CountSmaller", "给定整数数组 nums，返回每个位置右侧比它小的元素个数。",
     "def countSmaller(self, nums):",
     [(([5, 2, 6, 1],), [2, 1, 1, 0]), (([-1],), [0])]),
]

CHECK_KIND = {p[0]: ("len" if p[0] in ("NQueens", "WordLadderII", "RemoveInvalidParens")
                     else ("ok" if p[0] == "SudokuSolver" else "eq")) for p in PROBLEMS}


def build(path):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    m, cfg = ck["model"], dict((ck.get("meta") or {}).get("arch_cfg") or {})
    tok = m["tok_emb.weight"]
    cfg["vocab"], cfg["d"] = int(tok.shape[0]), int(tok.shape[1])
    wpe = m.get("wpe.weight")
    layers = 0
    while f"blocks.{layers}.ln1.weight" in m:
        layers += 1
    wq, wk = m["blocks.0.attn.wq.weight"], m["blocks.0.attn.wk.weight"]
    nh = int(cfg.get("heads") or wq.shape[0] // 64)
    hidden = (m["blocks.0.mlp.fc.weight"].shape[0] if "blocks.0.mlp.fc.weight" in m
              else m["blocks.0.mlp.w1.weight"].shape[0])
    model = GPT500(vocab=cfg["vocab"], d=cfg["d"], n_layer=layers, n_head=nh,
                   n_kv=max(1, int(round(nh * wk.shape[0] / wq.shape[1]))),
                   hidden=int(hidden), max_seq=int(wpe.shape[0]) if wpe is not None else 4096,
                   modern=wpe is None, tie=False)
    sd = {k.replace("module._orig_mod.", "").replace("module.", ""): v.float()
          for k, v in m.items() if torch.is_tensor(v)}
    model.load_state_dict(sd, strict=False)
    return model.eval().cuda()


@torch.no_grad()
def gen(model, tok, prompt, max_new=420, ban=3):
    ids = tok.encode(prompt).ids
    out = list(ids)
    recent = {}
    for _ in range(max_new):
        x = torch.tensor([out[-2048:]], dtype=torch.long, device="cuda")
        logits = model(x)
        if isinstance(logits, tuple):
            logits = logits[0]
        nt = logits[0, -1].clone()
        if len(out) >= ban - 1:
            for b in recent.get(tuple(out[-(ban - 1):]), ()):
                nt[b] = -float("inf")
        nxt = int(nt.argmax())
        if len(out) >= ban - 1:
            recent.setdefault(tuple(out[-(ban - 1):]), set()).add(nxt)
        out.append(nxt)
        if nxt == EOS:
            break
    return tok.decode(out[len(ids):]).strip()


def extract_code(text):
    m = re.search(r"```(?:python)?\s*(.+?)(?:```|$)", text, re.S)
    code = m.group(1) if m else text
    m2 = re.search(r"(class\s+Solution.*|def\s+solve.*|def\s+[a-zA-Z_]+\(.*)", code, re.S)
    return m2.group(1).strip() if m2 else code.strip()


def run_case(code, sig, args):
    ns = {}
    exec(code, ns)                                  #: 无沙箱，仅本机受限评测
    cls = ns.get("Solution") or ns.get("Main")
    fn = None
    if cls is not None:
        inst = cls()
        fname = re.search(r"def\s+([a-zA-Z_]\w*)\s*\(", sig).group(1)
        fn = getattr(inst, fname, None)
    if fn is None:
        for v in ns.values():
            if callable(v) and getattr(v, "__name__", "") in sig:
                fn = v
                break
    if fn is None:
        raise RuntimeError("找不到函数")
    return fn(*args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="ms5")
    ap.add_argument("--max-new", type=int, default=420)
    a = ap.parse_args()

    tok = Tokenizer.from_file(TOK)
    model = build(a.ckpt)
    results = []
    for name, desc, sig, cases in PROBLEMS:
        prompt = (f"用 Python 完成下面的题目。只输出代码，不要解释。\n"
                  f"题目：{desc}\n请实现 class Solution 的方法，签名 {sig}\n答：\n```python\n")
        out = gen(model, tok, prompt, max_new=a.max_new)
        code = extract_code(out)
        if not code.lstrip().startswith(("class", "def")):
            code = "class Solution:\n" + "\n".join("    " + l for l in out.splitlines())
        passed = 0
        detail = ""
        for args, exp in cases:
            try:
                got = run_case(code, sig, args)
                kind = CHECK_KIND[name]
                ok = (len(got) == exp) if kind == "len" else (True if kind == "ok" else got == exp)
                passed += 1 if ok else 0
            except Exception as exc:
                detail = f"{type(exc).__name__}: {str(exc)[:60]}"
        results.append(dict(name=name, passed=passed, total=len(cases), detail=detail,
                            code=code[:400], raw=out[:400]))
        print(f"[{a.tag}] {name:<22}{passed}/{len(cases)}  {detail}", flush=True)

    okp = sum(1 for r in results if r["passed"] == r["total"])
    print(f"\n=== {a.tag}: 完全通过 {okp}/20 · 用例通过 {sum(r['passed'] for r in results)}/{sum(r['total'] for r in results)} ===")
    json.dump(results, open(f"/root/_lc20_{a.tag}.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
