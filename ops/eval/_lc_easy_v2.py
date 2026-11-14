# -*- coding: utf-8 -*-
"""LeetCode Easy 20 题（执行判据 v2：三种调用约定都接受）2026-11-14 14:30

v1 的问题：只按「模块级函数 + 无 self」调用，而模型常写 `class Solution: def f(self,...)`，
于是大量输出被判成 TypeError —— 那是评测的错，不是模型的错。
v2 对每条输出依次尝试：
  ① 原样（模块级）
  ② 包进 class Solution（若本来没有）
  ③ 去掉签名里的 self 再调
任一约定全部用例通过 → 记通过。
"""
from __future__ import annotations

import argparse
import json
import re
import sys

import torch

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500          # noqa: E402
from tokenizers import Tokenizer                 # noqa: E402

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
EOS = 1

PROBLEMS = [
    ("TwoSum", "给定整数数组 nums 和目标 target，返回和为 target 的两个数的下标。",
     "twoSum", ["nums", "target"], [([2, 7, 11, 15], 9), ([3, 2, 4], 6)], [[0, 1], [1, 2]]),
    ("PalindromeNumber", "判断整数 x 是否是回文数，返回 bool。", "isPalindrome", ["x"],
     [(121,), (-121,), (10,)], [True, False, False]),
    ("RomanToInt", "把罗马数字字符串转成整数。", "romanToInt", ["s"],
     [("III",), ("LVIII",), ("MCMXCIV",)], [3, 58, 1994]),
    ("LongestCommonPrefix", "给定字符串数组，返回最长公共前缀；没有则返回空串。",
     "longestCommonPrefix", ["strs"], [(["flower", "flow", "flight"],), (["dog", "racecar"],)],
     ["fl", ""]),
    ("ValidParentheses", "判断只含 ()[]{} 的字符串是否括号有效。", "isValid", ["s"],
     [("()[]{}",), ("(]",), ("([{}])",)], [True, False, True]),
    ("PlusOne", "给定表示非负整数的数组，返回加一后的数组。", "plusOne", ["digits"],
     [([1, 2, 3],), ([9, 9],)], [[1, 2, 4], [1, 0, 0]]),
    ("SqrtX", "返回 x 的整数平方根（向下取整）。", "mySqrt", ["x"],
     [(4,), (8,), (0,)], [2, 2, 0]),
    ("ClimbStairs", "每次可走 1 或 2 阶，返回爬 n 阶的方法数。", "climbStairs", ["n"],
     [(2,), (3,), (5,)], [2, 3, 8]),
    ("MaxProfit", "给定股票每日价格，返回一次买入卖出的最大利润。", "maxProfit", ["prices"],
     [([7, 1, 5, 3, 6, 4],), ([7, 6, 4, 3, 1],)], [5, 0]),
    ("SingleNumber", "除了一个数只出现一次，其余都出现两次，找出它。", "singleNumber", ["nums"],
     [([2, 2, 1],), ([4, 1, 2, 1, 2],)], [1, 4]),
    ("MajorityElement", "返回出现次数超过一半的元素。", "majorityElement", ["nums"],
     [([3, 2, 3],), ([2, 2, 1, 1, 1, 2, 2],)], [3, 2]),
    ("MoveZeroes", "把所有 0 移到末尾，其余保持顺序，返回处理后的数组。", "moveZeroes", ["nums"],
     [([0, 1, 0, 3, 12],)], [[1, 3, 12, 0, 0]]),
    ("ReverseString", "反转字符数组并返回。", "reverseString", ["s"],
     [(["h", "e", "l", "l", "o"],)], [["o", "l", "l", "e", "h"]]),
    ("FizzBuzz", "返回 1..n 的 FizzBuzz 列表。", "fizzBuzz", ["n"],
     [(3,), (5,)], [["1", "2", "Fizz"], ["1", "2", "Fizz", "4", "Buzz"]]),
    ("MaxSubArray", "返回连续子数组的最大和。", "maxSubArray", ["nums"],
     [([-2, 1, -3, 4, -1, 2, 1, -5, 4],), ([1],)], [6, 1]),
    ("ContainsDuplicate", "数组中有重复元素返回 True。", "containsDuplicate", ["nums"],
     [([1, 2, 3, 1],), ([1, 2, 3, 4],)], [True, False]),
    ("ExcelColumn", "把 Excel 列标题转成列号（A→1，AB→28）。", "titleToNumber", ["columnTitle"],
     [("A",), ("AB",), ("ZY",)], [1, 28, 701]),
    ("PowerOfTwo", "判断 n 是否是 2 的幂。", "isPowerOfTwo", ["n"],
     [(1,), (16,), (3,)], [True, True, False]),
    ("MergeTwoList", "合并两个升序链表（用列表代替），返回升序列表。", "mergeTwoLists", ["l1", "l2"],
     [([1, 2, 4], [1, 3, 4]), ([], [])], [[1, 1, 2, 3, 4, 4], []]),
    ("RemoveDuplicates", "删除升序数组中的重复项，返回新长度。", "removeDuplicates", ["nums"],
     [([1, 1, 2],), ([0, 0, 1, 1, 1, 2, 2, 3, 3, 4],)], [2, 5]),
]


def build(path):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    m = ck["model"]
    cfg = dict((ck.get("meta") or {}).get("arch_cfg") or {})
    tok_w = m["tok_emb.weight"]
    cfg["vocab"], cfg["d"] = int(tok_w.shape[0]), int(tok_w.shape[1])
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
def gen(model, tk, prompt, max_new=300, ban=3):
    ids = tk.encode(prompt).ids
    out = list(ids)
    recent = {}
    for _ in range(max_new):
        x = torch.tensor([out[-2048:]], dtype=torch.long, device="cuda")
        lg = model(x)
        lg = lg[0] if isinstance(lg, tuple) else lg
        nt = lg[0, -1].clone()
        if len(out) >= ban - 1:
            for b in recent.get(tuple(out[-(ban - 1):]), ()):
                nt[b] = -float("inf")
        nxt = int(nt.argmax())
        if len(out) >= ban - 1:
            recent.setdefault(tuple(out[-(ban - 1):]), set()).add(nxt)
        out.append(nxt)
        if nxt == EOS:
            break
    return tk.decode(out[len(ids):]).strip()


def extract(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.+?)(?:```|$)", text, re.S)
    code = m.group(1) if m else text
    m2 = re.search(r"(class\s+Solution.*|def\s+[a-zA-Z_]\w*\(.*)", code, re.S)
    return (m2.group(1) if m2 else code).strip()


def variants(code: str, fname: str):
    yield "asis", code
    if "class Solution" not in code:
        body = "\n".join("    " + l for l in code.splitlines())
        yield "wrapped", "class Solution:\n" + body
    else:
        yield "class", code
    #: 去掉 self
    yield "noself", re.sub(r"def\s+(\w+)\s*\(\s*self\s*,?\s*", r"def \1(", code)


def score(code: str, fname: str, args_list, exp_list):
    for tag, src in variants(code, fname):
        ok_all = True
        for args, exp in zip(args_list, exp_list):
            ns = {}
            try:
                exec(src, ns)
                fn = None
                if "class Solution" in src and ns.get("Solution"):
                    inst = ns["Solution"]()
                    fn = getattr(inst, fname, None)
                    if fn is None:
                        cands = [v for k, v in vars(ns["Solution"]).items()
                                 if callable(v) and not k.startswith("_")]
                        fn = cands[0] if len(cands) == 1 else None
                if fn is None:
                    fn = ns.get(fname)
                if fn is None:
                    ok_all = False
                    break
                if fn(*args) != exp:
                    ok_all = False
                    break
            except Exception:
                ok_all = False
                break
        if ok_all:
            return True, tag
    return False, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="arm")
    ap.add_argument("--max-new", type=int, default=300)
    a = ap.parse_args()
    tk = Tokenizer.from_file(TOK)
    model = build(a.ckpt)
    rows, full = [], 0
    for name, desc, fname, params, args_list, exp_list in PROBLEMS:
        sig = f"def {fname}({', '.join(params)}):"
        prompt = (f"用 Python 完成下面题目，只输出代码。\n题目：{desc}\n签名：{sig}\n"
                  f"答：\n```python\n")
        out = gen(model, tk, prompt, a.max_new)
        code = extract(out)
        ok, how = score(code, fname, args_list, exp_list)
        full += 1 if ok else 0
        rows.append({"name": name, "ok": ok, "how": how, "raw": out, "code": code})
        print(f"[{a.tag}] {name:<20}{'✅' if ok else '❌'} {how}", flush=True)
    print(f"\n=== {a.tag} easy-v2：{full}/20 通过（三约定取最优）===")
    json.dump(rows, open(f"/root/_lcE2_{a.tag}.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
