# -*- coding: utf-8 -*-
"""A 类 17 题按 LCS 复核：把「真同题」和「只共享模板」分开。

对每条 A 类题，取当初命中的那条 SFT 样本，算 question 与 prompt/answer 的最长公共子串，
并把它打印出来 —— 共享的是任务内容还是问句套话，一眼可判。
"""
import json
import pathlib

AUD = json.loads(pathlib.Path("/root/_bench_audit_v1.json").read_text(encoding="utf-8"))
A = AUD["A_must_swap"]
d = json.loads(pathlib.Path("/root/autodl-tmp/sft/pair_v9.json").read_text(encoding="utf-8"))
items = d["sft"]


def norm(s):
    return "".join(ch for ch in str(s).lower() if not ch.isspace())


def lcs(a, b):
    a, b = norm(a), norm(b)
    best, span = 0, ""
    for i in range(len(a)):
        for j in range(i + best + 1, len(a) + 1):
            sub = a[i:j]
            if sub in b:
                if j - i > best:
                    best, span = j - i, sub
            else:
                break
    return best, span


print("A 类 %d 题\n" % len(A))
for x in sorted(A, key=lambda y: -y["ratio"]):
    it = items[x["sft_idx"]]
    q = x["q"]
    np_, sp_ = lcs(q, it.get("prompt", ""))
    na, sa = lcs(q, it.get("answer", ""))
    n, sp = (np_, sp_) if np_ >= na else (na, sa)
    side = "prompt" if np_ >= na else "answer"
    print("=" * 74)
    print("bench %-8s 原重叠 %.0f%%" % (x["qid"], 100 * x["ratio"]))
    print("  题面: %s" % q[:150].replace("\n", " ⏎ "))
    print("  SFT #%d [%s]" % (x["sft_idx"], it.get("tag")))
    print("  LCS  %d 字（%s 侧）:「%s」" % (n, side, sp))
    if n >= 12:
        print("  => 真同题")
    elif n >= 8:
        print("  => 大概率只共享套话，需人工确认")
    else:
        print("  => 只共享短语/模板")
