# -*- coding: utf-8 -*-
"""把 600 条工具能力样本并入 SFT（按"去样板后的任务文本"去重）。

为什么不用上一版判据：工具类 prompt 有大量共有样板
（「可用工具：… 已完成：1) … 下一步？」），直接算 LCS 会让候选爆炸且误判。
本版先剥掉样板，只比较**任务文本 + 答案**。
"""
import argparse
import json
import pathlib
import re
from collections import Counter

LCS_TH = 40


def norm(s):
    return "".join(ch for ch in str(s).lower() if not ch.isspace())


def clean_prompt(p: str) -> str:
    """剥掉可用工具列表 / 已完成步骤 / 固定尾句，只留任务本身。"""
    t = str(p)
    t = re.sub(r"可用工具[:：].*?(?=\n|$)", "", t)
    t = re.sub(r"已完成[:：].*?(?=\n|$)", "", t, flags=re.S)
    t = re.sub(r"下一步？|只输出.*$|问：|答：", "", t)
    return norm(t)


def grams(s, n=5):
    s = norm(s)
    return {s[i:i + n] for i in range(len(s) - n + 1)} if len(s) >= n else set()


def lcs(a, b, cap=200):
    a = norm(a)[:cap]
    b = norm(b)
    best = 0
    for i in range(len(a)):
        for j in range(i + best + 1, len(a) + 1):
            if a[i:j] in b:
                best = j - i
            else:
                break
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/root/autodl-tmp/sft/pair_v9_clean2.json")
    ap.add_argument("--add", default="/root/autodl-tmp/sft/tool_gaps_600.jsonl")
    ap.add_argument("--out", default="/root/autodl-tmp/sft/pair_v9_clean3.json")
    a = ap.parse_args()

    base = json.loads(pathlib.Path(a.base).read_text(encoding="utf-8"))
    items = base["sft"] if isinstance(base, dict) else base
    add = [json.loads(l) for l in pathlib.Path(a.add).read_text(encoding="utf-8").splitlines()
           if l.strip()]
    print("底集 %d · 待并入 %d" % (len(items), len(add)), flush=True)

    #: 只对「工具类底集」建索引，全库扫没意义
    TAGS = {"tool_seed", "tool_multi", "tool_hard", "tool_none", "tool_no_list",
            "tool_lookup_ce", "tool_note_add", "loop_call", "loop_final", "tool_call"}
    pool = [(i, x) for i, x in enumerate(items) if x.get("tag") in TAGS]
    print("工具类底集 %d 条（只需在这个池子里查重）" % len(pool), flush=True)

    inv = {}
    for k, (i, x) in enumerate(pool):
        for g in grams(clean_prompt(x.get("prompt", ""))) | grams(x.get("answer", "")):
            inv.setdefault(g, set()).add(k)
    print("索引键 %d" % len(inv), flush=True)

    kept, dropped = [], []
    for r in add:
        cand = set()
        for g in grams(clean_prompt(r["prompt"])) | grams(r["answer"]):
            s = inv.get(g)
            if s:
                cand |= s
        best, hit = 0, None
        for k in cand:
            i, x = pool[k]
            L = max(lcs(clean_prompt(r["prompt"]), clean_prompt(x.get("prompt", ""))),
                    lcs(r["answer"], x.get("answer", "")))
            if L > best:
                best, hit = L, i
        if best >= LCS_TH:
            dropped.append((best, r["tag"], r["prompt"][:60]))
        else:
            kept.append(r)

    print("\n去重：保留 %d · 丢弃 %d（LCS ≥ %d）" % (len(kept), len(dropped), LCS_TH))
    for L, t, q in sorted(dropped, reverse=True)[:8]:
        print("  丢 LCS=%d [%s] %s" % (L, t, q.replace("\n", " ")))

    merged = items + kept
    pathlib.Path(a.out).write_text(json.dumps({"sft": merged}, ensure_ascii=False),
                                   encoding="utf-8")
    tc = Counter(x.get("tag", "?") for x in merged)
    tool_n = sum(tc.get(t, 0) for t in TAGS)
    print("\n合并后 %d 条（原 %d + 新 %d）" % (len(merged), len(items), len(kept)))
    print("工具类合计 %d 条（%.3f%%）" % (tool_n, 100 * tool_n / len(merged)))
    print("新增各类型：", dict(Counter(r["tag"] for r in kept)))
    print("写出 %s" % a.out)


if __name__ == "__main__":
    main()
