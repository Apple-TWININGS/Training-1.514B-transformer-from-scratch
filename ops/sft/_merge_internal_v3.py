# -*- coding: utf-8 -*-
"""把 376 条制度/工艺问答并入 SFT（先去重闸，再合并）。

判据：
  · 先用 5-gram 交集快速筛候选
  · 候选上算**最长公共子串（LCS）**：≥40 字视为实质重复 → 丢弃
    （同一制度域里措辞相近很正常，40 字逐字相同才算重复）
输出：pair_v9_clean2.json（原 pair_v9_clean.json 不动）
"""
import argparse
import json
import pathlib
from collections import Counter

N = 5
LCS_TH = 40


def norm(s):
    return "".join(ch for ch in str(s).lower() if not ch.isspace())


def grams(s, n=N):
    s = norm(s)
    return {s[i:i + n] for i in range(len(s) - n + 1)} if len(s) >= n else set()


def lcs(a, b, cap=400):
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
    ap.add_argument("--base", default="/root/autodl-tmp/sft/pair_v9_clean.json")
    ap.add_argument("--add", default="/root/autodl-tmp/sft/internal_v3_376.jsonl")
    ap.add_argument("--out", default="/root/autodl-tmp/sft/pair_v9_clean2.json")
    a = ap.parse_args()

    base = json.loads(pathlib.Path(a.base).read_text(encoding="utf-8"))
    items = base["sft"] if isinstance(base, dict) else base
    add = [json.loads(l) for l in pathlib.Path(a.add).read_text(encoding="utf-8").splitlines()
           if l.strip()]
    print("底集 %d 条 · 待并入 %d 条" % (len(items), len(add)), flush=True)

    new_g = [grams(r["prompt"] + r["answer"]) for r in add]
    allg = set().union(*new_g)
    cand = {i: [] for i in range(len(add))}
    for idx, it in enumerate(items):
        g = grams(str(it.get("prompt", ""))) | grams(str(it.get("answer", "")))
        if g & allg:
            for i, ng in enumerate(new_g):
                if ng & g:
                    cand[i].append(idx)
    print("有候选的待并入条目：%d/%d" % (sum(1 for v in cand.values() if v), len(add)),
          flush=True)

    kept, dropped = [], []
    for i, r in enumerate(add):
        best, hit = 0, None
        for idx in cand[i]:
            it = items[idx]
            L = max(lcs(r["prompt"], str(it.get("prompt", ""))),
                    lcs(r["answer"], str(it.get("answer", ""))))
            if L > best:
                best, hit = L, idx
        if best >= LCS_TH:
            dropped.append({"i": i, "lcs": best, "hit": hit,
                            "q": r["prompt"][:70]})
        else:
            kept.append(r)

    print("\n去重结果：保留 %d · 丢弃 %d（LCS ≥ %d 字）"
          % (len(kept), len(dropped), LCS_TH), flush=True)
    for d in dropped[:10]:
        print("  丢 LCS=%d  %s" % (d["lcs"], d["q"].replace("\n", " ")))

    merged = items + kept
    pathlib.Path(a.out).write_text(
        json.dumps({"sft": merged}, ensure_ascii=False), encoding="utf-8")
    tc = Counter(x.get("tag", "?") for x in merged)
    print("\n合并后 %d 条（原 %d + 新 %d）" % (len(merged), len(items), len(kept)))
    print("tag 前 12：")
    for k, v in tc.most_common(12):
        print("   %-18s %7d  %5.2f%%" % (k, v, 100 * v / len(merged)))
    print("\n写出 %s" % a.out)


if __name__ == "__main__":
    main()
