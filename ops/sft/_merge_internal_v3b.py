# -*- coding: utf-8 -*-
"""把 376 条制度/工艺问答并入 SFT（v2：倒排索引，快 100 倍以上）。

上一版 O(583k × 376) 的写法跑了 10 分钟没出结果，已废弃。
本版：
  1) 为 376 条建倒排索引：5-gram → 哪些新条目包含它
  2) 扫底集时只取「命中任意 5-gram」的新条目 id（通常 0-3 个），再算 LCS
  3) LCS ≥ 40 字视为实质重复 → 丢弃
"""
import argparse
import json
import pathlib
from collections import Counter, defaultdict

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

    inv = defaultdict(set)
    for i, r in enumerate(add):
        for g in grams(r["prompt"]) | grams(r["answer"]):
            inv[g].add(i)
    print("倒排索引 5-gram 键数 %d" % len(inv), flush=True)

    best = {}
    for idx, it in enumerate(items):
        g = grams(str(it.get("prompt", ""))) | grams(str(it.get("answer", "")))
        hit = set()
        for x in g:
            s = inv.get(x)
            if s:
                hit |= s
        if not hit:
            continue
        for i in hit:
            L = max(lcs(add[i]["prompt"], str(it.get("prompt", ""))),
                    lcs(add[i]["answer"], str(it.get("answer", ""))))
            if L > best.get(i, (0, None))[0]:
                best[i] = (L, idx)
        if (idx + 1) % 100000 == 0:
            print("  扫 %d/%d" % (idx + 1, len(items)), flush=True)

    kept = [r for i, r in enumerate(add) if best.get(i, (0,))[0] < LCS_TH]
    dropped = [(best[i][0], i) for i in best if best[i][0] >= LCS_TH]
    dropped.sort(reverse=True)
    print("\n去重：保留 %d · 丢弃 %d（LCS ≥ %d 字）"
          % (len(kept), len(dropped), LCS_TH), flush=True)
    for L, i in dropped[:10]:
        print("  丢 LCS=%d  %s" % (L, add[i]["prompt"][:70].replace("\n", " ")))

    merged = items + kept
    pathlib.Path(a.out).write_text(json.dumps({"sft": merged}, ensure_ascii=False),
                                   encoding="utf-8")
    tc = Counter(x.get("tag", "?") for x in merged)
    print("\n合并后 %d 条（原 %d + 新 %d）" % (len(merged), len(items), len(kept)))
    print("tag 前 12：")
    for k, v in tc.most_common(12):
        print("   %-18s %7d  %5.2f%%" % (k, v, 100 * v / len(merged)))
    print("\n写出 %s" % a.out)


if __name__ == "__main__":
    main()
