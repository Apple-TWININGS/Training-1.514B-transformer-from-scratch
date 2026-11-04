"""SFT 质量审计：找出该删的东西，先报告再动手。

不看不知道，一看才知道该删什么。检查六项：

1. **答案过短**（<30 字）：没有讲解价值
2. **答案过长**（>3000 字）：超出 SFT 答案规范
3. **问题过短**（<8 字）：信息不足，模型学不到"怎么问"
4. **模板化答案**：正文里数字/标点占比过高，或大量重复片段
5. **编号/目录噪声**：答案是"一、二、三、"这种纯目录，或大量 "(1) (2)"
6. **跨桶近似重复**：5-gram MinHash 抽样估计（全量比对不可行）

    py _audit_sft_quality.py --src docs/sft/buckets_dedup2
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import random
import re

CJK = re.compile(r"[\u4e00-\u9fff]")
ENUM = re.compile(r"^\s*(?:[一二三四五六七八九十]+[、.]|[（(]\d+[)）]|\d+[.)])\s*")


def sig5(text: str) -> set[str]:
    t = re.sub(r"\s+", "", text)
    if len(t) < 5:
        return {t}
    return {t[i:i + 5] for i in range(0, len(t) - 4, 3)}      #: 步长 3 取样，够用且省内存


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"docs\sft\buckets_dedup2")
    ap.add_argument("--sample", type=int, default=3000, help="每桶抽样条数（用于近重估计）")
    a = ap.parse_args()

    src = pathlib.Path(a.src)
    files = sorted(src.glob("*.jsonl"))
    print(f"{len(files)} 个桶\n")

    tot = 0
    issues = collections.Counter()
    per_bucket = []
    sigs: list[tuple[str, set[str]]] = []
    random.seed(5)

    for f in files:
        n = ans_short = ans_long = q_short = template = enum = 0
        lens = []
        rows = []
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            n += 1
            p = r.get("prompt") or ""
            ans = r.get("answer") or r.get("answer_zh") or ""
            la, lp = len(ans), len(p)
            lens.append(la)
            if la < 30:
                ans_short += 1
            elif la > 3000:
                ans_long += 1
            if lp < 8:
                q_short += 1
            #: 标点/数字/空白占比过高 → 疑似表格或格式垃圾
            junk = sum(1 for ch in ans if not CJK.match(ch) and not ch.isalnum())
            if la > 50 and junk / la > 0.45:
                template += 1
            #: 大量编号行 → 目录
            lines = [x for x in ans.splitlines() if x.strip()]
            if lines and sum(1 for x in lines if ENUM.match(x)) / len(lines) > 0.6 and len(lines) >= 5:
                enum += 1
            rows.append(r)
        lens.sort()
        p50 = lens[len(lens) // 2] if lens else 0
        p10 = lens[len(lens) // 10] if lens else 0
        per_bucket.append((f.name, n, p10, p50, ans_short, ans_long, q_short, template, enum))
        tot += n
        issues["答案过短"] += ans_short
        issues["答案过长"] += ans_long
        issues["问题过短"] += q_short
        issues["模板/格式垃圾"] += template
        issues["目录型答案"] += enum
        #: 抽样做近重估计
        for r in random.sample(rows, min(a.sample, len(rows))):
            sigs.append((f.name, sig5((r.get("prompt") or "") + (r.get("answer") or "")[:300])))

    print(f"{'桶':34s} {'条数':>8s} {'p10':>6s} {'p50':>6s} {'短':>6s} {'长':>4s} {'问短':>5s} {'垃圾':>5s} {'目录':>5s}")
    for row in sorted(per_bucket, key=lambda x: -x[1]):
        print(f"{row[0]:34s} {row[1]:8,d} {row[2]:6d} {row[3]:6d} {row[4]:6d} {row[5]:4d} {row[6]:5d} {row[7]:5d} {row[8]:5d}")

    print(f"\n合计 {tot:,} 条")
    print("问题分布：")
    for k, v in issues.most_common():
        print(f"  {k:14s} {v:8,d}  ({v/tot*100:.2f}%)")

    #: 近重估计（抽样内两两比对 O(n²) 太大 → 用前缀桶）
    print(f"\n跨桶近重（抽样 {len(sigs):,} 条）：")
    bucket_by_prefix: dict[str, list] = collections.defaultdict(list)
    for name, s in sigs:
        if not s:
            continue
        key = min(s)
        bucket_by_prefix[key].append((name, s))
    dup_pairs = 0
    dup_cross = 0
    for key, group in bucket_by_prefix.items():
        if len(group) < 2:
            continue
        for i in range(len(group)):
            for j in range(i + 1, min(len(group), i + 6)):
                a1, s1 = group[i]
                a2, s2 = group[j]
                inter = len(s1 & s2)
                if inter and inter / len(s1 | s2) >= 0.6:
                    dup_pairs += 1
                    if a1 != a2:
                        dup_cross += 1
    print(f"  近似重复对 {dup_pairs:,}（其中跨桶 {dup_cross:,}）")
    print(f"  估计全量重复率 {(dup_pairs / max(len(sigs), 1)) * 100:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
