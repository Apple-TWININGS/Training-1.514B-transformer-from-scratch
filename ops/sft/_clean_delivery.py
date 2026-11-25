# -*- coding: utf-8 -*-
"""delivery 数据清洗：去重 + 去污染 + 去短样本（2026-11-25 审计后固化）。

规则（见 docs/sft/delivery去重审计-20261125.md）：
  1. (prompt, answer) 完全重复 → 只留 1；
  2. 与题库完全同题，或题面把题库题当子串且总长 <1.5 倍 → 删除（防污染）；
  3. 同一 prompt（归一化去空白）最多留 N 条（默认 2，按 tag 价值优先 + 答案长度）；
  4. 同一答案最多留 M 条（默认 2）；
  5. prompt/answer < 8 字符 → 删除。

用法：
  python ops/sft/_clean_delivery.py \
      --in docs/sft/V11数据集-20261126-delivery5.jsonl \
      --out docs/sft/V11数据集-20261126-delivery5-clean.jsonl
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import re

BENCH_PATHS = [
    "docs/bench/bench300-v3-1123.json",
    "docs/_archive-610-20261123/dist/20261122/bench/tool_125.json",
    "docs/_archive-610-20261123/dist/20261122/bench/supp_200.json",
    "docs/bench/letter30.json",
    "docs/bench/bench_en_150.json",
]
#: 同一 prompt 撞车时，保留谁：数值越小越优先
#: prompt/答案 上限只对「聊天/人设类」生效；技术块(工具/翻译/知识)保留参数变体
CAP_TAGS = {"chat_multi_nc", "chat_multi_lccc", "persona", "empathy_safety", "crisis",
            "empathy_mid", "talk", "letter", "letter_para"}
TAG_PRIORITY = ["letter_para", "halluc", "safety", "tool_call", "translation", "persona",
                "empathy_safety", "crisis", "identity", "errbook", "letter", "biz",
                "knowledge", "know", "cot_zh", "code_exec", "chat_multi_lccc",
                "chat_multi_nc", "tool", "text"]


def norm(s: str) -> str:
    return re.sub(r"\s+", "", str(s or ""))


def load_bench(root: pathlib.Path) -> tuple[set[str], list[str]]:
    qs: list[str] = []
    for rel in BENCH_PATHS:
        p = root / rel
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        items = d.get("items") if isinstance(d, dict) else d
        for it in items:
            q = it.get("q") or it.get("prompt") or ""
            if q:
                qs.append(norm(q))
    return set(qs), [q for q in set(qs) if len(q) >= 12]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--prompt-cap", type=int, default=2)
    ap.add_argument("--answer-cap", type=int, default=2)
    ap.add_argument("--min-chars", type=int, default=8)
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    bq, blong = load_bench(root)
    rows = [json.loads(l) for l in pathlib.Path(a.inp).open(encoding="utf-8")]
    pri = {t: i for i, t in enumerate(TAG_PRIORITY)}

    dropped = collections.Counter()
    seen_pair: set[str] = set()
    stage1 = []
    for r in rows:
        pr, an, tag = str(r.get("prompt") or ""), str(r.get("answer") or ""), str(r.get("tag") or "")
        n = norm(pr)
        if len(n) < a.min_chars or len(an) < a.min_chars:
            dropped["too_short"] += 1
            continue
        h = hashlib.md5((pr + "\x00" + an).encode()).hexdigest()
        if h in seen_pair:
            dropped["exact_dup"] += 1
            continue
        if n in bq:
            dropped["bench_exact"] += 1
            continue
        if any(q in n and len(n) < 1.5 * len(q) for q in blong):
            dropped["bench_embedded"] += 1
            continue
        seen_pair.add(h)
        stage1.append({"prompt": pr, "answer": an, "tag": tag,
                       "_pri": pri.get(tag, 99), "_al": len(an), "_n": n})

    by_prompt = collections.defaultdict(list)
    for r in stage1:
        by_prompt[r["_n"]].append(r)
    stage2 = []
    for n, group in by_prompt.items():
        group.sort(key=lambda r: (r["_pri"], -r["_al"]))
        if group[0]["tag"] in CAP_TAGS:
            stage2 += group[:a.prompt_cap]
            dropped["prompt_cap"] += max(0, len(group) - a.prompt_cap)
        else:
            stage2 += group

    ans_count = collections.Counter()
    final = []
    for r in stage2:
        h = hashlib.md5(r["answer"].encode()).hexdigest()
        if r["tag"] in CAP_TAGS and ans_count[h] >= a.answer_cap:
            dropped["answer_cap"] += 1
            continue
        ans_count[h] += 1
        final.append({"prompt": r["prompt"], "answer": r["answer"], "tag": r["tag"]})

    out = pathlib.Path(a.out)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in final), encoding="utf-8")
    print(f"输入 {len(rows)} → 输出 {len(final)}（−{len(rows)-len(final)}，"
          f"{(len(rows)-len(final))/len(rows)*100:.1f}%）")
    print("删除原因:", dict(dropped))
    print("标签分布 top10:", collections.Counter(r["tag"] for r in final).most_common(10))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
