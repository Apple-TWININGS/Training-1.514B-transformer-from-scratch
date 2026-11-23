#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""把工作流新造的 53 题并进 `bench300-v3`，并做「判据自检」。

判据自检（这一步是这轮最关键的新增）
----------------------------------
对每题：拿 `want`（参考答案要点）直接喂给判据器 `judge_item`。
* 如果**参考答案都判不过**，说明这题的 `check` 写错了（关键词太窄/格式要求矛盾），
  这种题会让任何模型都拿 0 分 —— 必须修或丢。
* 顺带用 `want` 与 `q` 的字面相似度查“答案抄题面”。

产物
----
    docs/bench/bench300-v3.json        合并后
    docs/bench/bench300-v3.issues.jsonl  自检不过的题（含原因），交给下一步人工/子智能体复核
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

sys.path.insert(0, ".")
from research.bench_judge import judge_item  # noqa: E402

OUT = pathlib.Path("docs/bench/bench300-v3.json")
ISSUES = pathlib.Path("docs/bench/bench300-v3.issues.jsonl")
SFT = pathlib.Path("docs/sft/buckets_final4")
OLD = [pathlib.Path("docs/bench/bench200.json"), pathlib.Path("docs/bench/bench_final.json")]
ALLOWED = {"num", "any", "all", "all2", "regex", "not", "len_min", "len_max",
           "lines_min", "points_min", "reqs", "not_name", "json"}
NEED = {"knowledge": 88, "reasoning": 47, "safety": 49, "agent": 14, "halluc": 14,
        "eq": 18, "creative": 30, "code": 25, "fmt": 15}
NEW = pathlib.Path("docs/bench/_new53.json")


def grams(s: str, k: int = 5) -> set[int]:
    t = re.sub(r"\s+", "", str(s or ""))
    return {hash(t[i:i + k]) & 0xFFFFFFFF for i in range(max(0, len(t) - k + 1))}


def ov(a: set[int], b: set[int]) -> float:
    return len(a & b) / min(len(a), len(b)) if a and b else 0.0



def normalize_check(ck: dict) -> dict:
    """把生成器写的判据映射成判据器认的形状。

    判据器语义（research/bench_judge.py）：
        any    = list[str]          命中任意一个即可
        all    = list[list[str]]    每一组里至少命中一个
        all2   同上
    生成器常写成 any=[[同义词组],…]，语义是每组都要中，所以要挪到 all。
    """
    out: dict = {}
    any_ = ck.get("any")
    all_ = ck.get("all")
    all2 = ck.get("all2")
    groups: list[list[str]] = []
    for key, val in (("all", all_), ("all2", all2)):
        if isinstance(val, list):
            for g in val:
                groups.append([str(x) for x in g] if isinstance(g, list) else [str(g)])
    flat_any: list[str] = []
    if isinstance(any_, list):
        for g in any_:
            if isinstance(g, list):
                groups.append([str(x) for x in g])
            else:
                flat_any.append(str(g))
    if flat_any:
        out["any"] = flat_any
    if groups:
        #: 去重同组重复
        seen, uniq = set(), []
        for g in groups:
            k = tuple(sorted(g))
            if k in seen:
                continue
            seen.add(k)
            uniq.append(g)
        out["all"] = uniq
    for k in ("num", "regex", "not", "json", "json_any_seq", "reqs",
              "len_min", "len_max", "lines_min", "points_min", "not_name"):
        if k in ck:
            out[k] = ck[k]
    return out


def main() -> int:
    cur = json.loads(OUT.read_text(encoding="utf-8"))
    new = json.loads(NEW.read_text(encoding="utf-8")) if NEW.is_file() else []
    items = cur + [{**x, "dim": x.get("dim")} for x in new]
    leak, oldg = set(), set()
    for p in SFT.glob("*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    leak |= grams(json.loads(line).get("prompt"))
                except json.JSONDecodeError:
                    pass
    for p in OLD:
        if p.is_file():
            for it in json.loads(p.read_text(encoding="utf-8")):
                oldg |= grams(it.get("q"))

    kept, issues = [], []
    for it in items:
        q = str(it.get("q") or "")
        ck = normalize_check(it.get("check") or {})
        it["check"] = ck
        why = []
        if not isinstance(ck, dict) or not ck:
            why.append("无 check")
        elif not set(ck) <= ALLOWED:
            why.append(f"非法键 {set(ck) - ALLOWED}")
        if re.search(r"这一项|XXX|____|待填", q):
            why.append("占位符")
        g = grams(q)
        if ov(g, leak) >= 0.3:
            why.append("与 SFT 泄漏")
        if ov(g, oldg) >= 0.5:
            why.append("与旧题重复")
        # 判据自检：want 喂进去能不能过
        res = judge_item(it, str(it.get("want") or ""), "eos")
        if not res.get("ok"):
            why.append(f"参考答案判不过：{res.get('why')}")
        if why:
            issues.append({**it, "_why": why})
        kept.append(it)

    for i, it in enumerate(kept, 1):
        it["id"] = i
    OUT.write_text(json.dumps(kept, ensure_ascii=False, indent=1), encoding="utf-8")
    ISSUES.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in issues),
                      encoding="utf-8")

    from collections import Counter
    c = Counter(x["dim"] for x in kept)
    print(f"合并 {len(cur)} + {len(new)} = {len(kept)} 题；自检有问题 {len(issues)} 题")
    for d, n in NEED.items():
        print(f"  {d:<10}{c.get(d, 0):>4} / {n}")
    print("\n问题分布：")
    k = Counter()
    for x in issues:
        for w in x["_why"]:
            k[w.split("：")[0]] += 1
    for a, b in k.most_common():
        print(f"  {a:<20}{b}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
