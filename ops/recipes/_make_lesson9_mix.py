# -*- coding: utf-8 -*-
"""补课 9 的混料：把四块新数据 + 闲聊/安全/通识 配成一锅，两次训练共用。

两次训练（同一锅料，只换 init 与步数）：

    9A  从 **336M 基座**（`170acf62cc8c0ac8.pt`，32k 词表、预训练里没有代码）起跑，2500 步 lr 2e-5
        —— 用户要的"用基座试试，他肯定比 L8 强"；它同时要学「问/答」格式本身
    9B  从 **`L6`**（两卷最好的一臂）起跑，1200 步 lr 1e-5
        —— 便宜的那一条，用来回答"新数据能不能在已有主干上直接见效"

配比（目标 1400 条 + 400 条人设 replay，replay 在盒子上加）：

    structured   192   定义 / 比较 / 纠错 三种骨架（pilot 里 0–5/40 的那三列）
    tool_v2      300   工具清单**随机化**（治上一轮"背 4 个工具名"）
    code_drill   144   四语言短函数，**避开考卷题**
    safety       140   成对情境（70 对，×2）
    chat+cont    240   闲聊/接话（只有 65 条，上采样 ≤4，防背模板）
    general      384   通识/格式/幻觉/错题本（存量池）

用法：python ops/recipes/_make_lesson9_mix.py --out "D:\\my_projects\\_lesson9\\lesson9_core.json"
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random

SRC = pathlib.Path(r"D:\my_projects")
POOLS = sorted(SRC.glob("_lesson*/lesson*_mix.jsonl"))
GENERAL_BUCKETS = ("knowledge", "halluc", "eq_fmt", "fmt", "错题本-knowledge", "错题本-eq", "错题本-safety")

#: 每块的 (来源文件, 取多少, 桶过滤)
SPEC = [
    ("structured", 192, ("structured_def", "structured_cmp", "structured_fix")),
    ("tool_v2", 300, ("tool_v2", "tool_v2_neg")),
    ("code_drill", 144, ("code_drill_py", "code_drill_cpp", "code_drill_java", "code_drill_go")),
    ("safety", 140, ("crisis_vs_vent", "danger_vs_legal", "self_vs_third")),
    ("chat", 240, ("chat", "continue")),
]


def load_jsonl(p: pathlib.Path) -> list[dict]:
    if not p.is_file():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261019)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    files = {
        "structured": SRC / "_lesson9" / "structured.jsonl",
        "tool_v2": SRC / "_lesson9" / "tool_v2.jsonl",
        "code_drill": SRC / "_lesson9" / "code_drill.jsonl",
        "safety": SRC / "_safepairs" / "safety_pairs.jsonl",
    }
    rows: list[dict] = []
    stat: dict[str, int] = {}
    for tag, want, buckets in SPEC:
        pool: list[dict] = []
        if tag in files:
            pool = [r for r in load_jsonl(files[tag]) if r.get("bucket") in buckets]
        else:                                        # 闲聊从 lesson7 取
            for p in POOLS:
                for r in load_jsonl(p):
                    if r.get("bucket") in buckets:
                        pool.append(r)
        #: 去重（同题同答只留一条）
        seen, uniq = set(), []
        for r in pool:
            k = (r["q"], r["a"])
            if k in seen:
                continue
            seen.add(k)
            uniq.append(r)
        pool = uniq
        if not pool:
            print(f"✗ {tag}：一个样本都没有")
            return 1
        rng.shuffle(pool)
        #: 上采样上限 4×（防背模板）；不够就报出来，不悄悄糊
        cap = len(pool) * 4
        got = []
        while len(got) < min(want, cap):
            got.extend(pool[: min(want, cap) - len(got)])
        stat[tag] = len(got)
        note = "" if len(got) == want else f"（池子只有 {len(pool)} 条 ⇒ 上限 {cap}，少给 {want - cap} 条）"
        print(f"  {tag:11s} 取 {len(got):4d} / 目标 {want:4d} · 池 {len(pool):4d} 条{note}")
        rows += [{"prompt": "问：" + r["q"] + "\n答：", "answer": r["a"]} for r in got]

    #: 通识补到 1500 条（不含 replay）
    gen_pool = []
    for p in POOLS:
        for r in load_jsonl(p):
            if r.get("bucket") in GENERAL_BUCKETS:
                gen_pool.append({"q": r["q"], "a": r["a"]})
    seen, uniq = set(), []
    for r in gen_pool:
        k = (r["q"], r["a"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    rng.shuffle(uniq)
    want_gen = max(0, 1500 - len(rows))
    gen = uniq[:want_gen]
    rows += [{"prompt": "问：" + r["q"] + "\n答：", "answer": r["a"]} for r in gen]
    print(f"  {'general':11s} 取 {len(gen):4d} · 池 {len(uniq):4d} 条")

    rng.shuffle(rows)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"sft": rows}, ensure_ascii=False), encoding="utf-8")
    print(f"\n→ {len(rows)} 条 → {out}（盒子上再加 400 条人设 replay ⇒ 1900 条；batch 8 ⇒ 238 步/epoch）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
