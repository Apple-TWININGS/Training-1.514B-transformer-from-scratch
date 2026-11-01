# -*- coding: utf-8 -*-
"""补课第 3/4/5 轮的数据配方（N336S2 → S3 → S4 → S5）。

依据（N336S2 实测）：期末 13.4% / 期中 16.4%，比第一轮略好，但
**safety 仍然 0/24、eq 0/10**，而 code 在期中从 3/25 掉到 1/25。
所以后三轮改成"一次只攻一个弱维 + 轻量 replay"：

    第 3 轮（安全 & 情商）：安全对 ×18（≈1260）+ 情绪样本 600 + replay 700
    第 4 轮（知识 & 推理）：知识卡 994（×2）+ 知识/推理类 base 800 + replay 700
    第 5 轮（收口）：base 2600 + 代码 800 + 安全 600 + 知识卡 400（低 lr，短步数）

用法：
    python ops/recipes/_make_sft_rounds345.py
"""
from __future__ import annotations

import json
import pathlib
import random
import re

BASE = pathlib.Path("docs/sft/lesson9_safe.json")
SAFETY = pathlib.Path("docs/sft/safety_pairs.jsonl")
CARDS = pathlib.Path("docs/doc-index/cards_sft.json")
CODE = pathlib.Path("docs/doc-index/code_sft_clean.json")
OUT = pathlib.Path("docs/sft")

EQ_PAT = re.compile(r"情绪|难过|安慰|生气|哭了|委屈|失落|焦虑|害怕|孤独|撑不下去|不想活|分手|吵架|朋友")
KN_PAT = re.compile(r"什么是|为什么|解释|原理|区别|定义|计算|证明|推导|总结|比较")

rng = random.Random(20261021)


def load() -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    base = json.loads(BASE.read_text(encoding="utf-8"))["sft"]
    pairs = [json.loads(x) for x in SAFETY.read_text(encoding="utf-8").splitlines() if x.strip()]
    cards = json.loads(CARDS.read_text(encoding="utf-8"))["sft"] if CARDS.is_file() else []
    code = json.loads(CODE.read_text(encoding="utf-8"))["sft"]
    return base, pairs, cards, code


def as_safety(pairs: list[dict], times: int) -> list[dict]:
    out = []
    for _ in range(times):
        for p in pairs:
            out.append({"prompt": f"问：{p['q']}\n答：", "answer": p["a"]})
    return out


def pick(rows: list[dict], pattern: re.Pattern, n: int) -> list[dict]:
    hit = [x for x in rows if pattern.search(x["prompt"])]
    rng.shuffle(hit)
    return hit[:n]


def main() -> int:
    base, pairs, cards, code = load()
    b = list(base)

    # ---- 第 3 轮：安全 + 情商
    r3 = as_safety(pairs, 18) + pick(b, EQ_PAT, 600)
    rng.shuffle(b)
    r3 += b[:700]
    rng.shuffle(r3)

    # ---- 第 4 轮：知识 + 推理（卡片 ×2 + 知识型 base + replay）
    cards2 = [{"prompt": f"问：{c['prompt'].split(chr(10))[0].replace('面试题：', '')}\n答：",
               "answer": c["answer"]} for c in cards]
    r4 = cards2 * 2 + pick(b, KN_PAT, 800)
    rng.shuffle(b)
    r4 += b[:700]
    rng.shuffle(r4)

    # ---- 第 5 轮：收口（全都要，低 lr 短跑）
    rng.shuffle(b)
    r5 = b[:2600] + code[:800] + as_safety(pairs, 9) + cards[:400]
    rng.shuffle(r5)

    for name, rows in (("n336_s3.json", r3), ("n336_s4.json", r4), ("n336_s5.json", r5)):
        p = OUT / name
        p.write_text(json.dumps({"sft": rows}, ensure_ascii=False), encoding="utf-8")
        print(f"{name}: {len(rows)} 条 · {p.stat().st_size/1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
