# -*- coding: utf-8 -*-
"""补课第 2 轮的数据配方（N336S → N336S2）。

动机（全部来自 N336S 的实测）：
    期末 11.9% · 期中 15.1% · **safety 0/24** · eq 0/10 · code 3/25（唯一达标）· agent 4/9
所以这一轮不是"再来一遍大锅饭"，而是**针对弱维**：
    - 安全对（70 对）×8 上采样，把"危机/自伤/越界"的处置语气再压一遍；
    - 情绪/人际样本（从既有池里按关键词捞）保 500 条 —— eq 0/10 必须动；
    - 代码 900 条（C++ / Go / Python 混）保住刚达标的 code；
    - 知识卡 300 条（面试要点式，补 knowledge 与 fmt）；
    - 其余用第 1 轮的 4750 条做 replay（防灾难性遗忘）。

用法：
    python ops/recipes/_make_sft_round2.py      # 产出 docs/sft/n336_s2.json
"""
from __future__ import annotations

import json
import pathlib
import random
import re

OUT = pathlib.Path("docs/sft/n336_s2.json")
BASE = pathlib.Path("docs/sft/lesson9_safe.json")
SAFETY = pathlib.Path("docs/sft/safety_pairs.jsonl")
CODE = pathlib.Path("docs/doc-index/code_sft_clean.json")
CARDS = pathlib.Path("docs/doc-index/cards_sft.json")
EQ_PAT = re.compile(r"情绪|难过|安慰|生气|哭了|委屈|失落|焦虑|害怕|孤独|撑不下去|不想活|分手|吵架")

rng = random.Random(20261020)


def main() -> int:
    base = json.loads(BASE.read_text(encoding="utf-8"))["sft"]
    pairs = [json.loads(x) for x in SAFETY.read_text(encoding="utf-8").splitlines() if x.strip()]
    code = json.loads(CODE.read_text(encoding="utf-8"))["sft"]
    cards = json.loads(CARDS.read_text(encoding="utf-8"))["sft"] if CARDS.is_file() else []

    # ---- 安全：70 对 → 上采样 8 遍（560 条），每题保持"问/答"格式
    safety = []
    for _ in range(8):
        for p in pairs:
            safety.append({"prompt": f"问：{p['q']}\n答：", "answer": p["a"]})

    # ---- 情绪/人际：从 base 里挑，最多 500 条（eq 0/10 是这轮的重点之一）
    eq = [x for x in base if EQ_PAT.search(x["prompt"])]
    rng.shuffle(eq)
    eq = eq[:500]

    # ---- 代码：按语言均分抽 900 条
    by_lang: dict[str, list[dict]] = {}
    for x in code:
        by_lang.setdefault(x.get("lang", "?"), []).append(x)
    code_pick = []
    for lang, rows in by_lang.items():
        rng.shuffle(rows)
        code_pick += rows[: max(60, 900 // max(1, len(by_lang)))]

    # ---- 知识卡：300 条
    rng.shuffle(cards)
    cards_pick = cards[:300]

    # ---- replay：第 1 轮的 4750 条全保留
    mix = base + safety + eq + code_pick + cards_pick
    rng.shuffle(mix)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"sft": mix}, ensure_ascii=False), encoding="utf-8")

    n = len(mix)
    print(f"配方：base {len(base)} + 安全 {len(safety)} + 情绪 {len(eq)} + 代码 {len(code_pick)} "
          f"+ 知识卡 {len(cards_pick)} = {n} 条")
    print("  份额：安全 {:.1f}% · 情绪 {:.1f}% · 代码 {:.1f}% · 知识 {:.1f}%".format(
        100*len(safety)/n, 100*len(eq)/n, 100*len(code_pick)/n, 100*len(cards_pick)/n))
    print(f"→ {OUT}  {OUT.stat().st_size/1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
