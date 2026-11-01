# -*- coding: utf-8 -*-
"""为 M500 生成三段课程表：从 manifest 现读存量，按"目标总遍数"反推每段权重。

为什么反推而不是手写权重：
  · 手写 `zh:6,en:2,...` 之后"每路被看几遍"是算出来的副产品，很容易某一路悄悄被看 5 遍；
  · 这里反过来：先定**每路全程目标遍数**（知识密集的路给 1.5–2.5 遍，网页底座 0.6 遍），
    再按段分配，最后 `epochs_of` 复核。超上限就报错，不靠人眼。
"""
from __future__ import annotations

import json
import pathlib
import sys

sys.stdout.reconfigure(encoding="utf-8")

CORPUS = pathlib.Path("/root/autodl-tmp/corpus-65k")
BUDGET = 10e9

#: 全程目标遍数（每路相对自己存量被看几遍）
TARGET = {
    "zh": 0.60, "en": 0.75, "code": 1.00,
    "novel": 0.75, "news": 0.70, "ic2_lit": 0.80,
    "qa": 0.80, "qa2": 0.80, "dialogue": 0.80, "forum": 0.80,
    "wiki2": 2.00, "wiki-zh": 2.00, "classic": 2.50,
    "math2": 1.50, "mathwp": 1.50, "tool": 1.50, "tool2": 1.50,
    "law": 1.30, "ic2_code": 1.30, "med": 0.70, "med2": 0.80, "med3": 0.50,
    "ic2_tech": 1.30, "ic2_film": 1.00, "ic2_news": 0.80, "math": 0.80,
}

#: 三段：底座 → 加对话 → 加代码与推理。值 = 该路"全程遍数"里有多少比例落在这段
STAGES = [
    (0.00, "底座（知识+百科+长文）", {
        "zh": .55, "en": .55, "code": .25, "novel": .35, "news": .50, "ic2_lit": .35,
        "qa": .20, "wiki2": .60, "wiki-zh": .60, "classic": .45,
        "med": .60, "med2": .60, "med3": .60, "law": .40,
    }),
    (0.45, "加对话与口语", {
        "zh": .25, "en": .25, "code": .35, "novel": .35, "news": .25, "ic2_lit": .35,
        "qa": .40, "qa2": .60, "dialogue": .60, "forum": .60,
        "wiki2": .20, "wiki-zh": .20, "classic": .30,
        "med": .25, "med2": .25, "med3": .25, "law": .30,
    }),
    (0.75, "加代码与推理", {
        "zh": .20, "en": .20, "code": .40, "novel": .30, "news": .25, "ic2_lit": .30,
        "qa": .40, "qa2": .40, "dialogue": .40, "forum": .40,
        "wiki2": .20, "wiki-zh": .20, "classic": .25,
        "med": .15, "med2": .15, "med3": .15, "law": .30,
        "math2": 1.00, "mathwp": 1.00, "tool": 1.00, "ic2_code": 1.00,
        "tool2": 1.00, "ic2_tech": 1.00, "ic2_film": 1.00, "ic2_news": 1.00, "math": 1.00,
    }),
]

CAP = 2.6   #: 任何一路全程超过这个遍数就拒绝（"背下来"而不是"学会"）


def main() -> int:
    man = json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))
    have = {k: v["train_tokens"] for k, v in man["profiles"].items()}
    print(f"语料 {len(have)} 路 · {sum(have.values())/1e9:.3f}B token · 预算 {BUDGET/1e9:.0f}B\n")

    #: 每段的 token 预算
    fr = [s[0] for s in STAGES] + [1.0]
    seg_tok = [(fr[i + 1] - fr[i]) * BUDGET for i in range(len(STAGES))]

    specs, proj = [], []
    for i, (frac, name, share) in enumerate(STAGES):
        w = {}
        for prof, sh in share.items():
            if prof not in have:
                print(f"  ⚠️ 课程表里的 {prof} 不在语料里 ⇒ 跳过")
                continue
            if prof not in TARGET:
                print(f"  ⚠️ {prof} 没有目标遍数 ⇒ 跳过")
                continue
            ep_stage = TARGET[prof] * sh              #: 这一段要吃多少遍
            w[prof] = ep_stage * have[prof] / seg_tok[i]   #: 换算成"占本段的份额"
        s = sum(w.values())
        w = {k: v / s for k, v in w.items()}
        specs.append(w)
        proj.append({k: v * seg_tok[i] / have[k] for k, v in w.items()})
        print(f"  段 {i+1} [{frac:.2f}→{fr[i+1]:.2f}] {name} · 预算 {seg_tok[i]/1e9:.2f}B "
              f"· {len(w)} 路 · 份额和 {s:.3f}")

    #: ---- 复核：每路全程遍数 ----
    print(f"\n{'profile':10}{'存量M':>9}{'目标':>7}{'实际':>7}{'段1':>7}{'段2':>7}{'段3':>7}")
    bad = 0
    for prof in sorted(have, key=lambda k: -have[k]):
        tot = 0.0
        cells = []
        for i in range(len(STAGES)):
            e = proj[i].get(prof, 0.0)
            cells.append(e)
            tot += e
        tgt = TARGET.get(prof, 0.0)
        flag = ""
        if tot > CAP:
            flag = "  ✗ 超上限"; bad += 1
        elif tgt and abs(tot - tgt) > 0.06:
            flag = "  ⚠️ 与目标差 >0.06"
        print(f"{prof:10}{have[prof]/1e6:9.0f}{tgt:7.2f}{tot:7.2f}"
              f"{cells[0]:7.2f}{cells[1]:7.2f}{cells[2]:7.2f}{flag}")

    #: ---- 写课程表（喂给 --curriculum）----
    parts = []
    for i, w in enumerate(specs):
        top = sorted(w.items(), key=lambda kv: -kv[1])
        spec = ",".join(f"{k}:{v:.4f}" for k, v in top if v > 0)
        parts.append(f"{fr[i]}|{spec}")
    cur = ";".join(parts)
    pathlib.Path("/root/autodl-tmp/_m500_curriculum.txt").write_text(cur + "\n", encoding="utf-8")
    print(f"\n课程表已写 /root/autodl-tmp/_m500_curriculum.txt （{len(cur)} 字符）")
    if bad:
        print(f"✗ 有 {bad} 路超上限 ⇒ 不许起")
        return 1
    print("✓ 所有路的全程遍数都在上限内")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
