# -*- coding: utf-8 -*-
"""按 mix.json 的比例采样视觉训练数据（2026-11-12）

数据组织约定：每个类别一个 JSONL，每行 ``{"image": "<路径>", "text": "<目标文本>"}``，
放在 ``<data-root>/<category>/pairs.jsonl``。采样器按配比抽类别，再从该类别随机取一条。

配比有**下限校验**：文档类低于 floors 里的值直接报错 —— 防止把业务能力配没。
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict


def load_mix(path):
    mix = json.load(open(path, encoding="utf-8"))
    for stage in ("stage1_alignment", "stage2_instruct"):
        d = {k: float(v) for k, v in mix[stage].items() if not k.startswith("_")}
        s = sum(d.values())
        if abs(s - 1.0) > 0.02:
            raise SystemExit(f"{stage} 比例合计 {s:.3f}，应接近 1.0")
        mix[stage] = d
    return mix


def check_floors(mix, stage):
    floors = {k: v for k, v in mix.get("floors", {}).items() if not k.startswith("_")}
    for key, floor in floors.items():
        st, cat = key.split(".", 1)
        if st != stage:
            continue
        if mix[stage].get(cat, 0.0) + 1e-9 < float(floor):
            raise SystemExit(
                f"❌ {key} 配比 {mix[stage].get(cat, 0):.2f} 低于下限 {floor}："
                f"把业务能力配没了，请改 mix.json")


class MixSampler:
    def __init__(self, root, mix_path, stage):
        self.mix = load_mix(mix_path)
        if stage not in ("stage1_alignment", "stage2_instruct"):
            raise SystemExit(f"未知阶段 {stage}")
        check_floors(self.mix, stage)
        self.stage = stage
        self.share = self.mix[stage]
        self.data = {}
        for cat, w in sorted(self.share.items(), key=lambda kv: -kv[1]):
            p = os.path.join(root, cat, "pairs.jsonl")
            if not os.path.isfile(p):
                continue
            rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
            if rows:
                self.data[cat] = rows
                print(f"  {cat:<12} 比例 {w:.2f} · {len(rows):>7,} 条")
        missing = [c for c in self.share if c not in self.data and self.share[c] > 0]
        if missing:
            print(f"  ⚠️ 缺数据（跳过）：{missing}")
        if not self.data:
            raise SystemExit("没有任何类别的数据")
        #: 权重按「有数据的类别」重新归一
        tot = sum(self.share[c] for c in self.data)
        self.weights = {c: self.share[c] / tot for c in self.data}
        self.cats = list(self.weights)
        self.probs = [self.weights[c] for c in self.cats]
        floors = self.mix.get("batch_floor", {})
        self.floors = {k: v for k, v in floors.items() if not k.startswith("_")}
        self.rng = random.Random(20261112)
        self.counts = defaultdict(int)

    def batch(self, n):
        """先按 batch_floor 塞保底样本，其余按配比抽。

        为什么需要保底：文档类切块后单条序列 ×4，为了控制算力把占比压到 8%，
        结果一个 batch 里常常一条文档都没有 —— 投影层见不到文档特征。
        """
        out = []
        floors = self.floors.get(self.stage, {})
        for cat, k in floors.items():
            if cat in self.data:
                for _ in range(min(int(k), n)):
                    out.append((cat, self.rng.choice(self.data[cat])))
                    self.counts[cat] += 1
        while len(out) < n:
            c = self.rng.choices(self.cats, weights=self.probs, k=1)[0]
            out.append((c, self.rng.choice(self.data[c])))
            self.counts[c] += 1
        self.rng.shuffle(out)
        return out[:n]

    def report(self):
        tot = sum(self.counts.values()) or 1
        return " · ".join(f"{c}:{100*v/tot:.0f}%" for c, v in
                          sorted(self.counts.items(), key=lambda kv: -kv[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/root/autodl-tmp/vlm_data/mix")
    ap.add_argument("--mix", default=os.path.join(os.path.dirname(__file__), "mix.json"))
    ap.add_argument("--stage", default="stage1_alignment")
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    s = MixSampler(a.root, a.mix, a.stage)
    s.batch(a.n)
    print(f"\n抽样 {a.n} 条 → {s.report()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
