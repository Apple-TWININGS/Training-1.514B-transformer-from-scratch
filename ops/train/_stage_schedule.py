"""分期调度器：把 MiniCPM5 的 Base → Mid → Decay 配方落到我们的训练循环里。

学的是它的「智能密度」思路，不是它的 8T token
-----------------------------------------------
它 8T 我们跑不起（8T / 35k tok/s = 7.2 年）。但它在**同样的 token 预算里**
靠两件事提升了密度：**分段的学习率** 和 **分段的数据配比**。这两件事零额外算力。

三个阶段的默认配方
------------------
    base   75% token   稳定 LR（warmup 后恒定）· v20 自然配比
    mid    18% token   LR × 0.2             · 数学/代码/书加权（强化目标能力）
    decay   7% token   LR 线性 → 0            · 最高质量子集（退火）

用法
----
    python _train_1b_stream.py --stages base=0.75,mid=0.18,decay=0.07 \
        --mix '{"mid": {"math":2.0,"code":1.5,"book":3.0},
                "decay": {"math":3.0,"code":1.0,"book":5.0}}' \
        --mid-lr 0.2

`--mix` 的键是**profile 名里的正则**（作用于 v20 的 78 个 profile），值是该阶段对
该 profile 权重的**乘数**；没命中的 profile 权重保持 1.0。权重按「profile 的 token 总量
× 乘数」决定抽到该 profile 分片的概率 —— 这样加权是**按 token**、不是按分片个数。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field


@dataclass
class Stage:
    name: str
    frac: float                  #: 占总步数的比例
    lr_factor: float             #: 相对峰值 LR 的系数
    decay_to_zero: bool = False  #: 是否在该阶段内把 LR 线性降到 0
    mix: dict[str, float] = field(default_factory=dict)


@dataclass
class Plan:
    stages: list[Stage]

    def __post_init__(self):
        tot = sum(s.frac for s in self.stages)
        if abs(tot - 1.0) > 1e-6:
            for s in self.stages:
                s.frac /= tot

    # ── 查询 ───────────────────────────────────────────────────
    def locate(self, step: int, total: int) -> tuple[Stage, float, int]:
        """返回 (stage, 阶段内进度 0..1, 阶段序号)。"""
        acc = 0.0
        for i, s in enumerate(self.stages):
            end = acc + s.frac
            if step / total <= end + 1e-9 or i == len(self.stages) - 1:
                inner = (step / total - acc) / max(s.frac, 1e-9)
                return s, min(1.0, max(0.0, inner)), i
            acc = end
        return self.stages[-1], 1.0, len(self.stages) - 1

    def lr_scale(self, stage: Stage, inner: float) -> float:
        """阶段内的 LR 系数（再乘到峰值 LR 上）。"""
        if stage.decay_to_zero:
            #: 退火：从本阶段起点系数线性降到 0（前半段平、后半段收尾更稳也可改）
            return stage.lr_factor * (1.0 - inner)
        return stage.lr_factor

    def weights_for(self, stage: Stage) -> dict[str, float]:
        return dict(stage.mix)


def parse_plan(stages_spec: str, mix_json: str = "", mid_lr: float = 0.2,
               decay_lr_start: float = 0.2) -> Plan:
    """`stages_spec` 形如 `base=0.75,mid=0.18,decay=0.07`。"""
    fracs = {}
    for part in stages_spec.split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split("=")
        fracs[k.strip()] = float(v)
    mix = json.loads(mix_json) if mix_json.strip() else {}
    stages = []
    for name, f in fracs.items():
        if name == "base":
            st = Stage(name, f, 1.0, False, {})
        elif name == "mid":
            st = Stage(name, f, mid_lr, False, mix.get("mid", {}))
        elif name == "decay":
            st = Stage(name, f, decay_lr_start, True, mix.get("decay", {}))
        else:
            st = Stage(name, f, 1.0, False, mix.get(name, {}))
        stages.append(st)
    return Plan(stages)


def apply_weights(items, weights: dict[str, float]):
    """把 profile 乘数落到分片上：返回每个分片的抽样权重（按 token 加权）。

    `items` = [(prof, file, tokens, remote), ...]
    `weights` = {正则: 乘数}
    """
    pats = [(re.compile(p, re.I), w) for p, w in weights.items()]
    out = []
    for prof, _f, tok, _r in items:
        m = 1.0
        for rx, w in pats:
            if rx.search(prof):
                m *= w
        out.append(max(0.0, tok * m))
    return out
