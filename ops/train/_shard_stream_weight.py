"""给 _shard_stream.py 加分阶段加权抽样：`set_weights({正则: 乘数})`。

原来的 `StreamingShards` 只按 token 均匀抽样（等于语料自然配比）。分期训练需要在
mid/decay 阶段把数学/代码/书籍的权重抬上去，所以这里补一个「按 profile 加权后
重排分片顺序」的接口 —— **加权是按 token 算的**，不是按分片个数。
"""
from __future__ import annotations

import random
import re


class WeightMixin:
    """用法：`shards.set_weights({"math": 2.0, "code": 1.5, "book": 3.0})`。"""

    def _init_weights(self):
        self._w = [float(x[2]) for x in self.items]      #: 默认等权 = 按 token
        self._pats: list[tuple[re.Pattern, float]] = []

    def set_weights(self, weights: dict[str, float], seed: int = 0):
        pats = [(re.compile(p, re.I), float(w)) for p, w in weights.items()]
        self._pats = pats
        w = []
        for prof, _f, tok, _r in self.items:
            m = 1.0
            for rx, mult in pats:
                if rx.search(prof):
                    m *= mult
            w.append(max(1e-9, tok * m))
        self._w = w
        #: 按权重做「无放回加权抽样」得到新的分片顺序：
        #: 指数竞争法（exponential race）—— O(n log n)，比逐个 roulette 抽快得多
        rng = random.Random(seed)
        keys = [(rng.random() ** (1.0 / max(wi, 1e-9)), i) for i, wi in enumerate(w)]
        keys.sort(reverse=True)
        self.order = [i for _k, i in keys]
        self.pos = 0
        tops = sorted(((w[i], self.items[i][0]) for i in range(len(w))), reverse=True)[:5]
        return [{"profile": p, "weight": round(x, 1)} for x, p in tops]

    def weight_summary(self):
        """当前权重下，各 profile 的相对占比（前 8），用于日志核对。"""
        agg: dict[str, float] = {}
        for (prof, _f, _t, _r), wi in zip(self.items, self._w):
            agg[prof] = agg.get(prof, 0.0) + wi
        tot = sum(agg.values()) or 1.0
        top = sorted(agg.items(), key=lambda kv: -kv[1])[:8]
        return [(p, round(v / tot * 100, 1)) for p, v in top]
