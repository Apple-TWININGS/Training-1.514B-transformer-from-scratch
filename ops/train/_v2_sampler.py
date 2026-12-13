"""Minimal sequential sampler for corpus-v2-46b, compatible with _train_1b_v2's
sampler interface (next_tokens / set_stage / last_prof / readahead)."""
from __future__ import annotations

import json
import os
import pathlib
import random

import numpy as np


class V2Sampler:
    def __init__(self, corp: str, seed: int = 1234, readahead_tokens: int = 16_000_000):
        self.corp = pathlib.Path(corp)
        man = json.loads((self.corp / "manifest.json").read_text(encoding="utf-8"))
        self.profiles = []
        self.weights = []
        self.shards = {}
        for name, info in man["profiles"].items():
            files = [f for f in sorted((self.corp / name).glob("*.bin")) if f.stat().st_size >= 2]
            if not files:
                continue
            self.profiles.append(name)
            # 支持显式采样权重（tokens），未设置时退回文件大小加权
            self.weights.append(float(info["sample_weight"]) if "sample_weight" in info else float(info["train_tokens"]))
            self.shards[name] = files
        self.base_weights = list(self.weights)
        self.rng = random.Random(seed)
        #: 随机窗口采样：避免顺序读只覆盖大池子的前缀（replay 池 10B 级，权重只有 1B）
        self.random_offset = os.environ.get("V2_RANDOM_OFFSET", "1") != "0"
        self.sizes = {p: [max(1, f.stat().st_size // 2) for f in fs] for p, fs in self.shards.items()}
        self.cursor = {p: [0, 0] for p in self.profiles}  # shard index, token offset
        self.last_prof = "?"
        self.last_bucket = "?"
        self.readahead = int(readahead_tokens)
        self.maps = {}

        if os.environ.get("SAMPLER_SELFTEST") == "1":
            import collections as _c
            _r = random.Random(seed + 99)
            _cnt = _c.Counter(_r.choices(self.profiles, weights=self.weights, k=20000))
            print("SAMPLER_SELFTEST " + ", ".join(f"{p}:{100*_cnt[p]/20000:.1f}%" for p in self.profiles), flush=True)


    def set_stage(self, scale: dict) -> None:
        #: 阶段乘数只影响桶选择；保持 base_weights 不变，按 profile 名乘
        if not scale:
            self.weights = list(self.base_weights)
            return
        self.weights = [self.base_weights[i] * float(scale.get(p, 1.0))
                        for i, p in enumerate(self.profiles)]
        if os.environ.get("SAMPLER_SELFTEST") == "1":
            tot=sum(self.weights)
            print("STAGE_MIX " + ", ".join(f"{p}:{100*w/max(1,tot):.1f}%" for p,w in zip(self.profiles,self.weights)), flush=True)

    def _map(self, path):
        key = str(path)
        m = self.maps.get(key)
        if m is None:
            m = np.memmap(path, dtype=np.uint16, mode="r")
            self.maps[key] = m
            while len(self.maps) > 4:
                old = next(iter(self.maps))
                if old == key:
                    break
                self.maps.pop(old, None)
        return m

    #: 随机窗口可能落进低熵/模板重复区（table_rag 模板、wiki 历史页），实测会造成
    #: 单步 gnorm 尖峰（12.0）。只对"本来熵就高"的桶做窗口过滤；agent/table 本身
    #: 就是结构化低熵数据，过滤会破坏配比，所以不拦（留待 v7 洗数据）。
    GUARD_PROFILES = {"new_zh", "replay_en", "replay_zh", "replay_code", "replay_math",
                      "extra_style", "extra_knowledge", "extra_empathy", "instr"}

    @staticmethod
    def _low_entropy(win: np.ndarray) -> bool:
        w = win[1:]
        if w.size < 1024:
            return False
        if float((w == 0).mean()) > 0.15:
            return True
        try:
            uniq = len(np.unique(w)) / w.size
        except Exception:
            return False
        return uniq < 0.06

    def next_tokens(self, need: int) -> np.ndarray:
        need = int(need)
        for _ in range(400):
            prof = self.rng.choices(self.profiles, weights=self.weights, k=1)[0]
            files = self.shards[prof]
            guard = self.random_offset and prof in self.GUARD_PROFILES
            best = None
            i = pos = 0
            for _attempt in range(6 if guard else 1):
                if self.random_offset:
                    sizes = self.sizes[prof]
                    i = self.rng.choices(range(len(files)), weights=sizes, k=1)[0] if len(files) > 1 else 0
                    n = sizes[i]
                    pos = 0 if n <= need + 1 else self.rng.randrange(0, n - need - 1)
                else:
                    i, pos = self.cursor[prof]
                    if i >= len(files):
                        i, pos = 0, 0
                data = self._map(files[i])
                if pos + need + 1 > len(data):
                    self.cursor[prof] = [i + 1, 0]
                    best = None
                    continue
                win = np.asarray(data[pos:pos + need + 1], dtype=np.uint16)
                best = win
                if not guard or not self._low_entropy(win):
                    break
            if best is None:
                continue
            if not self.random_offset:
                self.cursor[prof] = [i, pos + need]
            self.last_prof = prof
            self.last_bucket = prof
            return best
        raise RuntimeError("V2Sampler: no usable tokens")
