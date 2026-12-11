#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""CPU 侧校验：V2Sampler 能读三套 knowledge-cpt manifest，实际抽样配比符合目标。"""
from __future__ import annotations

import collections
import json
import sys

sys.path.insert(0, "/root/repo")
from ops.train._v2_sampler import V2Sampler  # noqa: E402

BASE = "/root/autodl-tmp/corpus-knowledge-cpt"
for arm in ("", "/pilotA", "/pilotB"):
    root = BASE + arm
    s = V2Sampler(root, seed=1234)
    r = collections.Counter(s.rng.choices(s.profiles, weights=s.weights, k=40000))
    tot = sum(r.values())
    man = json.load(open(root + "/manifest.json", encoding="utf-8"))
    want = {p: round(100 * v["sample_weight"] / man["total_sample_weight"], 1)
            for p, v in man["profiles"].items()}
    got = {p: round(100 * r[p] / tot, 1) for p in s.profiles}
    print(f"== {arm or '(pool 2B)'} · profiles={len(s.profiles)} · weight={man['total_sample_weight']/1e9:.2f}B")
    print("   want:", want)
    print("   got :", got)
    #: 抽 1 个窗口，确认 memmap 能读
    b = s.next_tokens(4096)
    print(f"   next_tokens: {b.shape} non-zero={(b != 0).mean():.2f} last_prof={s.last_prof}")
