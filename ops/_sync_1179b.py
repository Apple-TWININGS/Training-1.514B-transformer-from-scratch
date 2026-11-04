#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""把 1B 配置同步到 d2048 / L24 / h16 / kv2 / hidden6912 = 1.1788B，并同步论文措辞。"""
from __future__ import annotations

import pathlib
import re

# 1) config-1_5b.yaml
p = pathlib.Path("config-1_5b.yaml")
s = p.read_text(encoding="utf-8")
s = re.sub(r"^(\s*)n_layer:\s*\d+", r"\1n_layer: 24", s, flags=re.M)
s = re.sub(r"^(\s*)hidden:\s*\d+", r"\1hidden: 6912", s, flags=re.M)
s = re.sub(r"^(\s*)d:\s*\d+", r"\1d: 2048", s, flags=re.M)
p.write_text(s, encoding="utf-8")
print("config-1_5b.yaml:", [ln.strip() for ln in s.splitlines() if "n_layer" in ln or "hidden" in ln])

# 2) 训练脚本 ARCH
p = pathlib.Path("ops/train/_train_1b_stream.py")
s = p.read_text(encoding="utf-8")
s = s.replace("ARCH = dict(d=2048, n_layer=23, n_head=16, n_kv=2, hidden=5504, max_seq=2048,",
              "ARCH = dict(d=2048, n_layer=24, n_head=16, n_kv=2, hidden=6912, max_seq=2048,")
p.write_text(s, encoding="utf-8")
print("ARCH:", "n_layer=24" in s and "hidden=6912" in s)

# 3) 测试期望
p = pathlib.Path("tests/test_config_1b.py")
s = p.read_text(encoding="utf-8")
s = re.sub(r"EXPECTED_PARAMS = [\d_]+",
           "EXPECTED_PARAMS = 1_178_800_128   #: d2048/L24/h16/kv2/hidden6912（实测计数）", s)
p.write_text(s, encoding="utf-8")
print("EXPECTED_PARAMS:", "1_178_800_128" in s)

# 4) 论文措辞
p = pathlib.Path("paper/paper.tex")
s = p.read_text(encoding="utf-8")
s = s.replace("1.171B", "1.179B")
s = s.replace("($d{=}2048$, $L{=}23$, 16 heads, 2 KV heads, 65k vocab)",
              "($d{=}2048$, $L{=}24$, 16 heads, 2 KV heads, 65k vocab)")
s = s.replace("about 11.4 days", "about 11.5 days")
p.write_text(s, encoding="utf-8")
print("paper.tex:", s.count("1.179B"), "处 1.179B ·", s.count("L{=}24"), "处 L=24")
