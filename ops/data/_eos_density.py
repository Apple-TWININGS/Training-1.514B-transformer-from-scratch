# -*- coding: utf-8 -*-
"""EOS 密度体检 v2：跳过空 bin，报告每 1000 token 的 EOS 数（判断模型是否学得会「停」）。"""
import pathlib
import random

import numpy as np

ROOT = pathlib.Path("/root/autodl-tmp/corpus-v21")
PROFILES = ["zh_web", "books_zh", "novel", "dialog", "qa_v2", "wiki_zh", "instr_seed2",
            "instr_seed3", "ultrafine_zh", "code_sc", "math_web", "annual_report", "judgement_zh"]
N = 3_000_000

rnd = random.Random(20261122)
print(f"{'profile':<16}{'tokens':>12}{'EOS':>9}{'每千token':>11}")
for prof in PROFILES:
    files = [f for f in sorted((ROOT / prof).glob("*.bin")) if f.stat().st_size > 0] if (ROOT / prof).is_dir() else []
    if not files:
        print(f"{prof:<16}{'（无/空）':>12}")
        continue
    tot = eos = 0
    for f in rnd.sample(files, min(2, len(files))):
        a = np.memmap(f, dtype=np.uint16, mode="r")
        n = min(len(a), N // 2)
        if n <= 0:
            continue
        start = rnd.randrange(0, max(1, len(a) - n))
        seg = np.asarray(a[start:start + n])
        tot += n
        eos += int((seg == 1).sum())
    if tot:
        print(f"{prof:<16}{tot:>12,}{eos:>9,}{eos/tot*1000:>11.3f}")
