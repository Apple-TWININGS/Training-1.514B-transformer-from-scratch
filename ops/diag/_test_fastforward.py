# -*- coding: utf-8 -*-
"""测快进耗时与确定性：空转 N 步后读一个 buffer，记录 profile 与首 8 个 token。"""
import ast
import json
import os
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, "/root/repo")
os.environ.setdefault("RANK", "0")
from ops.corpus._block_sampler import BlockSampler  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 23500
q = json.loads(pathlib.Path("/root/v21/v21_quota_ACTIVE.json")
               .read_text(encoding="utf-8"))["by_bucket"]
pw = {k: float(v.get("masked_tokens") or v.get("kept_tokens") or 1)
      for k, v in json.loads(pathlib.Path("/root/v21/v21_profiles_v3.json")
                             .read_text(encoding="utf-8")).items()}
SRC = pathlib.Path("/root/repo/ops/train/_train_1b_v2.py")
BUCKETS = None
for n in ast.parse(SRC.read_text(encoding="utf-8")).body:
    if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "BUCKETS":
        BUCKETS = ast.literal_eval(n.value)
        break
excl = {}
val = pathlib.Path("/root/autodl-tmp/val/v21b/val_index_clean.json")
if val.is_file():
    for r in json.loads(val.read_text(encoding="utf-8")):
        excl.setdefault(str(r["shard"]), set()).add(int(r["off"]))

need = 3 * 4096


def run(n_ff):
    s = BlockSampler(q, BUCKETS, seed=1234, profile_weights=pw, exclude=excl)
    t = time.time()
    skips = 0
    for _ in range(n_ff):
        b = s.next_tokens(need)
        k = 0
        while (not b.any()) or ((b != 0).mean() < 0.5):
            k += 1
            skips += 1
            if k > 2000:
                raise SystemExit("zero-batch loop")
            b = s.next_tokens(need)
    el = time.time() - t
    b = s.next_tokens(need)
    return s, el, skips, b


s, el, skips, b = run(N)
print("快进 %d 步：用时 %.1fs · 零 batch %d · 已建索引分片 %d · 游标 profile 数 %d"
      % (N, el, skips, len(s.index), len(s.cursor)))
print("下一个 buffer：%d token · 首 8 个 id = %s · 非零占比 %.3f"
      % (len(b), b[:8].tolist(), float((b != 0).mean())))
print("buffer 校验和（前 2048）=", int(np.asarray(b[:2048], dtype=np.int64).sum()))

#: 确定性：同样快进 N 步再来一次，结果应完全一致
s2, el2, skips2, b2 = run(N)
same = (skips == skips2) and np.array_equal(b, b2)
print("重跑一次：用时 %.1fs · 完全一致 = %s" % (el2, same))

#: 快进 N 步 vs 快进 N-1 步后多读一个，应能对齐（position 单调）
s3, _, _, b3 = run(N - 1)
print("N-1 步后再读一个 buffer，与 N 步读到的相同 =", bool(np.array_equal(b3, b)))
