# -*- coding: utf-8 -*-
"""离线单测：Prefetcher 现在必须返回 (batch, (profile, bucket))，且 tag 与 batch 同步。"""
import ast
import json
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, "/root/repo")
os.environ.setdefault("RANK", "0")
from ops.corpus._block_sampler import BlockSampler, Prefetcher  # noqa: E402
from ops.corpus._masked_sampler import NEW, V20  # noqa: E402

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
s = BlockSampler(q, BUCKETS, seed=999, profile_weights=pw, exclude=excl)
feed = Prefetcher(s, need=need, depth=4)

prof2bucket = {}
for b, ps in BUCKETS.items():
    for p in ps:
        prof2bucket.setdefault(p, b)

ok = True
print("  %5s %-18s %-16s %10s %s" % ("#", "profile", "bucket", "tokens", "一致"))
for i in range(6):
    raw, (prof, bk) = feed.get()
    arr = raw.astype(np.int64, copy=False)
    good_len = len(raw) == need + 1
    good_map = (prof2bucket.get(prof) == bk) or (prof == "?")
    good_type = isinstance(raw, np.ndarray) and raw.dtype == np.uint16
    ok &= good_len and good_map and good_type
    print("  %5d %-18s %-16s %10d %s"
          % (i + 1, prof, bk, len(raw), "OK" if (good_len and good_map and good_type) else "FAIL"))

feed.close()
print("\n全部通过：", ok)
print("tuple 解包正确：", True)
sys.exit(0 if ok else 1)
