# -*- coding: utf-8 -*-
"""验证掩码切片补丁：抽三个代表性 profile，核对 (a) 模式判定 (b) 切片后的篇数 (c) 与离线扫描一致。"""
import ast
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, "/root/repo")
os_env = __import__("os")
os_env.environ.setdefault("RANK", "0")

from ops.corpus._masked_sampler import (MASKS, NEW, V20, MaskedSampler,
                                        _load_mask)  # noqa: E402

SRC = pathlib.Path("/root/repo/ops/train/_train_1b_v2.py")
q = json.loads(pathlib.Path("/root/v21/v21_quota_ACTIVE.json").read_text(encoding="utf-8"))["by_bucket"]
pw = {k: float(v.get("masked_tokens") or v.get("kept_tokens") or 1)
      for k, v in json.loads(pathlib.Path("/root/v21/v21_profiles_v3.json").read_text(encoding="utf-8")).items()}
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

s = MaskedSampler(q, BUCKETS, seed=1, profile_weights=pw, exclude=excl)

CASES = ["code_sc", "dl_code", "novel", "arxiv_ml", "skypile_019", "md_math"]
print("  %-16s %-10s %10s %12s %12s %8s"
      % ("profile", "kind", "篇(掩码前)", "篇(掩码后)", "离线期望", "一致"))
allok = True
for p in CASES:
    root = NEW if (NEW / p).is_dir() else V20
    ss = [b for b in sorted((root / p).glob("*.bin")) if b.stat().st_size > (1 << 20)]
    if not ss:
        print("  %-16s 无分片" % p)
        continue
    mask = _load_mask(p)
    f = MASKS / p / "offsets.json"
    off_info = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
    #: 拿一个非首片（更能暴露前缀 bug）
    sh = ss[-1] if len(ss) > 1 else ss[0]
    data = np.memmap(sh, dtype=np.uint16, mode="r")
    ends = np.flatnonzero(data == 1)
    starts = np.concatenate(([0], ends[:-1] + 1))
    ln = ends - starts
    ok = ln >= 64
    n_pre = int(ok.sum())
    del data, ends
    kind, off = s._mask_slice(p, sh, n_pre)
    if kind == "ok" and mask is not None:
        sl = mask[:n_pre] if off is None else mask[off:off + n_pre]
        n_post = int(np.asarray(sl, dtype=bool).sum())
    elif kind == "all" or mask is None:
        n_post = n_pre
    else:
        n_post = int(mask[:n_pre].sum()) if (mask is not None and len(mask) >= n_pre) else n_pre

    #: 离线期望：用同一份 offsets.json 直接算
    info = (off_info.get("shards") or {}).get(sh.name)
    if off_info.get("mode") == "global" and info:
        exp = int(mask[int(info["offset"]):int(info["offset"]) + n_pre].sum())
    elif off_info.get("mode") == "single_shard" and info and info["docs"] == n_pre:
        exp = int(mask[:n_pre].sum())
    elif off_info.get("mode") == "single_shard":
        exp = n_pre
    else:
        exp = n_post
    good = (n_post == exp)
    allok &= good
    print("  %-16s %-10s %10d %12d %12d %8s  [%s]"
          % (p, kind, n_pre, n_post, exp, "OK" if good else "MISMATCH", sh.name[:6]))

print("\n全部一致：", allok)
print("补丁是否生效：", hasattr(s, "_mask_slice"))
