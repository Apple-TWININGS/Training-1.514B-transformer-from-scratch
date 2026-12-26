"""逐 profile 实测可用 token（扫真实 bin + 真实掩码）。

为什么必须重算：`v21_profiles.json` 里的 `kept_tokens` 是早前算的，和现在的掩码对不上——

| 桶 | profiles.json 说 | 扫真实 bin 得到 |
|---|---|---|
| code | 11.510B（108.9%）| **6.390B（60.5%）** |
| novel | 0.404B | **0.149B** |
| en_other | 0.747B | **0.448B** |

差一倍以上。采样器的桶内权重就是按这个字段加权的，用旧的等于给 code 多派一倍。
所以这里按 `_masked_sampler` 完全一样的口径重扫一遍，写成权威文件。

    python _profile_audit.py --out <HOME>/v21/v21_profile_tokens.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, "<HOME>/repo")
from ops.corpus._masked_sampler import NEW, V20, _load_mask  # noqa: E402

EOS = 1
MIN_LEN = 64


def shards_of(prof: str) -> list[pathlib.Path]:
    out = []
    for root in (V20, NEW):
        d = root / prof
        if d.is_dir():
            out += [b for b in sorted(d.glob("*.bin")) if b.stat().st_size > 1 << 20]
    return out


def masked_tokens(shard: pathlib.Path, prof: str) -> tuple[int, int]:
    data = np.memmap(shard, dtype=np.uint16, mode="r")
    ends = np.flatnonzero(data == EOS)
    if ends.size == 0:
        return 0, 0
    starts = np.concatenate(([0], ends[:-1] + 1))
    lengths = ends - starts
    ok = lengths >= MIN_LEN
    starts, lengths = starts[ok], lengths[ok]
    m = _load_mask(prof)
    if m is not None:
        n = min(len(m), len(starts))
        starts, lengths = starts[:n][m[:n]], lengths[:n][m[:n]]
    del data
    return int(lengths.sum()), int(len(lengths))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="<HOME>/v21/v21_profile_tokens.json")
    a = ap.parse_args()

    prof = json.loads(pathlib.Path("<HOME>/v21/v21_profiles.json").read_text())
    out = {}
    t0 = time.time()
    for i, (name, info) in enumerate(sorted(prof.items()), 1):
        tot = docs = 0
        for s in shards_of(name):
            t, d = masked_tokens(s, name)
            tot += t
            docs += d
        out[name] = {"bucket": info.get("bucket"), "masked_tokens": tot, "docs": docs,
                     "v20_tokens": int(info.get("v20_tokens") or 0),
                     "old_kept_tokens": int(info.get("kept_tokens") or 0)}
        flag = ""
        old = out[name]["old_kept_tokens"]
        if old and abs(tot - old) / old > 0.25:
            flag = f"  ← 旧值 {old:,}（差 {(tot-old)/max(old,1)*100:+.0f}%）"
        print(f"[{i}/{len(prof)}] {name:18s} {tot:14,} token · {docs:8,} 篇{flag}", flush=True)

    tot_all = sum(v["masked_tokens"] for v in out.values())
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"\n合计 {tot_all:,} token（{tot_all/1e9:.2f}B）· 用时 {(time.time()-t0)/60:.1f} 分钟")
    print("→", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
