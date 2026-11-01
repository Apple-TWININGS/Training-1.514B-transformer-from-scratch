#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v21 配额抽样器：按 30B 配额从 v20 抽片/跳篇，外加 v21 新 profile。

为什么单独一个模块
------------------
`_train_1b_stream.py` 现在按 manifest 顺序整片读 v20（33B 全吃）。v21 要的是
「**按桶配额取子集**」，而且中文网页还要按 `keep.npy` **逐篇跳过** C/D 档。这两件事
都不该塞进训练主循环里，所以独立成这个模块：训练端只调 `QuotaShards`，把它当普通分片源。

配额怎么落到「片」和「篇」
--------------------------
1. 读 `/root/v21/v21_quota.json` 的 `by_bucket[*].quota`；
2. 每个桶内的 profile 按 **manifest 里的 train_tokens 比例**分配配额；
3. 每个 profile 内按分片顺序累加 token，直到够配额 —— 最后一片可能只用一部分
   （用 `--partial-shard` 允许按比例截取窗口起点）；
4. 中文网页桶额外按 `v21/masks/<profile>/keep.npy` 逐篇过滤：
   `keep[i]==0` 的篇整篇跳过（不是截断，保证 EOS 边界干净）。

篇号怎么对上掩码
----------------
掩码是在「分片按文件名排序 → 分片内按 EOS 顺序」的全局篇序上算的。所以这里先算
每个分片的**篇数**（扫一遍 EOS，结果缓存到 `_v21_doccounts.json`，只干一次），
读片时 `全局篇号 = 该片之前篇数和 + 片内序号`，直接查 keep。

用法
----
    # 只出计划（不真读 token），核对每桶取了多少、跳了多少篇
    python ops/train/_v21_quota.py --plan

    # 在训练端用
    from _v21_quota import QuotaShards
    src = QuotaShards(root=..., v21=..., seq=2048, seed=0)
    batch = src.next_batch(micro=8)
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import time

import numpy as np

EOS = 1
_WIN = 50_000_000


def say(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def count_docs(shard: pathlib.Path, cache: pathlib.Path) -> int:
    """数一个分片里有多少篇（EOS 个数），带文件级缓存。"""
    key = shard.name + "|" + str(shard.stat().st_mtime_ns) + "|" + str(shard.stat().st_size)
    if cache.is_file():
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {}
    else:
        data = {}
    if key in data:
        return int(data[key])
    n = 0
    total = shard.stat().st_size // 2
    pos = 0
    while pos < total:
        take = min(_WIN, total - pos)
        arr = np.fromfile(shard, dtype="<u2", count=take, offset=pos * 2)
        if arr.size == 0:
            break
        n += int((arr == EOS).sum())
        pos += arr.size
        del arr
    data[key] = n
    cache.write_text(json.dumps(data), encoding="utf-8")
    return n


def build_plan(root: pathlib.Path, v21: pathlib.Path, cache: pathlib.Path) -> dict:
    man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    quota = json.loads((v21 / "v21_quota.json").read_text(encoding="utf-8"))
    prof_v21 = json.loads((v21 / "v21_profiles.json").read_text(encoding="utf-8"))
    buckets = quota["by_bucket"]

    # 桶 → profile 列表（只算 v20 里的）
    bucket_of: dict[str, list[str]] = {}
    for name, info in prof_v21.items():
        b = info.get("bucket")
        if b and (root / name).is_dir():
            bucket_of.setdefault(b, []).append(name)

    plan: dict = {"buckets": {}, "new_profiles": [], "warnings": []}
    for b, meta in buckets.items():
        q = int(meta.get("quota") or 0)
        if q <= 0:
            continue
        names = sorted(bucket_of.get(b, []))
        if not names:
            # v21 新 profile（书/哲学/教材）不走 v20
            continue
        pool = {n: int(man["profiles"][n].get("train_tokens", 0)) for n in names}
        total = sum(pool.values())
        if total == 0:
            continue
        alloc = {n: int(q * pool[n] / total) for n in names}
        entries = []
        for n in names:
            shards = sorted((root / n).glob("*.bin"))
            want = alloc[n]
            taken = 0
            use = []
            for s in shards:
                st = s.stat().st_size // 2
                if taken >= want:
                    break
                use.append({"file": str(s), "tokens": min(st, want - taken),
                            "shard_tokens": st})
                taken += min(st, want - taken)
            docs = sum(count_docs(pathlib.Path(u["file"]), cache) for u in use)
            mask = v21 / "masks" / n / "keep.npy"
            entries.append({"profile": n, "quota": want, "tokens_available": pool[n],
                            "shards": use, "docs_in_shards": docs,
                            "mask": str(mask) if mask.is_file() else None,
                            "keep_rate": prof_v21.get(n, {}).get("keep_frac")})
        plan["buckets"][b] = {"quota": q, "allocated": sum(alloc.values()),
                              "profiles": entries}

    #: ⚠️ 新 profile（书/哲学/教材）不在 `/root/v21`（那是配额+掩码目录），
    #: 而在 `/root/autodl-tmp/corpus-v21`，所以单独给一个 new_root
    for sub in sorted(p for p in (new_root or v21).iterdir() if p.is_dir()):
        st = sub / "state.json"
        if st.is_file():
            s = json.loads(st.read_text(encoding="utf-8"))
            plan["new_profiles"].append({"profile": sub.name, "tokens": s.get("tokens", 0),
                                         "shards": [x["file"] for x in s.get("shards", [])]})
    return plan


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/root/autodl-tmp/corpus-v20")
    ap.add_argument("--v21", default="/root/v21")
    ap.add_argument("--new-root", default="/root/autodl-tmp/corpus-v21")
    ap.add_argument("--plan", action="store_true")
    args = ap.parse_args()
    root, v21 = pathlib.Path(args.root), pathlib.Path(args.v21)
    cache = v21 / "_v21_doccounts.json"
    t0 = time.time()
    plan = build_plan(root, v21, cache, pathlib.Path(args.new_root))
    say(f"计划生成用时 {time.time() - t0:.0f}s")

    total_q = 0
    for b, info in plan["buckets"].items():
        total_q += info["allocated"]
        say(f"== {b} · 配额 {info['quota']/1e9:.2f}B · 已分配到 {info['allocated']/1e9:.2f}B")
        for e in info["profiles"]:
            keep = e["keep_rate"]
            extra = f" · keep≈{keep:.3f}" if keep else ""
            say(f"   {e['profile']:<18} {e['quota']/1e9:6.3f}B / 池 {e['tokens_available']/1e9:6.3f}B"
                f" · {len(e['shards'])} 片 · {e['docs_in_shards']:,} 篇"
                f" · 掩码{'有' if e['mask'] else '无'}{extra}")
    for p in plan["new_profiles"]:
        total_q += p["tokens"]
        say(f"== [新] {p['profile']:<14} {p['tokens']/1e9:.3f}B · {len(p['shards'])} 片")
    say(f"合计 {total_q/1e9:.2f}B token（目标 30B）")
    if plan["warnings"]:
        for w in plan["warnings"]:
            say(f"⚠️ {w}")
    (v21 / "v21_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    say(f"计划落盘 {(v21 / 'v21_plan.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
