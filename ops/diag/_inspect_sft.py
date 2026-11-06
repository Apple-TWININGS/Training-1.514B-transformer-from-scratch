# -*- coding: utf-8 -*-
"""看 bench 与 SFT 的字段结构，以及 SFT 的整体规模分布。"""
import json
import pathlib

BENCH = {
    "bench300-v3": "/root/repo/docs/bench/bench300-v3.json",
    "bench_100_v1": "/root/repo/docs/bench/bench_100_v1.json",
    "bench_final": "/root/repo/docs/bench/bench_final.json",
    "bench_logic": "/root/repo/docs/bench/bench_logic.json",
}
SFT = {
    "pair_v9": "/root/autodl-tmp/sft/pair_v9.json",
    "pair_v9_base": "/root/autodl-tmp/sft/pair_v9_base.json",
    "pair_v9_sftlong": "/root/autodl-tmp/sft/pair_v9_sftlong.json",
}

print("=== bench 结构 ===")
for k, p in BENCH.items():
    f = pathlib.Path(p)
    if not f.is_file():
        print("  %-14s 缺失" % k)
        continue
    d = json.loads(f.read_text(encoding="utf-8"))
    n = len(d) if isinstance(d, list) else len(d.get("items") or d.get("questions") or [])
    print("  %-14s %s · %d 条 · %d KB" % (k, type(d).__name__, n, f.stat().st_size // 1024))
    if isinstance(d, list) and d:
        print("       首条 keys =", sorted(d[0].keys()))
        print("       首条 q    =", str(d[0].get("q") or d[0].get("question") or d[0].get("prompt"))[:80])
    elif isinstance(d, dict):
        print("       dict keys =", sorted(d.keys())[:8])

print("\n=== SFT 结构 ===")
for k, p in SFT.items():
    f = pathlib.Path(p)
    if not f.is_file():
        print("  %-16s 缺失" % k)
        continue
    print("  %-16s %d MB" % (k, f.stat().st_size // (1024 * 1024)))
    d = json.loads(f.read_text(encoding="utf-8"))
    if isinstance(d, dict):
        print("       dict keys =", sorted(d.keys())[:8])
        arr = d.get("sft") or d.get("data") or []
    else:
        arr = d
    print("       条数 =", len(arr))
    if arr:
        it = arr[0]
        print("       首条 keys =", sorted(it.keys()) if isinstance(it, dict) else type(it).__name__)
        if isinstance(it, dict):
            for kk in ("q", "question", "prompt", "instruction", "input", "messages", "conversations"):
                if kk in it:
                    print("       %s = %s" % (kk, str(it[kk])[:80]))
