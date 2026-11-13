# -*- coding: utf-8 -*-
"""API 生成总览：还差哪些 spec，总量多少（2026-11-13）"""
import collections
import glob
import io
import importlib.util
import json
import os

SPEC = "/root/repo/ops/sft/_gen_api_batch.py"
DIR = "/root/autodl-tmp/sft/api_gen"


def main():
    spec = importlib.util.spec_from_file_location("g", SPEC)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    have = {}
    for p in glob.glob(os.path.join(DIR, "*.jsonl")):
        name = os.path.basename(p)[:-6]
        n = 0
        for _ in io.open(p, encoding="utf-8"):
            n += 1
        have[name] = n

    rows = []
    for name, cfg in m.SPECS.items():
        n, t = have.get(name, 0), cfg["target"]
        rows.append((name, n, t, n / t if t else 0))
    rows.sort(key=lambda r: r[3])

    print(f"{'未达标 spec':<22}{'已有':>8}{'目标':>8}{'完成':>7}")
    lag = 0
    for name, n, t, r in rows:
        if r >= 1.0:
            continue
        lag += t - n
        print(f"{name:<22}{n:>8,}{t:>8,}{r:>6.0%}")
    if not lag:
        print("  （全部达标）")
    print(f"\n合计 {sum(have.values()):,} 条 · 未达标缺口 {lag:,}")

    done = [r for r in rows if r[3] >= 1.0]
    over = [(n, c, t) for n, c, t, r in rows if c > t]
    print(f"达标 {len(done)} 个 spec · 超额 {len(over)} 个（"
          + ", ".join(f"{n}+{c-t}" for n, c, t in over[:6]) + "）")

    #: 给 500M 用的高质量子集：行为型 + 业务型
    behav = ("tool_", "format", "refusal", "honesty", "eq", "creative")
    biz = ("id_regs", "bidding_engineering", "audit_compliance", "company_policy",
           "customs_trade", "nickel_smelting", "gb_catalog", "ind_lang")
    nb = sum(v for k, v in have.items() if any(k.startswith(x) for x in behav))
    nz = sum(v for k, v in have.items() if any(k.startswith(x) for x in biz))
    print(f"\n500M 可直接用的高质量块：行为型 {nb:,} · 业务型 {nz:,}")


if __name__ == "__main__":
    main()
