# -*- coding: utf-8 -*-
"""核对 quota 是否按「清洗后的可用量」重算（2026-11-13）

背景：
  · 清洗后 books_zh 少了 5.07%、ultrafine_zh 少了 0.91%（token 数）
  · 启动日志说「配额：19 个桶 · 合计 29.487B token」
  · 若 quota 里的权重仍是按清洗前可用量定的，这两个桶的**实际 pass 数**会偏

本脚本：
  ① 读 /root/v21/v21_quota_ACTIVE.json 的结构（可能是 {bucket: {weight, tokens}}）
  ② 统计当前每个桶目录里 bin 的真实 token 数（uint16 → 2 字节）
  ③ 用「配额权重 × 目标 31B」算每桶应出多少 token，和「可用量 / 已用量」对比
"""
import collections
import glob
import json
import os

QUOTA = "/root/v21/v21_quota_ACTIVE.json"
CORPUS = "/root/autodl-tmp/corpus-v21"
TARGET = 31_000_000_000          #: v1.0 预算
SEEN = 12_810_000_000            #: 当前已看 token（step 521k）


def main():
    raw = json.load(open(QUOTA, encoding="utf-8"))
    q = raw.get("by_bucket") if isinstance(raw.get("by_bucket"), dict) else raw
    print(f"quota 文件：{len(q)} 个键")
    sample = next(iter(q.items()))
    print(f"结构样例：{sample[0]} → {sample[1]}")

    #: 统一成 {bucket: weight}
    w = {}
    for k, v in q.items():
        if isinstance(v, dict):
            w[k] = float(v.get("weight") or v.get("w") or 0)
        else:
            w[k] = float(v)
    tot_w = sum(w.values()) or 1.0
    print(f"权重合计 {tot_w:.3f}")

    #: 真实可用 token（按目录 bin 字节数 / 2）
    avail = {}
    for b in w:
        d = os.path.join(CORPUS, b)
        tot = 0
        for f in glob.glob(os.path.join(d, "**", "*.bin"), recursive=True):
            try:
                tot += os.path.getsize(f)
            except OSError:
                pass
        avail[b] = tot // 2

    print(f"\n{'桶':<20}{'权重':>8}{'应出(31B)':>12}{'可用':>12}{'可用/应出':>10}{'按当前进度需':>12}")
    warn = []
    for b, ww in sorted(w.items(), key=lambda kv: -kv[1]):
        need_total = TARGET * ww / tot_w
        need_now = SEEN * ww / tot_w
        av = avail.get(b, 0)
        ratio = av / need_total if need_total else 0
        flag = ""
        if ratio < 1.0:
            flag = "  ⚠️ 不够"
            warn.append((b, av, need_total, ratio))
        print(f"{b:<20}{ww:>8.3f}{need_total/1e9:>11.2f}B{av/1e9:>11.2f}B{ratio:>10.2f}{flag}"
              f"   {need_now/1e9:>7.2f}B")

    print("\n=== 结论 ===")
    if not warn:
        print("  全部桶的可用量 ≥ 配额需求 → quota 与清洗后可用量是匹配的")
    else:
        print(f"  {len(warn)} 个桶可用量不足：")
        for b, av, need, r in warn:
            print(f"    {b}: 可用 {av/1e9:.2f}B · 配额要 {need/1e9:.2f}B（只有 {r:.0%}）")


if __name__ == "__main__":
    main()
