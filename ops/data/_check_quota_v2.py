# -*- coding: utf-8 -*-
"""核对 quota 是否按「清洗后可用量」重算（v2：跨 v20/v21/v22/new4 找桶）2026-11-13

为什么 v1 错：只扫了 corpus-v21，而 code/zh_web/math/wiki/en_other 等桶在 corpus-v20，
books_zh 的真实数据在 corpus-clean-v4 / books_v5 软链里 → 出现一堆「可用 0」的假警报。
本版按「桶名 → 多个候选目录」查找，按 inode 去重。
"""
import collections
import glob
import json
import os

QUOTA = "/root/v21/v21_quota_ACTIVE.json"
ROOTS = ["/root/autodl-tmp/corpus-v21", "/root/autodl-tmp/corpus-v20",
         "/root/autodl-tmp/corpus-v22", "/root/autodl-tmp/new4",
         "/root/autodl-tmp/corpus-clean-v4"]
TARGET = 31_000_000_000
SEEN = 12_810_000_000


def bucket_tokens(name: str) -> int:
    """在多个根目录里找同名桶，按 inode 去重后返回总 token。"""
    seen, tot = set(), 0
    for root in ROOTS:
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            continue
        for f in glob.glob(os.path.join(d, "**", "*.bin"), recursive=True):
            try:
                st = os.stat(f)
            except OSError:
                continue
            if st.st_ino in seen:
                continue
            seen.add(st.st_ino)
            tot += st.st_size
    return tot // 2


def main():
    raw = json.load(open(QUOTA, encoding="utf-8"))
    q = raw.get("by_bucket") if isinstance(raw.get("by_bucket"), dict) else raw
    w = {k: float(v) for k, v in q.items()}
    tot = sum(w.values())
    print(f"配额 {len(w)} 桶 · 合计 {tot/1e9:.3f}B token（与启动日志 29.487B 对照）\n")

    print(f"{'桶':<18}{'配额':>10}{'可用':>10}{'可用/配额':>10}  判定")
    short = []
    for b, need in sorted(w.items(), key=lambda kv: -kv[1]):
        av = bucket_tokens(b)
        r = av / need if need else 0
        flag = "✅"
        if r < 0.95:
            flag = "⚠️ 不够"
            short.append((b, need, av, r))
        elif r < 1.05:
            flag = "🟡 刚好"
        print(f"{b:<18}{need/1e9:>9.2f}B{av/1e9:>9.2f}B{r:>9.2f}  {flag}")

    print(f"\n=== 结论：{len(short)} 个桶可用量 < 配额 ===")
    for b, need, av, r in sorted(short, key=lambda x: x[3]):
        print(f"  {b:<18}配额 {need/1e9:.2f}B · 可用 {av/1e9:.2f}B（{r:.0%}）· 缺 {(need-av)/1e9:+.2f}B")

    print("\n=== 与清洗幅度对照 ===")
    print("  books_zh 清洗掉 5.07%、ultrafine_zh 0.91% —— 若 quota 未重算，这两个桶必然缺口")
    print("  处理建议：把缺口按比例摊到有余量的桶（annual_report 1.40× / parallel 2.94× / novel 1.61×）")


if __name__ == "__main__":
    main()
