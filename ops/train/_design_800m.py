"""800M 该怎么设计 —— 用**实测**吞吐算，不用标称。

用户要的四件事：**上下文长 · 理解力好 · 会工具 · 不太答错题**。
这份脚本只把「钱、数据、参数量」的账算清楚，设计要求在 `_800M_设计方案.md` 里逐条对应。

## 口径

  · FLOPs = `6ND`（前向 2ND + 反向 4ND）
  · 吞吐用**本机实测**：A1(现代) 82.8 TFLOPS · A2(现状) 124.8 TFLOPS
    （对应 MFU 26.5% / 40.0%，峰值按 A800 bf16 稠密 312 TFLOPS）
  · 价格 ¥5.59 / 卡时
"""
from __future__ import annotations

import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

VOCAB = 65536
TFLOPS = {"A1 现代（Muon）": 82.8e12, "A2 现状（AdamW）": 124.8e12}
PRICE = 5.59


def params(d, L, heads, kv_heads, ratio=2.7, vocab=VOCAB, tie=True):
    """LLaMA 式：GQA 注意力 + SwiGLU。返回 (总, 非嵌入)。"""
    h = int(round(d * ratio / 128) * 128)
    d_head = d // heads
    per = d * d + 2 * d * (kv_heads * d_head) + d * d + 3 * d * h
    total = L * per + vocab * d * (1 if tie else 2)
    return total, total - vocab * d * (1 if tie else 2), h, d_head


print("=== 一、候选配置（vocab 65536 · tied）===")
CAND = [
    ("d1536·L26·h12/kv4·SwiGLU", 1536, 26, 12, 4),
    ("d1536·L24·h12/kv4·SwiGLU", 1536, 24, 12, 4),
    ("d1664·L24·h13/kv4·SwiGLU", 1664, 24, 13, 4),
    ("d1792·L22·h14/kv4·SwiGLU", 1792, 22, 14, 4),
    ("d2048·L18·h16/kv4·SwiGLU", 2048, 18, 16, 4),
]
print(f"  {'配置':30s} {'总参数':>12s} {'非嵌入':>12s} {'h':>6s} {'head_dim':>9s}")
best = None
for name, d, L, hd, kv in CAND:
    t, ne, h, dh = params(d, L, hd, kv)
    mark = ""
    if 7.6e8 <= t <= 8.4e8:
        mark = " ⟵ 落在 800M±5%"
        best = (name, t, ne)
    print(f"  {name:30s} {t:>12,} {ne:>12,} {h:>6} {dh:>9}{mark}")
if best:
    print(f"\n  ⇒ 取 **{best[0]}**：总 {best[1]:,} · 非嵌入 {best[2]:,}")

print("\n=== 二、要多少 token（Chinchilla 20:1 vs 我们有的）===")
NP = best[1] if best else 8e8
HAVE = 4.234e9
for name, ratio in (("Chinchilla 20:1", 20), ("GPT-3 口径 10:1", 10),
                    ("我们 500M 那一轮的比例 10:1", 10), ("够用下限 8:1", 8)):
    need = NP * ratio
    print(f"  {name:28s} {need/1e9:6.2f}B token · 我们有的 {HAVE/1e9:.2f}B "
          f"⇒ {'够' if need <= HAVE else f'缺 {need/HAVE:.1f} 倍'}")

print("\n=== 三、钱与墙钟（实测吞吐）===")
print(f"  {'token 预算':>12s} | " + " | ".join(f"{k:>26s}" for k in TFLOPS))
print(f"  {'':>12s} | " + " | ".join(f"{'1 卡':>12s}{'2 卡并行':>13s}" for _ in TFLOPS))
for D in (4.234e9, 8e9, 16e9, 20e9):
    row = []
    for k, f in TFLOPS.items():
        flops = 6 * NP * D
        sec1 = flops / f
        h1 = sec1 / 3600
        h2 = h1 / 2
        yen = 2 * h1 * PRICE          # 2 卡跑 h2 小时 = 2×h2 卡时 = h1 卡时… 见下
        row.append(f"{h1/24:>7.1f}天{'' if h1 < 100 else ''}{h2/24:>6.1f}天")
    print(f"  {D/1e9:>10.2f}B | " + " | ".join(f"{r:>26s}" for r in row))
print()
print("  更准确的说法（1 卡 = 1 臂；两条臂并行 → 墙钟取两者较大）：")
for D in (4.234e9, 8e9, 16e9):
    flops = 6 * NP * D
    h_a1 = flops / TFLOPS["A1 现代（Muon）"] / 3600
    h_a2 = flops / TFLOPS["A2 现状（AdamW）"] / 3600
    card_h = h_a1 + h_a2
    print(f"    {D/1e9:5.2f}B token：A1 {h_a1/24:5.1f} 天 · A2 {h_a2/24:5.1f} 天 · "
          f"并行墙钟 {max(h_a1, h_a2)/24:5.1f} 天 · "
          f"卡时 {card_h:.0f} · **¥{card_h * PRICE:,.0f}**")

print("\n=== 四、数据从哪来（缺口怎么补）===")
print(f"  现有：zh 2.732B · en 1.002B · code 0.500B = {HAVE/1e9:.3f}B（7:2:1 采样时中文只够 1.28 遍）")
print("  同源还能拉（已验证可下）：")
print("    · opencsg/chinese-fineweb-edu-v2   625 个 parquet，我们只取了 10 个（每个 ≈0.27B token）")
print("      ⇒ 全部拉完约 170B token；**拉到 12B 只需再下 35 个分片**")
print("    · HuggingFaceFW/fineweb-edu        sample/10BT 只有 14 个文件（已取 2）")
print("    · codeparrot/github-code-clean     880 个分片（已取 6，每个 ≈0.59B token）")
print("  代价（实测外推）：清洗 ~7 分钟/分片（`_clean_shards.py` 单进程 426s）·")
print("                    切分 3.9M token/s · 磁盘 2 B/token")
for D in (8e9, 16e9):
    gb = D * 2 / 1e9
    print(f"    → 补到 {D/1e9:.0f}B：还需 ≈{(D-HAVE)/0.27e9:.0f} 个 zh 分片 · "
          f"清洗 ≈{(D-HAVE)/0.27e9*7/60:.1f} 小时 · 切分 ≈{(D-HAVE)/3.9e6/60:.0f} 分钟 · "
          f"磁盘 {gb:.0f} GB")
