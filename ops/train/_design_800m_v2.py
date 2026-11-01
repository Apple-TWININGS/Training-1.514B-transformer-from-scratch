"""800M 架构核算 —— 方案 A（深而窄）vs 现有 vs SOTA 小模型。

## 为什么写这个脚本

架构设计的最大坑是「**你以为的参数量和实际差几十 M**」。
今晚就撞过：`head_dim 88` 的 800M 设计被 `head_dim 128` 取代，
而 `819,593,216` 这个数是手算出来的，没人用代码核过。

**⇒ 这个脚本把每个候选设计的参数量、每层明细、吞吐估算全算清楚，一次对比。**

## 三个候选

  A  深而窄   d1536 · L32 · h12 · kv2 · ffn4096 · tied   ← 推荐
  B  现有     d1664 · L24 · h13 · kv4 · ffn4480 · tied
  C  折中     d1664 · L26 · h13 · kv4 · ffn4480 · tied（只把 kv 降到 2）

## 对照的 SOTA

  SmolLM2-1.7B / Qwen2.5-1.5B / Llama3.2-1B / Qwen3-0.6B / MobileLLM-1.5B
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

VOCAB = 65_536
CTX = 4_096


@dataclass
class Arch:
    name: str
    d: int             #: d_model
    layers: int
    heads: int
    kv: int
    ffn: int
    tied: bool = True
    vocab: int = VOCAB

    @property
    def hd(self) -> int:
        assert self.d % self.heads == 0, f"{self.d} 不能被 {self.heads} 整除"
        return self.d // self.heads

    #: ── 参数明细 ──
    def attn(self) -> dict[str, int]:
        q = self.d * (self.heads * self.hd)
        k = self.d * (self.kv * self.hd)
        v = self.d * (self.kv * self.hd)
        o = (self.heads * self.hd) * self.d
        #: QK-Norm（每个 head_dim 两个标量）
        qk = 2 * self.hd if getattr(self, "qk_norm", False) else 0
        return {"q": q, "k": k, "v": v, "o": o, "qk_norm": qk}

    def mlp(self) -> dict[str, int]:
        #: SwiGLU: gate + up + down
        return {"gate": self.d * self.ffn,
                "up": self.d * self.ffn,
                "down": self.ffn * self.d}

    def norms(self) -> int:
        #: 每层两个 RMSNorm（attn 前 + mlp 前），各 d 个标量
        return 2 * self.d

    def layer_total(self) -> int:
        return sum(self.attn().values()) + sum(self.mlp().values()) + self.norms()

    def embed(self) -> int:
        #: tied: 只算一份
        return self.vocab * self.d

    def total(self) -> int:
        return self.embed() + self.layers * self.layer_total()

    def parts(self) -> dict[str, int]:
        a = self.attn()
        m = self.mlp()
        return {
            "embedding(tied)": self.embed(),
            "attn.q": a["q"] * self.layers,
            "attn.kv": (a["k"] + a["v"]) * self.layers,
            "attn.o": a["o"] * self.layers,
            "attn.qk_norm": a["qk_norm"] * self.layers,
            "mlp.swiglu": sum(m.values()) * self.layers,
            "norms": self.norms() * self.layers,
        }

    def breakdown_pct(self) -> dict[str, float]:
        t = self.total()
        return {k: v / t * 100 for k, v in self.parts().items()}


#: ══════════ 候选 ══════════
CANDIDATES = [
    Arch("1B-推荐", d=1536, layers=32, heads=12, kv=2, ffn=5120),
    Arch("1B-窄FFN", d=1536, layers=32, heads=12, kv=2, ffn=4608),
    Arch("1B-加宽", d=1664, layers=32, heads=13, kv=2, ffn=4608),
    Arch("1B-更深", d=1536, layers=36, heads=12, kv=2, ffn=4608),
    Arch("800M", d=1536, layers=32, heads=12, kv=2, ffn=3584),
    Arch("A2 目标803M", d=1536, layers=29, heads=12, kv=2, ffn=4096),
    Arch("A3 目标806M", d=1536, layers=36, heads=12, kv=2, ffn=3200),
    Arch("A 深而窄(880M)", d=1536, layers=32, heads=12, kv=2, ffn=4096),
    Arch("B 现有",   d=1664, layers=24, heads=13, kv=4, ffn=4480),
    Arch("C 折中",   d=1664, layers=26, heads=13, kv=2, ffn=4480),
    Arch("A' 更深",  d=1408, layers=38, heads=11, kv=2, ffn=3712),
    Arch("A'' 再深", d=1280, layers=44, heads=10, kv=2, ffn=3456),
]

SET_QK = {"1B-推荐", "1B-窄FFN", "1B-加宽", "1B-更深", "800M", "A2 目标803M", "A3 目标806M", "A 深而窄(880M)", "A' 更深", "A'' 再深", "C 折中"}

#: ══════════ SOTA 对照（公开数据）══════════
SOTA = [
    #: (名字, 参数量, L, d, heads, kv, ffn, ctx, 训练 token)
    ("SmolLM2-1.7B",   1.71e9, 24, 2048, 32, 8,   8192, 2048, 11e12),
    ("Qwen2.5-1.5B",   1.54e9, 28, 1536, 12, 2,   8960, 32768, 18e12),
    ("Llama 3.2-1B",   1.24e9, 16, 2048, 32, 8,   8192, 131072, 9e12),
    ("Qwen3-0.6B",     0.60e9, 28, 1024, 16, 8,   3072, 32768, 36e12),
    ("MobileLLM-1.5B", 1.50e9, 42, 1600, 25, 5,   None, 4096, 1e12),
    ("Gemma-2-2B",     2.61e9, 26, 2304,  8, 4,   9216, 8192, 2e12),
]

OURS_TOKENS = 10.378e9
TARGET_TOKENS = 16.4e9      #: 800M × 20 tok/param


def main() -> int:
    print("=" * 100)
    print("800M 架构核算")
    print("=" * 100)

    #: ── ① 候选对比 ──
    print("\n【① 候选设计】\n")
    hdr = (f"{'方案':11s} {'d':>5s} {'L':>3s} {'h':>3s} {'kv':>3s} {'hd':>4s} "
           f"{'ffn':>5s} {'参数':>13s} {'attn%':>6s} {'mlp%':>6s} {'embed%':>7s} "
           f"{'tok/param@10.4B':>16s}")
    print(hdr)
    print("-" * 100)
    rows = []
    for a in CANDIDATES:
        a.qk_norm = a.name in SET_QK
        t = a.total()
        p = a.breakdown_pct()
        tok_per_param = OURS_TOKENS / t
        rows.append((a, t))
        print(f"{a.name:11s} {a.d:5d} {a.layers:3d} {a.heads:3d} {a.kv:3d} "
              f"{a.hd:4d} {a.ffn:5d} {t:13,d} "
              f"{p['attn.q']+p['attn.kv']+p['attn.o']+p['attn.qk_norm']:5.1f}% "
              f"{p['mlp.swiglu']:5.1f}% {p['embedding(tied)']:6.1f}% "
              f"{tok_per_param:15.1f}")

    #: ── ② 推荐方案的明细 ──
    best = CANDIDATES[0]
    best.qk_norm = True
    print(f"\n【② 推荐方案明细：{best.name}】\n")
    print(f"  配置: d={best.d} · L={best.layers} · heads={best.heads}"
          f"(hd={best.hd}) · kv={best.kv} · ffn={best.ffn} · "
          f"vocab={best.vocab} · {'tied' if best.tied else 'untied'} · "
          f"QK-Norm={best.qk_norm}")
    print()
    for k, v in best.parts().items():
        print(f"    {k:18s} {v:13,d}  ({v/best.total()*100:5.2f}%)")
    print(f"    {'─'*18} {'─'*13}")
    print(f"    {'总计':18s} {best.total():13,d}")
    print(f"\n    每层: {best.layer_total():,} 参数 "
          f"（attn {sum(best.attn().values()):,} + mlp {sum(best.mlp().values()):,} "
          f"+ norm {best.norms():,}）")
    print(f"    与 800M 目标差: {best.total()-800_000_000:+,d} 参数 "
          f"({(best.total()/800e6-1)*100:+.2f}%)")

    #: ── ③ 训练预算 ──
    print(f"\n【③ 训练预算（{best.name}）】\n")
    TPS = 35_147          #: 实测 tok/s（M500L 单卡 A800）
    for label, tokens in [("现状", OURS_TOKENS), ("Chinchilla 最优", TARGET_TOKENS)]:
        tpp = tokens / best.total()
        hours = tokens / TPS / 3600
        print(f"  {label:16s} {tokens/1e9:6.2f}B token · "
              f"{tpp:5.1f} tok/param · {hours:6.1f} 小时 · "
              f"¥{hours*5.5:7.0f}")
    print(f"\n  ⚠️ 注意：800M 比 500M 慢。按 500M 的 35,147 tok/s 估，"
          f"实际约低 60%（前后向 FLOPs ∝ 参数）")
    for tps in (35_147, 22_000, 14_000):
        h = TARGET_TOKENS / tps / 3600
        print(f"    若 {tps:6,d} tok/s → 16.4B = {h:6.1f} 小时 · ¥{h*5.5:7.0f}")

    #: ── ④ 与 SOTA 对比 ──
    print(f"\n【④ 与 SOTA 小模型对比】\n")
    print(f"{'模型':16s} {'参数':>8s} {'L':>3s} {'d':>5s} {'h':>3s} {'kv':>3s} "
          f"{'ctx':>7s} {'训练token':>10s} {'tok/param':>10s}")
    print("-" * 90)
    for name, p, L, d, h, kv, ffn, ctx, tok in SOTA:
        print(f"{name:16s} {p/1e9:7.2f}B {L:3d} {d:5d} {h:3d} {kv:3d} "
              f"{ctx:7d} {tok/1e12:9.1f}T {tok/p:10.0f}")
    print("-" * 90)
    print(f"{'我们（方案A）':16s} {best.total()/1e9:7.2f}B {best.layers:3d} "
          f"{best.d:5d} {best.heads:3d} {best.kv:3d} "
          f"{CTX:7d} {OURS_TOKENS/1e9:9.2f}B {OURS_TOKENS/best.total():10.1f}")
    print(f"{'我们（补到16.4B）':16s} {'':8s} {'':3s} {'':5s} {'':3s} {'':3s} "
          f"{'':7s} {TARGET_TOKENS/1e9:9.2f}B {TARGET_TOKENS/best.total():10.1f}")

    print(f"\n  ⚠️ 差距：Qwen2.5-1.5B 是 11,700 tok/param，我们是 12.7（补到 16.4B 是 20.4）")
    print(f"      ⇒ 差 {11_700/20.4:.0f} 倍。**「前沿小模型那种能力」追不平。**")

    #: ── ⑤ 上下文扩展 ──
    print("\n【⑤ 上下文分阶段】\n")
    for stage, ctx, extra in [
        ("主训练", 4096, 0),
        ("长文继续", 8192, 0.5e9),
        ("退火", 8192, 0.3e9),
    ]:
        print(f"  {stage:10s} ctx={ctx:6d} · +{extra/1e9:.1f}B token")
    print("  推理期 YaRN 扩到 32K（不改权重，改 RoPE 频率）")

    #: ── 导出 ──
    out = {
        "recommended": {**asdict(best), "hd": best.hd,
                        "total_params": best.total(),
                        "parts": best.parts(),
                        "breakdown_pct": best.breakdown_pct(),
                        "qk_norm": True},
        "candidates": [{"name": a.name, "d": a.d, "layers": a.layers,
                        "heads": a.heads, "kv": a.kv, "ffn": a.ffn,
                        "hd": a.hd, "total": t} for a, t in rows],
        "sota": [{"name": n, "params": p, "layers": L, "d": d, "heads": h,
                  "kv": kv, "ctx": ctx, "tokens": tok, "tok_per_param": tok/p}
                 for n, p, L, d, h, kv, f, ctx, tok in SOTA],
    }
    p = __import__("pathlib").Path(__file__).with_suffix(".json")
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n→ {p.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


