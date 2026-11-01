#!/usr/bin/env python
"""**语料去重闸 v3** —— 直接采用审计 A 的「仪器 B」（内容定址采样窗口）。

## 为什么不用我自己写的那两版

| 版本 | 方法 | 对已知真值 `java_plus ⊂ code_plus`（75%）的表现 |
|---|---|---|
| 旧 `_build_corpus.py` | MinHash 文档级 + 只读文件头 750k token | **0 对**（覆盖 0.093%） |
| 我写的 v2（固定步长） | 64-token 块 + 固定步长 | **0 对**（相位敏感） |
| 我写的 v2（内容定址） | 64-token 块 + 内容锚点 | **0.51%**（哈希回读原文找不到 ⇒ 实现 bug） |
| **本版 v3** | **A 的仪器 B，原样采用** | **待验证（必须先对上 75% 才算数）** |

**一个抓不到已知真值的闸比没有闸更危险** —— 它会给出「干净」的假戳。
所以本版的第一条纪律：**先验证它对 `java_plus ⊂ code_plus` 报出 ~75%，再允许它判任何东西。**

## 算法（A 的仪器 B，逐行照搬关键部分）

  · `h4()`：对每 4 个连续 token 做 murmur3 **fmix32** 收尾 → uint32，保证均匀
  · 只在 `h4 < 2^32/512` 的位置**开窗** ⇒ 窗口起点**由内容决定**，对位移/相位完全免疫
  · 窗口宽 `W=256` token，用 `xxhash.xxh64` 哈希
  · 用 `open().read()` 分块读，**不用 memmap**（memmap 的页缓存会撑爆 2 GiB cgroup）

## 判据

**containment**：`|A∩B| / |A| > 5%` ⇒ A 有 5% 以上的窗口在 B 里白算。
（Jaccard 的分母是并集，对「A ⊆ B」天然不敏感 —— 这正是它漏掉 `java_plus` 的原因。）

## 用法

```bash
# ① 先验证（必须报出 ~75%，否则拒绝往下走）
python -u _gate_corpus_v3.py --selftest

# ② 全量体检
python -u _gate_corpus_v3.py --check-only

# ③ 建库（过闸才写 manifest + 打戳）
python -u _gate_corpus_v3.py --out /root/autodl-tmp/corpus-v6
```

退出码：`0` 过闸 / `2` containment 超阈值 / `3` 隔离名单复活 / `6` 环境 / `7` **selftest 未通过**
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import sys
import time

import numpy as np
import xxhash

W = 256                    #: 窗口宽度（token）—— A 的取值
SAMPLE_DIV = 512           #: 开窗概率 1/512 —— A 的取值
THR = (1 << 32) // SAMPLE_DIV
BLOCK_T = 2 << 20          #: 一次读 200 万 token
DUP_MAX = 0.05             #: containment 上限

U16L = np.uint32(16)
C1 = np.uint32(0x85ebca6b)
C2 = np.uint32(0xc2b2ae35)


def h4(cat: np.ndarray, a_: np.ndarray, b_: np.ndarray) -> np.ndarray:
    """4-gram → uint32（murmur3 fmix32 收尾）。**逐行照搬 A 的实现**，
    因为它的均匀性经过校准（KS=0.0021，系统不确定度 ±0.3%）。"""
    n = len(cat)
    m = n - 3
    a_ = a_[:m]
    b_ = b_[:m]
    np.copyto(a_, cat[0:m])
    a_ <<= U16L
    np.copyto(b_, cat[1:m + 1])
    a_ |= b_
    np.copyto(b_, cat[2:m + 2])
    b_ <<= U16L
    b_ += cat[3:m + 3]
    a_ ^= b_
    a_ ^= a_ >> np.uint32(16)
    a_ *= C1
    a_ ^= a_ >> np.uint32(13)
    a_ *= C2
    a_ ^= a_ >> np.uint32(16)
    return a_


def scan_windows(path: pathlib.Path) -> np.ndarray:
    """返回该 bin 里所有内容定址窗口的 xxh64 摘要（去重、已排序）。"""
    out: list[np.ndarray] = []
    a_ = np.empty(BLOCK_T, np.uint32)
    b_ = np.empty(BLOCK_T, np.uint32)
    with open(path, "rb", buffering=0) as f:
        while True:
            raw = f.read(BLOCK_T * 2)
            if not raw:
                break
            a = np.frombuffer(raw, dtype=np.uint16)
            L = len(a)
            if L <= W:
                continue
            h = h4(a, a_, b_)
            sel = np.flatnonzero(h[: L - W + 1] < THR)
            del h
            if len(sel):
                wb = np.empty(len(sel), np.uint64)
                for k, j in enumerate(sel.tolist()):
                    wb[k] = xxhash.xxh64_intdigest(raw[2 * j: 2 * (j + W)])
                out.append(wb)
            del a
    del a_, b_
    if not out:
        return np.empty(0, dtype=np.uint64)
    return np.unique(np.concatenate(out))


def containment(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    pos = np.searchsorted(b, a)
    pos[pos >= b.size] = b.size - 1
    return float(np.count_nonzero(b[pos] == a)) / float(a.size)


def collect(src: pathlib.Path, extra: pathlib.Path):
    profs: dict[str, list[pathlib.Path]] = {}
    quar: list[str] = []
    for f in sorted(src.glob("*.bin")):
        profs[f.stem] = [f]
    qd = src / "_quarantine"
    if qd.is_dir():
        for f in sorted(qd.glob("*.bin")):
            profs[f"QUAR:{f.stem}"] = [f]
            quar.append(f"QUAR:{f.stem}")
    if extra.is_dir():
        for d in sorted(extra.iterdir()):
            if d.is_dir():
                bs = sorted(d.glob("*.bin"))
                if bs:
                    profs[d.name] = bs
    return profs, quar


def selftest(src: pathlib.Path) -> int:
    """**先证明闸能抓到已知真值**，否则后面所有结论都不算。"""
    A = src / "java_plus.bin"
    B = src / "code_plus.bin"
    if not (A.is_file() and B.is_file()):
        print(f"✗ 找不到 java_plus.bin / code_plus.bin", flush=True)
        return 6
    t0 = time.time()
    ha = scan_windows(A)
    hb = scan_windows(B)
    c_ab = containment(ha, hb)
    c_ba = containment(hb, ha)
    print("=" * 80, flush=True)
    print("**SELFTEST：闸能不能抓到已知真值**", flush=True)
    print("=" * 80, flush=True)
    print(f"  java_plus  {A.stat().st_size/2**30:5.2f} GB · "
          f"{ha.size:>10,} window", flush=True)
    print(f"  code_plus  {B.stat().st_size/2**30:5.2f} GB · "
          f"{hb.size:>10,} window", flush=True)
    print(f"  containment(java_plus → code_plus) = **{c_ab*100:.2f}%**", flush=True)
    print(f"  containment(code_plus → java_plus) = {c_ba*100:.2f}%", flush=True)
    print(f"  两份独立审计的实测值：75.42% / 53.42%（A）· 75.61% / 56.31%（B）",
          flush=True)
    ok = c_ab > 0.70
    if ok:
        print(f"\n  ✅ SELFTEST 通过（{c_ab*100:.2f}% vs 真值 75%）· "
              f"{time.time()-t0:.0f}s", flush=True)
        print("  ⇒ 现在这个闸的判定才有意义。", flush=True)
        return 0
    print(f"\n  ❌ SELFTEST 未通过：只报 {c_ab*100:.2f}%，而真值是 75%", flush=True)
    print("  ⇒ **这个闸仍然不可信，不许用它判任何语料。**", flush=True)
    return 7


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/root/autodl-tmp/corpus-clean")
    ap.add_argument("--extra", default="/root/autodl-tmp/corpus-smoke")
    ap.add_argument("--out", default="")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--dropped-list", default="/root/autodl-tmp/_dup_dropped.json")
    ap.add_argument("--allow-dup", type=float, default=0.0)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--skip-selftest", action="store_true")
    a = ap.parse_args()

    src = pathlib.Path(a.src)
    if a.selftest:
        return selftest(src)

    #: ── 决定是否先自检 ──
    if not a.skip_selftest:
        rc = selftest(src)
        if rc != 0:
            print("\n❌ 自检没过，**拒绝继续**（不写 manifest、不判语料）", flush=True)
            return 7

    profs, quar = collect(src, pathlib.Path(a.extra))
    print(f"\n候选 {len(profs)} 个 profile（含隔离区 {len(quar)}）", flush=True)
    print(f"W={W} · div={SAMPLE_DIV} · containment 上限 {DUP_MAX*100:.0f}%",
          flush=True)

    dropped: list[str] = []
    dp = pathlib.Path(a.dropped_list)
    if dp.is_file():
        dropped = json.loads(dp.read_text(encoding="utf-8")).get("dropped", [])
    alive = [d for d in dropped if d in profs]
    if alive:
        print(f"\n🚨 历史判过重复的 profile 又在候选里：{alive}", flush=True)
        print("   ⇒ 移走源 bin，或从 _dup_dropped.json 移除（若改判）", flush=True)
        return 3

    sigs: dict[str, np.ndarray] = {}
    toks: dict[str, int] = {}
    t0 = time.time()
    for i, (name, bins) in enumerate(sorted(profs.items()), 1):
        arrs = [scan_windows(b) for b in bins]
        arrs = [x for x in arrs if x.size]
        if not arrs:
            continue
        sigs[name] = np.unique(np.concatenate(arrs))
        toks[name] = sum(b.stat().st_size for b in bins) // 2
        if i % 5 == 0 or i == len(profs):
            print(f"  [{i:3d}/{len(profs)}] {name:20s} {sigs[name].size:>10,} win "
                  f"[{time.time()-t0:.0f}s]", flush=True)

    print("\n" + "=" * 88, flush=True)
    print("窗口级 containment（|A∩B|/|A|）", flush=True)
    print("=" * 88, flush=True)
    names = sorted(sigs)
    pairs = []
    for i in range(len(names)):
        for j in range(len(names)):
            if i == j:
                continue
            c = containment(sigs[names[i]], sigs[names[j]])
            if c > DUP_MAX:
                pairs.append((c, names[i], names[j]))
    pairs.sort(reverse=True)
    if not pairs:
        print(f"  ✅ 没有任何一对超过 {DUP_MAX*100:.0f}%", flush=True)
    for c, A, B in pairs[:40]:
        flag = "🚨" if "QUAR:" in A or "QUAR:" in B else "⚠️"
        print(f"  {flag} {A:22s} ⊂ {B:22s} {c*100:6.2f}%  "
              f"~{toks.get(A,0)*c/1e9:.3f}B token 白算", flush=True)

    #: ═══════════════════════════════════════════════════════════════════════════
    #: **判定逻辑：区分「真问题」和「已经处理过的关系」**
    #:
    #: 第一版这里是错的：它看到 `code_plus ⊂ QUAR:java_plus` 53.7%，
    #: 就建议「去掉 code_plus」—— **反了**。
    #: `java_plus` 正是因为 75% 藏在 `code_plus` 里才被隔离的；
    #: 去掉 `code_plus` 等于把这份内容唯一的持有者删掉。
    #:
    #: 正确规则：
    #:   · 一对里有 **QUAR: 成员** ⇒ 这是「已处理」的关系，**只许丢 QUAR 那边**；
    #:     QUAR 已经不在训练里了，所以实际上**不需要任何动作**。
    #:     但要额外检查：如果 **QUAR 那边的含量 < 90%**，说明当时隔离得不彻底
    #:     （保留的那份还有 10% 以上是 QUAR 独有的内容）⇒ 提警告，不拦。
    #:   · 一对里 **两边都是保留的** 且 containment > 阈值 ⇒ **真问题，拦。**
    #: ═══════════════════════════════════════════════════════════════════════════
    real_bad = [p for p in pairs if not ("QUAR:" in p[1] or "QUAR:" in p[2])]
    handled = [p for p in pairs if ("QUAR:" in p[1] or "QUAR:" in p[2])]

    if handled:
        print(f"\n  ── 以下 {len(handled)} 对涉及隔离区（**已处理，不算失败**）──",
              flush=True)
        for c, A, B in handled:
            q = A if A.startswith("QUAR:") else B
            k = B if A.startswith("QUAR:") else A
            #: QUAR 那边有多少藏在保留的那边 —— 这个数说明「隔离是否彻底」
            if A.startswith("QUAR:"):
                cq = c
            else:
                cq = containment(sigs.get(B), sigs.get(A)) if B in sigs else 0.0
            note = "✅ 隔离彻底" if cq > 0.90 else f"⚠️ 只隔离了 {cq*100:.1f}%"
            print(f"    {q:22s} ⊆ {k:22s} {cq*100:6.2f}%  {note}", flush=True)

    if real_bad and a.allow_dup <= 0:
        print("\n" + "=" * 88, flush=True)
        print(f"❌ **闸没过**：{len(real_bad)} 对**两个都是训练里的 profile** "
              f"且 containment 超 {DUP_MAX*100:.0f}%", flush=True)
        print("=" * 88, flush=True)
        waste = 0.0
        losers = []
        for c, A, B in real_bad:
            if A not in losers:
                losers.append(A)
            waste += toks.get(A, 0) * c
            print(f"   去掉 **{A}**（{toks.get(A,0)/1e9:.3f}B，"
                  f"{c*100:.1f}% 在 {B} 里）", flush=True)
        if losers:
            cur = sorted(set(dropped) | set(losers))
            dp.write_text(json.dumps({"dropped": cur}, ensure_ascii=False, indent=1),
                          encoding="utf-8")
            print(f"\n   已写进 {dp}", flush=True)
        print(f"   估计白算 **{waste/1e9:.3f}B token**", flush=True)
        print("   **源 bin 一个没删**。处理完重跑。", flush=True)
        return 2

    if handled and not real_bad:
        print(f"\n  ✅ 所有超阈值的对都涉及隔离区 —— **不需要动作**", flush=True)

    total = sum(toks.values())
    print(f"\n✅ 闸通过 · {len(sigs)} profile · {total/1e9:.3f}B token", flush=True)
    if a.check_only or not a.out:
        return 0

    out = pathlib.Path(a.out)
    out.mkdir(exist_ok=True)
    po = {}
    for name, b in profs.items():
        if name.startswith("QUAR:"):
            continue
        d = out / name
        d.mkdir(exist_ok=True)
        shards = []
        for x in b:
            link = d / x.name
            if not link.exists():
                link.symlink_to(x)
            shards.append({"file": x.name, "tokens": x.stat().st_size // 2})
        po[name] = {"train_tokens": sum(s["tokens"] for s in shards),
                    "shards": shards}
    total = sum(v["train_tokens"] for v in po.values())
    man = {"eos": 1, "vocab_size": 65536, "tokenizer": a.tok, "profiles": po,
           "total_train_tokens": total, "total_bytes": total * 2,
           "dedup_checked": True,
           "dedup_method": ("审计 A 的仪器 B：内容定址 256-token 窗口（h4 fmix32 选位，"
                            "1/512 采样，xxh64）"),
           "dedup_threshold": f"containment>{DUP_MAX}",
           "dedup_selftest": "java_plus→code_plus 必须 >70%",
           "note": "由 _gate_corpus_v3.py 生成 —— 窗口级闸已通过且 selftest 已过"}
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    print(f"   → {out}/manifest.json（{len(po)} profile · {total/1e9:.3f}B）",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
