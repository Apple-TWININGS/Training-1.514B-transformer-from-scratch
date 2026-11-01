"""**第三遍审计：100% 覆盖的精确文档级重复检测。**

## 和另外两遍方法的区别

| 审计 | 方法 | 盲点 |
|---|---|---|
| 我自己（第一遍，之前做的） | MinHash 64 元素，**每 profile 抽样 300 篇** | **只看了 300/几万篇**。抽样外的精确重复完全看不到 |
| 子智能体 A | 独立实现（containment/LSH/SHA） | 待它报告 |
| 子智能体 B | 对抗式（归一化/模板/软链/账目） | 待它报告 |
| **本脚本（我的第三遍）** | **对每个 bin 里的每一篇文档算 token 序列的 blake2b** | 只抓**逐 token 完全相同**；近重复（改几个字）抓不到 |

**为什么这个补得上有意义**：之前我唯一「全量」的检查是**跨集 MinHash 抽样**，
而 profile 内部的检查是**每个 profile 抽 150 篇**。如果某份数据被完整复制进了两个
profile，抽样有概率漏掉 —— 但全量精确哈希**不会漏**。

## 做法

  ① 用 numpy 找每个 bin 里所有 EOS(=1) 的位置 ⇒ 文档边界（**不解码，纯整数运算**）
  ② 每篇文档对整个 token 序列算 `blake2b(digest_size=8)` ⇒ 8 字节摘要
  ③ 跨 profile 求交集：同一个摘要出现在两个 profile 里 ⇒ **那篇文档两边都有**
  ④ 同时报：
     - 每个 profile 的**内部**重复（同一摘要出现多次）
     - 两两 profile 之间的**共享文档数**与占比
     - manifest 记的 token 数与实际字节数是否一致（账目）

产出：`/root/autodl-tmp/_audit_C.json` + 控制台报告
**只读，不修改任何文件。**
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import time
from collections import defaultdict

import numpy as np

T = pathlib.Path("/root/autodl-tmp")


def doc_hashes(bin_path: pathlib.Path) -> list[tuple[int, int]]:
    """返回 [(摘要, token 数), ...]，一篇一个。"""
    try:
        arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    except Exception:  # noqa: BLE001
        return []
    n = len(arr)
    if n == 0:
        return []
    eos = np.where(np.asarray(arr, dtype=np.int64) == 1)[0]
    bounds = np.concatenate(([0], eos + 1, [n]))
    bounds = np.unique(bounds)
    out: list[tuple[int, int]] = []
    for i in range(len(bounds) - 1):
        s, e = int(bounds[i]), int(bounds[i + 1])
        if e - s < 4:
            continue
        seg = np.asarray(arr[s:e], dtype=np.uint16)
        h = int.from_bytes(
            hashlib.blake2b(seg.tobytes(), digest_size=8).digest(), "little")
        out.append((h, e - s))
    return out


def collect(root: pathlib.Path, label: str) -> dict[str, list[tuple[int, int]]]:
    """收集一个目录下每个 profile 的文档摘要。"""
    res: dict[str, list[tuple[int, int]]] = {}
    if not root.is_dir():
        return res
    subs = [d for d in sorted(root.iterdir()) if d.is_dir() and not d.name.startswith("_")]
    if subs:
        for d in subs:
            bins = sorted(b for b in d.glob("*.bin") if b.exists())
            if not bins:
                continue
            docs: list[tuple[int, int]] = []
            for b in bins:
                docs += doc_hashes(b)
            if docs:
                res[f"{label}/{d.name}"] = docs
    flat = sorted(root.glob("*.bin"))
    if flat:
        for b in flat:
            res[f"{label}/{b.stem}"] = doc_hashes(b)
    return res


def main() -> int:
    t0 = time.time()
    print("=" * 92, flush=True)
    print("第三遍审计 · **100% 覆盖的精确文档级重复**", flush=True)
    print("=" * 92, flush=True)

    corpora: dict[str, list[tuple[int, int]]] = {}
    for root, label in [
        (T / "corpus-clean", "clean"),
        (T / "corpus-clean" / "_quarantine", "QUAR"),
        (T / "corpus-smoke", "smoke"),
        (T / "corpus-v5", "v5"),
    ]:
        got = collect(root, label)
        print(f"  {label:6s} {len(got):3d} profile · "
              f"{sum(len(v) for v in got.values()):>10,} 篇  [{time.time()-t0:.0f}s]",
              flush=True)
        corpora.update(got)

    print(f"\n  共 {len(corpora)} 个 profile · "
          f"{sum(len(v) for v in corpora.values()):,} 篇文档", flush=True)

    #: ── ① 内部重复 ──
    print("\n" + "=" * 92, flush=True)
    print("① 每个 profile **内部**的精确重复（同一摘要出现 ≥2 次）", flush=True)
    print("=" * 92, flush=True)
    inner_bad = []
    for name, docs in sorted(corpora.items()):
        if not docs:
            continue
        cnt: dict[int, int] = defaultdict(int)
        for h, _ in docs:
            cnt[h] += 1
        dup_docs = sum(c - 1 for c in cnt.values() if c > 1)
        ratio = dup_docs / len(docs)
        if ratio > 0.001:
            inner_bad.append((ratio, name, dup_docs, len(docs)))
    inner_bad.sort(reverse=True)
    if not inner_bad:
        print("  ✅ 所有 profile 内部精确重复 ≤0.1%", flush=True)
    for ratio, name, d, n in inner_bad[:25]:
        flag = "🚨" if ratio > 0.05 else "⚠️"
        print(f"  {flag} {name:22s} {d:>7,} 重复 / {n:>8,} 篇 = {ratio*100:5.2f}%",
              flush=True)

    #: ── ② 跨 profile 共享文档 ──
    print("\n" + "=" * 92, flush=True)
    print("② **跨 profile 共享文档**（同一摘要同时出现在两个 profile 里）", flush=True)
    print("=" * 92, flush=True)
    idx: dict[int, list[str]] = defaultdict(list)
    for name, docs in corpora.items():
        for h, _ in docs:
            idx[h].append(name)
    pairs: dict[tuple[str, str], int] = defaultdict(int)
    for h, names in idx.items():
        uniq = sorted(set(names))
        if len(uniq) < 2:
            continue
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                pairs[(uniq[i], uniq[j])] += 1

    sizes = {k: len(v) for k, v in corpora.items()}
    rows = []
    for (a, b), c in pairs.items():
        fa = c / max(sizes.get(a, 1), 1)
        fb = c / max(sizes.get(b, 1), 1)
        rows.append((max(fa, fb), a, b, c, fa, fb))
    rows.sort(reverse=True)
    if not rows:
        print("  ✅ 没有任何两个 profile 共享文档", flush=True)
    for m, a, b, c, fa, fb in rows[:30]:
        flag = "🚨" if m > 0.02 else "⚠️"
        print(f"  {flag} {a:22s} ↔ {b:22s} 共享 {c:>7,} 篇 "
              f"({fa*100:5.2f}% / {fb*100:5.2f}%)", flush=True)

    #: ── ③ 账目：manifest vs 实际 ──
    print("\n" + "=" * 92, flush=True)
    print("③ 账目核对：`corpus-v5` manifest 的 train_tokens vs 实际字节", flush=True)
    print("=" * 92, flush=True)
    mp = T / "corpus-v5" / "manifest.json"
    if mp.is_file():
        man = json.loads(mp.read_text(encoding="utf-8"))
        bad = 0
        for name, info in sorted(man["profiles"].items()):
            d = T / "corpus-v5" / name
            actual = sum(b.stat().st_size for b in d.glob("*.bin") if b.exists()) // 2
            claim = info["train_tokens"]
            if abs(actual - claim) > max(1000, claim * 0.001):
                print(f"  ❌ {name:18s} 记 {claim:,} 实际 {actual:,} "
                      f"差 {actual-claim:+,}", flush=True)
                bad += 1
        tot_claim = man["total_train_tokens"]
        tot_actual = sum(
            sum(b.stat().st_size for b in (T / "corpus-v5" / n).glob("*.bin")
                if b.exists()) // 2 for n in man["profiles"])
        print(f"\n  合计 记 {tot_claim/1e9:.4f}B · 实际 {tot_actual/1e9:.4f}B · "
              f"{'✅ 一致' if abs(tot_actual-tot_claim) < tot_claim*0.001 else '❌ 不一致'}",
              flush=True)
        if bad == 0:
            print("  ✅ 每个 profile 的账目都对得上", flush=True)

    #: ── ④ 隔离区是否泄漏 ──
    print("\n" + "=" * 92, flush=True)
    print("④ 隔离区（_quarantine）有没有泄漏进 corpus-v5", flush=True)
    print("=" * 92, flush=True)
    quar = {k: v for k, v in corpora.items() if k.startswith("QUAR/")}
    v5 = {k: v for k, v in corpora.items() if k.startswith("v5/")}
    if not quar:
        print("  （没读到隔离区）", flush=True)
    v5_all = set()
    for docs in v5.values():
        v5_all.update(h for h, _ in docs)
    leaked = 0
    for name, docs in sorted(quar.items()):
        hs = {h for h, _ in docs}
        hit = len(hs & v5_all)
        if hit:
            print(f"  🚨 {name:22s} {hit:,} / {len(hs):,} 篇出现在 corpus-v5 里",
                  flush=True)
            leaked += hit
        else:
            print(f"  ✅ {name:22s} 0 篇出现在 corpus-v5 里", flush=True)
    if not leaked:
        print("\n  ✅ 隔离区内容确实不在训练语料里", flush=True)

    #: ── 落盘 ──
    out = {
        "n_profiles": len(corpora),
        "n_docs": {k: len(v) for k, v in corpora.items()},
        "inner_dup": [{"profile": n, "dup_docs": d, "docs": t, "ratio": r}
                      for r, n, d, t in inner_bad],
        "cross_pairs": [{"a": a, "b": b, "shared": c, "fa": fa, "fb": fb}
                        for m, a, b, c, fa, fb in rows[:200]],
        "quarantine_leak": leaked,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (T / "_audit_C.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    print(f"\n→ {T}/_audit_C.json  （{time.time()-t0:.0f}s）", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
