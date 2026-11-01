"""**我的第三遍：`corpus-v6` 的全量文档级精确哈希审计。**

## 为什么这次用这个最笨的方法

我自己的前四次尝试都失败了，教训写在代码里：

  ① v1：把每篇摘要存成 Python `list[tuple[int,int]]` —— 每篇 70 字节，
     1000 万篇 = 700 MB 纯对象开销 ⇒ OOM
  ② v2：`np.asarray(arr, dtype=np.int64)` —— **把 2 GB 的 bin 复制成 8 GB** ⇒ OOM
  ③ v2b：加了逐块 `posix_fadvise`，但仍用 memmap ——
     **页缓存算进 RSS，峰值 ≈ 文件大小** ⇒ 2 GB 的 bin 一个人就撑爆
  ④ 三次都是 cgroup 精确 **2 GiB** 的锅（`free -g` 显示的 1 TB 是宿主的，会骗人）

**所以这次改用审计 A 验证过的方式**：
  · `open().read(CH)` 分块读，**完全不用 memmap**
  · 摘要一律 `np.uint64`（每篇 8 字节）
  · 保持 uint16，绝不转 int64
  · 每个 profile 算完立刻 `np.save` 到盘上并释放

## 查什么

  1. v6 每个 profile **内部**的整篇精确重复
  2. v6 **跨 profile** 共享同一篇文档
  3. v6 与**隔离区**（7 个 bin）的共享 —— 验证隔离是否真隔离
  4. manifest 账目 vs 实际字节
  5. **空 profile**（`paper_clean` 是 0 字节的那个）

**只读，不动任何文件。**
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import time

import numpy as np

T = pathlib.Path("/root/autodl-tmp")
CACHE = T / "_auditC2"
CACHE.mkdir(exist_ok=True)
CH = 8_000_000          #: 每次读 800 万字节 = 400 万 token


def doc_hashes(path: pathlib.Path) -> np.ndarray:
    """一篇文档一个 uint64。分块读，不用 memmap，不转 int64。"""
    out: list[int] = []
    carry = hashlib.blake2b(digest_size=8)   #: 跨块的残篇
    carry_len = 0
    with open(path, "rb", buffering=0) as f:
        while True:
            raw = f.read(CH)
            if not raw:
                break
            a = np.frombuffer(raw, dtype=np.uint16)
            eos = np.flatnonzero(a == 1)
            s = 0
            for e in eos.tolist():
                if e > s:
                    carry.update(raw[2 * s: 2 * e])
                    carry_len += (e - s)
                if carry_len >= 4:
                    out.append(int.from_bytes(carry.digest(), "little"))
                carry = hashlib.blake2b(digest_size=8)
                carry_len = 0
                s = e + 1
            if s < len(a):
                carry.update(raw[2 * s:])
                carry_len += (len(a) - s)
            del a
    if carry_len >= 4:
        out.append(int.from_bytes(carry.digest(), "little"))
    return np.asarray(out, dtype=np.uint64)


def collect() -> dict[str, list[pathlib.Path]]:
    profs: dict[str, list[pathlib.Path]] = {}
    v6 = T / "corpus-v6"
    if v6.is_dir():
        for d in sorted(v6.iterdir()):
            if d.is_dir():
                bs = sorted(b for b in d.glob("*.bin") if b.exists())
                if bs:
                    profs[f"v6/{d.name}"] = bs
    qd = T / "corpus-clean" / "_quarantine"
    if qd.is_dir():
        for b in sorted(qd.glob("*.bin")):
            profs[f"QUAR/{b.stem}"] = [b]
    return profs


def main() -> int:
    t0 = time.time()
    print("=" * 88, flush=True)
    print("我的第三遍 · corpus-v6 全量文档级精确哈希", flush=True)
    print("=" * 88, flush=True)
    profs = collect()
    print(f"  {len(profs)} 个 profile", flush=True)

    names = sorted(profs)
    idx: dict[str, int] = {}
    sizes: dict[str, int] = {}
    for i, name in enumerate(names, 1):
        hs: list[np.ndarray] = []
        for b in profs[name]:
            h = doc_hashes(b)
            if h.size:
                hs.append(h)
        if not hs:
            print(f"  ⚠️ {name:22s} **0 篇文档**（空 profile？）", flush=True)
            continue
        arr = np.concatenate(hs)
        np.save(CACHE / f"{i:03d}.npy", arr)
        idx[name] = i
        sizes[name] = len(arr)
        del hs, arr
        if i % 5 == 0 or i == len(names):
            print(f"  [{time.time()-t0:5.0f}s] {i:3d}/{len(names)} · "
                  f"累计 {sum(sizes.values()):>10,} 篇", flush=True)

    print(f"\n  总 {sum(sizes.values()):,} 篇 · {len(sizes)} 个非空 profile",
          flush=True)

    #: ── ① 内部重复 ──
    print("\n" + "=" * 88, flush=True)
    print("① 每个 profile 内部的整篇精确重复", flush=True)
    print("=" * 88, flush=True)
    inner = []
    for name, i in idx.items():
        a = np.load(CACHE / f"{i:03d}.npy")
        dup = len(a) - np.unique(a).size
        if dup:
            inner.append((dup / len(a), name, dup, len(a)))
    inner.sort(reverse=True)
    if not inner:
        print("  ✅ 所有 profile 内部整篇重复 = 0", flush=True)
    for r, name, d, n in inner[:25]:
        flag = "🚨" if r > 0.05 else "⚠️"
        print(f"  {flag} {name:24s} {d:>8,} 重复 / {n:>9,} 篇 = {r*100:5.2f}%",
              flush=True)

    #: ── ② 跨 profile 共享 ──
    print("\n" + "=" * 88, flush=True)
    print("② 跨 profile 共享同一篇文档", flush=True)
    print("=" * 88, flush=True)
    allh, allp = [], []
    for name, i in idx.items():
        a = np.load(CACHE / f"{i:03d}.npy")
        allh.append(a)
        allp.append(np.full(len(a), i, dtype=np.uint16))
        del a
    H = np.concatenate(allh)
    P = np.concatenate(allp)
    del allh, allp
    print(f"  合并 {len(H):,} 篇（{H.nbytes/2**20:.0f} MB）", flush=True)
    o = np.argsort(H, kind="stable")
    H, P = H[o], P[o]
    del o
    same = np.flatnonzero(H[1:] == H[:-1])
    print(f"  相邻相同 {len(same):,} 处", flush=True)
    rev = {v: k for k, v in idx.items()}
    pair: dict[tuple[int, int], int] = {}
    i = 0
    while i < len(same):
        j = i
        while j + 1 < len(same) and same[j + 1] == same[j] + 1:
            j += 1
        g = np.unique(P[same[i]: same[j] + 2])
        if len(g) > 1:
            for x in range(len(g)):
                for y in range(x + 1, len(g)):
                    k = (int(g[x]), int(g[y]))
                    pair[k] = pair.get(k, 0) + 1
        i = j + 1
    rows = []
    for (x, y), c in pair.items():
        a, b = rev[x], rev[y]
        fa = c / max(sizes.get(a, 1), 1)
        fb = c / max(sizes.get(b, 1), 1)
        rows.append((max(fa, fb), a, b, c, fa, fb))
    rows.sort(reverse=True)
    if not rows:
        print("  ✅ 没有任何两个 profile 共享同一篇文档", flush=True)
    for m, a, b, c, fa, fb in rows[:30]:
        flag = "🚨" if "QUAR/" in a or "QUAR/" in b else "⚠️"
        print(f"  {flag} {a:24s} ↔ {b:24s} 共享 {c:>8,} 篇 "
              f"({fa*100:5.2f}% / {fb*100:5.2f}%)", flush=True)

    #: ── ③ 账目 ──
    print("\n" + "=" * 88, flush=True)
    print("③ 账目 + 空 profile 检查", flush=True)
    print("=" * 88, flush=True)
    man = json.loads((T / "corpus-v6" / "manifest.json").read_text(encoding="utf-8"))
    bad = 0
    tot = 0
    for name, info in sorted(man["profiles"].items()):
        d = T / "corpus-v6" / name
        act = sum(b.stat().st_size for b in d.glob("*.bin") if b.exists()) // 2
        tot += act
        if act == 0:
            print(f"  ⚠️ {name:20s} **0 token**（空 profile，该清掉）", flush=True)
            bad += 1
        elif abs(act - info["train_tokens"]) > max(1000, act * 0.001):
            print(f"  ❌ {name:20s} 记 {info['train_tokens']:,} 实 {act:,}",
                  flush=True)
            bad += 1
    print(f"  合计 记 {man['total_train_tokens']/1e9:.4f}B · "
          f"实 {tot/1e9:.4f}B · "
          f"{'✅' if abs(tot-man['total_train_tokens']) < tot*0.001 else '❌'}",
          flush=True)
    print(f"  异常 profile：{bad} 个", flush=True)

    print(f"\n→ 完成 {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
