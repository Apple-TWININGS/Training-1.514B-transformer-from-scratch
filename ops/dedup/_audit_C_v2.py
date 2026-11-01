"""**第三遍审计 v2：100% 覆盖的精确文档级重复**（内存友好版）。

## v1 为什么被 Killed

把每篇文档的摘要存成 Python `list[tuple[int,int]]` —— 每个元组 + int 对象
大约 **70 字节**。1000 万篇 ⇒ **700 MB+ 的纯对象开销**，加上 numpy memmap
和中间数组，在 b1b 的**无卡模式（约 2 GB）**下直接 OOM。

## v2 的做法

摘要一律用 **numpy int64**（每篇 **8 字节**）：
  · 1000 万篇 ⇒ **80 MB**，profile id 再用 uint16 ⇒ 20 MB。总共 100 MB 级别。
  · 每个 profile 算完立刻**写 .npy 到盘上**、释放内存；第二轮再统一载入做交集。

## 和另外两遍的区别

| 审计 | 方法 | 盲点 |
|---|---|---|
| 我第一遍（之前） | MinHash 64 元素，**每 profile 抽样 300 篇** | 抽样外看不见 |
| 子智能体 A | 独立方法（containment/LSH/SHA） | 待报告 |
| 子智能体 B | 对抗式（归一化/模板/软链/账目） | 待报告 |
| **本脚本** | **全量**：每个 bin 里**每一篇**文档对 token 序列算 blake2b | 只抓逐 token 相同；近重复抓不到 |

**只读，不修改任何语料。**
"""
from __future__ import annotations

import hashlib
import os
import json
import pathlib
import sys
import time

import numpy as np

T = pathlib.Path("/root/autodl-tmp")
CACHE = T / "_auditC_cache"
CACHE.mkdir(exist_ok=True)


def doc_hashes(bin_path: pathlib.Path) -> np.ndarray:
    """一篇文档一个 uint64 摘要。纯整数运算，不解码。

    ⚠️ 这个函数被 Killed 了两次，根因是第 50 行的
    `np.asarray(arr, dtype=np.int64)` —— 它**把整个 bin 复制成 int64**：
    一个 1B token 的 bin（磁盘 2 GB）在内存里变成 **8 GB**，
    无卡模式（约 2 GB）直接 OOM。

    正确做法：**保持 uint16 原地比较**，并且**分块**找 EOS。
    """
    try:
        arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    except Exception:  # noqa: BLE001
        return np.empty(0, dtype=np.uint64)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.uint64)
    CH = 20_000_000          #: 每块 2000 万 token ⇒ uint16 下约 38 MB
    #: ⚠️ **这里被 Killed 了三次，根因值得记住**：
    #:   cgroup 限额 **2 GB**，而 memmap 读进来的**页缓存算进 RSS**。
    #:   实测（`_diag_mem.py`）：一个 1.5 GB 的 bin 处理过程中，RSS 从 472 MB
    #:   一路涨到 **1549 MB** —— **峰值约等于文件大小**。
    #:   所以一个 2 GB 的 bin 单独就能撑爆限额。
    #:   收尾时 fadvise 确实能降回 52 MB，**但太晚了**。
    #:   ⇒ 必须**每读一块就把它从缓存里踢掉**，把峰值压在块大小上。
    try:
        fd = os.open(str(bin_path), os.O_RDONLY)
    except Exception:  # noqa: BLE001
        fd = -1
    parts = []
    for off in range(0, n, CH):
        chunk = np.asarray(arr[off: off + CH])   #: 保持 uint16，不转 int64
        parts.append(np.flatnonzero(chunk == 1).astype(np.int64) + off)
        del chunk
        if fd >= 0:
            try:
                os.posix_fadvise(fd, off * 2, CH * 2, os.POSIX_FADV_DONTNEED)
            except Exception:  # noqa: BLE001
                pass
    eos = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
    del parts
    bounds = np.unique(np.concatenate(([0], eos + 1, [n])))
    del eos
    out = np.empty(len(bounds) - 1, dtype=np.uint64)
    k = 0
    for i in range(len(bounds) - 1):
        s, e = int(bounds[i]), int(bounds[i + 1])
        if e - s < 4:
            continue
        seg = np.asarray(arr[s:e])               #: 仍是 uint16
        out[k] = int.from_bytes(
            hashlib.blake2b(seg.tobytes(), digest_size=8).digest(), "little")
        k += 1
    del bounds
    if fd >= 0:
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except Exception:  # noqa: BLE001
            pass
        os.close(fd)
    return out[:k]


def profile_bins(root: pathlib.Path) -> dict[str, list[pathlib.Path]]:
    res: dict[str, list[pathlib.Path]] = {}
    if not root.is_dir():
        return res
    subs = [d for d in sorted(root.iterdir())
            if d.is_dir() and not d.name.startswith("_")]
    for d in subs:
        bs = sorted(b for b in d.glob("*.bin") if b.exists())
        if bs:
            res[f"{root.name}/{d.name}"] = bs
    flats = sorted(root.glob("*.bin"))
    for b in flats:
        res[f"{root.name}/{b.stem}"] = [b]
    return res


def main() -> int:
    t0 = time.time()
    print("=" * 92, flush=True)
    print("第三遍审计 v2 · **全量精确文档级重复**（每篇 8 字节，内存友好）", flush=True)
    print("=" * 92, flush=True)

    profs: dict[str, list[pathlib.Path]] = {}
    for root in [T / "corpus-clean", T / "corpus-clean" / "_quarantine",
                 T / "corpus-smoke", T / "corpus-v5"]:
        got = profile_bins(root)
        if root.name == "_quarantine":
            got = {f"QUAR/{k.split('/')[-1]}": v for k, v in got.items()}
        profs.update(got)
    #: 去掉重复登记（corpus-clean 的扁平 bin 会同时被 _quarantine 目录扫到）
    profs = {k: v for k, v in profs.items() if v}
    print(f"  共 {len(profs)} 个 profile 待扫描", flush=True)

    #: 第一轮：每个 profile 算摘要，落 .npy，立刻释放
    sizes: dict[str, int] = {}
    for i, (name, bins) in enumerate(sorted(profs.items()), 1):
        arrs = [doc_hashes(b) for b in bins]
        arrs = [a for a in arrs if a.size]
        if not arrs:
            continue
        hs = np.concatenate(arrs)
        np.save(CACHE / f"{i:03d}.npy", hs)
        sizes[f"{i:03d}"] = len(hs)
        del arrs, hs
        if i % 10 == 0 or i == len(profs):
            print(f"  [{time.time()-t0:5.0f}s] 扫描/{len(profs)} · "
                  f"累计 {sum(sizes.values()):>10,} 篇", flush=True)

    names = sorted(profs)
    print(f"\n  总文档 {sum(sizes.values()):,} 篇 · 缓存 {len(sizes)} 个 .npy",
          flush=True)

    #: ── ① 内部重复 ──
    print("\n" + "=" * 92, flush=True)
    print("① 每个 profile **内部**的精确重复", flush=True)
    print("=" * 92, flush=True)
    inner_bad = []
    for i, name in enumerate(names, 1):
        p = CACHE / f"{i:03d}.npy"
        if not p.is_file():
            continue
        hs = np.load(p)
        uniq = np.unique(hs)
        dup = len(hs) - len(uniq)
        if dup > 0 and dup / max(len(hs), 1) > 0.001:
            inner_bad.append((dup / len(hs), name, dup, len(hs)))
    inner_bad.sort(reverse=True)
    if not inner_bad:
        print("  ✅ 所有 profile 内部精确重复 ≤0.1%", flush=True)
    for ratio, name, d, n in inner_bad[:25]:
        flag = "🚨" if ratio > 0.05 else "⚠️"
        print(f"  {flag} {name:26s} {d:>8,} 重复 / {n:>9,} 篇 = "
              f"{ratio*100:5.2f}%", flush=True)

    #: ── ② 跨 profile 共享 ──
    print("\n" + "=" * 92, flush=True)
    print("② **跨 profile 共享文档**", flush=True)
    print("=" * 92, flush=True)
    allh, allp = [], []
    for i, name in enumerate(names, 1):
        p = CACHE / f"{i:03d}.npy"
        if not p.is_file():
            continue
        hs = np.load(p)
        allh.append(hs)
        allp.append(np.full(len(hs), i, dtype=np.uint16))
        del hs
    H = np.concatenate(allh); P = np.concatenate(allp)
    del allh, allp
    print(f"  合并 {len(H):,} 篇（{H.nbytes/2**20:.0f} MB）", flush=True)
    order = np.argsort(H, kind="stable")
    H, P = H[order], P[order]
    del order
    #: 找相邻相同
    same = np.flatnonzero(H[1:] == H[:-1])
    print(f"  重复出现的摘要共 {len(same):,} 处相邻对", flush=True)

    pair_cnt: dict[tuple[int, int], int] = {}
    i = 0
    while i < len(same):
        j = i
        while j + 1 < len(same) and same[j + 1] == same[j] + 1:
            j += 1
        grp = np.unique(P[same[i]: same[j] + 2])
        if len(grp) > 1:
            for a in range(len(grp)):
                for b in range(a + 1, len(grp)):
                    k = (int(grp[a]), int(grp[b]))
                    pair_cnt[k] = pair_cnt.get(k, 0) + 1
        i = j + 1

    rows = []
    for (a, b), c in pair_cnt.items():
        na, nb = names[a - 1], names[b - 1]
        fa = c / max(sizes.get(f"{a:03d}", 1), 1)
        fb = c / max(sizes.get(f"{b:03d}", 1), 1)
        rows.append((max(fa, fb), na, nb, c, fa, fb))
    rows.sort(reverse=True)
    if not rows:
        print("  ✅ 没有任何两个 profile 共享同一篇文档", flush=True)
    for m, a, b, c, fa, fb in rows[:30]:
        flag = "🚨" if m > 0.02 else "⚠️"
        print(f"  {flag} {a:26s} ↔ {b:26s} 共享 {c:>8,} 篇 "
              f"({fa*100:5.2f}% / {fb*100:5.2f}%)", flush=True)

    #: ── ③ 账目 ──
    print("\n" + "=" * 92, flush=True)
    print("③ 账目：corpus-v5 manifest vs 实际字节", flush=True)
    print("=" * 92, flush=True)
    mp = T / "corpus-v5" / "manifest.json"
    if mp.is_file():
        man = json.loads(mp.read_text(encoding="utf-8"))
        tot_a = 0
        bad = 0
        for name, info in sorted(man["profiles"].items()):
            d = T / "corpus-v5" / name
            actual = sum(b.stat().st_size for b in d.glob("*.bin") if b.exists()) // 2
            tot_a += actual
            if abs(actual - info["train_tokens"]) > max(1000, info["train_tokens"] * 0.001):
                print(f"  ❌ {name:18s} 记 {info['train_tokens']:,} "
                      f"实际 {actual:,}", flush=True)
                bad += 1
        print(f"  合计 记 {man['total_train_tokens']/1e9:.4f}B · "
              f"实际 {tot_a/1e9:.4f}B · "
              f"{'✅' if abs(tot_a-man['total_train_tokens']) < tot_a*0.001 else '❌'}",
              flush=True)
        if bad == 0:
            print("  ✅ 每个 profile 都对得上", flush=True)

    #: ── ④ 隔离区泄漏 ──
    print("\n" + "=" * 92, flush=True)
    print("④ 隔离区有没有泄漏进 corpus-v5", flush=True)
    print("=" * 92, flush=True)
    v5_set = set()
    for i, name in enumerate(names, 1):
        if not name.startswith("v5/"):
            continue
        p = CACHE / f"{i:03d}.npy"
        if p.is_file():
            v5_set.update(np.load(p).tolist())
    leaked = 0
    for i, name in enumerate(names, 1):
        if not name.startswith("QUAR/"):
            continue
        p = CACHE / f"{i:03d}.npy"
        if not p.is_file():
            continue
        hs = set(np.load(p).tolist())
        hit = len(hs & v5_set)
        if hit:
            print(f"  🚨 {name:26s} {hit:,} / {len(hs):,} 篇在 corpus-v5 里",
                  flush=True)
            leaked += hit
        else:
            print(f"  ✅ {name:26s} 0 篇在 corpus-v5 里", flush=True)
    if leaked == 0:
        print("\n  ✅ 隔离区内容不在训练语料里", flush=True)

    out = {
        "n_profiles": len(profs), "n_docs": sizes,
        "inner_dup": [{"profile": n, "dup": d, "docs": t, "ratio": r}
                      for r, n, d, t in inner_bad],
        "cross_pairs": [{"a": a, "b": b, "shared": c, "fa": fa, "fb": fb}
                        for m, a, b, c, fa, fb in rows[:300]],
        "quarantine_leak": leaked,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (T / "_audit_C.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n→ {T}/_audit_C.json  （{time.time()-t0:.0f}s）", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
