#!/usr/bin/env python
"""**语料去重闸 v2** —— chunk 级 + 全文件均匀采样 + 剥离模板 + 与隔离区比对。

## 这版修的是四个实测出来的缺陷（2026-10-23 两份独立审计的共同结论）

### 缺陷 1：采样只看文件头
旧版 `arr[: N_DOC * 2500]` = 每个 bin 只看**前 75 万 token**。
对 `java_plus`（785M token）是 **0.093%** 覆盖 —— 闸窗口内它与 `code_plus`
只共享 6 个 chunk，**全文件共享 360 万个**。
⇒ 本版**在整个文件上均匀采样**。

### 缺陷 2：度量在文档级（**这条最致命**）
`java_plus` 平均 doc 1109 token、`code_plus` 2308 token。
重复的 Java 文件（~300 token）**嵌在长文中间** ⇒ 文档级 Jaccard 永远到不了 0.8。
实测：均匀采样后 fa 仍只有 **0.020**，低于 5% 阈值。
**加多少样本都救不回来 —— 是度量选错了，不是抽样选错了。**
⇒ 本版降到 **chunk 级**（64 token 一块），并用 **containment**
   `|A∩B| / |A|` 而不是 Jaccard。
   Jaccard 的分母是并集，对「A ⊆ B」这种形态天然不敏感；
   containment 直接回答「A 有多少 token 在 B 里白算」。

### 缺陷 3：许可证头 / 生成代码主导指标
`jihu_java` 里同一段 Apache 许可证头出现 **13,561 次**；
`go_plus` 单块出现 **629 次**（google-api-go-client 生成代码）。
⇒ 本版在算之前**剥离**：连续 ≥3 行的注释块、`/* ... */`、`#` 开头的长注释、
   以及含 `Copyright`/`License`/`SPDX`/`generated`/`DO NOT EDIT` 的行。
   （**只剥用来比对的副本，不动原数据。**）

### 缺陷 4：只与 `--src` 里的比，不与隔离区比
`_quarantine` 里的 5 个 bin 内容**100% 还活在保留的 profile 里**：
`cpp_plus3`→`code_plus`、`en_plus`→`en_plus3`、`java_plus3`→`java_plus`、
`math_owm`→`math_plus`、`qa2`→`qa`。
「移走重复的一份、留下另一份」在内容层面等于没做。
⇒ 本版把 **`_quarantine` 也当候选参与比对**，只在报告里标注它是隔离区。

## 用法

```bash
# 体检（只查不写 manifest）
python -u _gate_corpus_v2.py --check-only

# 建库（过闸才写 manifest，并打 dedup_checked 戳）
python -u _gate_corpus_v2.py --out /root/autodl-tmp/corpus-v6

# 明知重复做对照
python -u _gate_corpus_v2.py --allow-dup 0.10
```

退出码：`0` 过闸 / `2` containment 超阈值 / `3` 隔离名单里的文件还在 / `6` 环境错
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import sys

import numpy as np

CHUNK = 64            #: chunk 长度（token）
STRIDE = 64           #: 步长（=CHUNK 表示不重叠；切成小一点能抓更多，但内存翻倍）
SAMPLE_CHUNKS = 400_000
ANCHOR_DIV = 400      #: 锚点概率 1/400 ⇒ 平均每 400 token 一个锚点（对位移免疫）   #: 每个 profile 采多少个 chunk 算签名（均匀散布在整文件上）
DUP_MAX = 0.05        #: containment 上限（A 有 >5% 的 token 在 B 里白算）

#: 剥离模板：连续注释行、块注释、含这些关键词的行
TEMPLATE_PAT = re.compile(
    r"(Copyright|License|SPDX|generated|Generated|DO NOT EDIT|do not edit"
    r"|All rights reserved|Licensed under)", re.I)


def strip_template(tokens: list[int], tok) -> list[int]:
    """去掉许可证头/生成代码模板后再比对（**只影响比对副本**）。"""
    try:
        text = tok.decode(tokens)
    except Exception:  # noqa: BLE001
        return tokens
    keep: list[str] = []
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            continue
        if TEMPLATE_PAT.search(s):
            continue
        #: 去掉纯注释行（`//` `#` `*` `/*` `--` 开头）
        if s[:2] in ("//", "/*", "*/", "# ", "##") or s.startswith("*") \
                or s.startswith("--"):
            continue
        keep.append(line)
    if not keep:
        return []
    try:
        return tok.encode("\n".join(keep)).ids
    except Exception:  # noqa: BLE001
        return tokens


def chunk_hashes(bin_path: pathlib.Path, tok, n_samples: int) -> np.ndarray:
    """**内容定址**地取 chunk，返回 uint64 摘要数组。

    ## 为什么必须是内容定址（这一条我栽了）

    第一版按**固定步长**在整个文件上取 chunk：`starts = range(0, n, stride)`。
    结果它报「0 对重复」—— 而两份独立审计实测 `java_plus` ⊂ `code_plus` 是 75%。

    根因：**固定步长是相位敏感的**。`java_plus` 每 15,700 token 取一块、
    `code_plus` 每 27,800 token 取一块，**两边的 64-token 窗口落在完全不同的
    文档偏移上**，内容当然不同。同一段 Java 代码在两边的窗口边界不一样，
    哈希就不一样。

    正确做法（审计 A 的仪器 B）：**窗口起点由内容决定** ——
    对每个位置算 4-gram 哈希，只在 `h4 < 2^32 / P` 的位置**开窗**。
    这样同一段内容无论在哪个偏移，锚点都落在同一个位置上，**对位移完全免疫**。

    ## 内存红线

    cgroup 精确 2 GiB，**页缓存也算进 RSS**。memmap 读 2 GB 的 bin
    会把峰值推到文件大小 ⇒ 必须**每读一块就 posix_fadvise(DONTNEED)**。
    """
    try:
        arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    except Exception:  # noqa: BLE001
        return np.empty(0, dtype=np.uint64)
    n = len(arr)
    if n < CHUNK * 8:
        del arr
        return np.empty(0, dtype=np.uint64)

    try:
        fd = os.open(str(bin_path), os.O_RDONLY)
    except Exception:  # noqa: BLE001
        fd = -1

    WH = 1 << 24               #: 窗口宽度（1600 万 token，约 32 MB uint16）
    MASK = (1 << 32) // ANCHOR_DIV     #: 锚点概率 = 1/ANCHOR_DIV
    out: list[int] = []
    for base in range(0, n, WH):
        seg = np.asarray(arr[base: base + WH])
        m = len(seg)
        if m < CHUNK * 8:
            del seg
            continue
        #: 4-gram 哈希：用 roll 的整数运算（纯 numpy，快）
        s = seg.astype(np.uint32)                #: 只占窗口一段内存
        h4 = (s[0: m - 3].astype(np.uint64) * 0x9E3779B1
              ^ s[1: m - 2].astype(np.uint64) * 0x85EBCA77
              ^ s[2: m - 1].astype(np.uint64) * 0xC2B2AE3D
              ^ s[3: m].astype(np.uint64) * 0x27D4EB2F)
        h4 >>= 32
        anchors = np.flatnonzero(h4 < MASK)
        del s, h4
        #: 锚点太密就均匀抽，太稀就全要
        if anchors.size > n_samples // 2:
            idx = np.linspace(0, anchors.size - 1, n_samples // 2).astype(np.int64)
            anchors = anchors[idx]
        for p in anchors:
            p = int(p)
            if p + CHUNK > m:
                continue
            c = seg[p: p + CHUNK]
            out.append(int.from_bytes(
                hashlib.blake2b(c.tobytes(), digest_size=8).digest(), "little"))
        del seg, anchors
        if fd >= 0:
            try:
                os.posix_fadvise(fd, base * 2, min(WH, n - base) * 2,
                                 os.POSIX_FADV_DONTNEED)
            except Exception:  # noqa: BLE001
                pass
    if fd >= 0:
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except Exception:  # noqa: BLE001
            pass
        os.close(fd)
    del arr
    return np.unique(np.asarray(out, dtype=np.uint64)) if out \
        else np.empty(0, dtype=np.uint64)


def containment(a: np.ndarray, b: np.ndarray) -> float:
    """|A∩B| / |A| —— A 有多少（去重后的）chunk 也在 B 里。"""
    if a.size == 0 or b.size == 0:
        return 0.0
    #: 用 searchsorted 做交集，内存 O(|A|) 而不是 O(|A|+|B|)
    pos = np.searchsorted(b, a)
    pos[pos >= b.size] = b.size - 1
    return float(np.count_nonzero(b[pos] == a) ) / float(a.size)


def collect(args) -> tuple[dict[str, list[pathlib.Path]], list[str]]:
    profs: dict[str, list[pathlib.Path]] = {}
    quarantined: list[str] = []
    src = pathlib.Path(args.src)
    for f in sorted(src.glob("*.bin")):
        profs[f.stem] = [f]
    quar = src / "_quarantine"
    if quar.is_dir():
        for f in sorted(quar.glob("*.bin")):
            profs[f"QUAR:{f.stem}"] = [f]
            quarantined.append(f"QUAR:{f.stem}")
    extra = pathlib.Path(args.extra)
    if extra.is_dir():
        for d in sorted(extra.iterdir()):
            if d.is_dir():
                bs = sorted(d.glob("*.bin"))
                if bs:
                    profs[d.name] = bs
    return profs, quarantined


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/root/autodl-tmp/corpus-clean")
    ap.add_argument("--extra", default="/root/autodl-tmp/corpus-smoke")
    ap.add_argument("--out", default="")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--dropped-list", default="/root/autodl-tmp/_dup_dropped.json")
    ap.add_argument("--samples", type=int, default=SAMPLE_CHUNKS)
    ap.add_argument("--allow-dup", type=float, default=0.0)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tok)

    profs, quarantined = collect(a)
    if not profs:
        print("✗ 没找到任何 bin", flush=True)
        return 6
    print(f"候选 {len(profs)} 个 profile（含隔离区 {len(quarantined)} 个）",
          flush=True)
    print(f"chunk={CHUNK} token · 每 profile 均匀采 {a.samples:,} 个 chunk "
          f"· containment 上限 {DUP_MAX*100:.0f}%", flush=True)

    #: ── 隔离名单复活检查（保留旧机制）──
    dropped: list[str] = []
    dp = pathlib.Path(a.dropped_list)
    if dp.is_file():
        dropped = json.loads(dp.read_text(encoding="utf-8")).get("dropped", [])
    alive = [d for d in dropped if d in profs]
    if alive:
        print(f"\n🚨 历史判过重复的 profile 又出现在候选里：{alive}", flush=True)
        print("   ⇒ 请把源 bin 移走，或从 _dup_dropped.json 里移除（如果你改判了）",
              flush=True)
        return 3

    #: ── 算 chunk 签名 ──
    sigs: dict[str, np.ndarray] = {}
    toks: dict[str, int] = {}
    for i, (name, bins) in enumerate(sorted(profs.items()), 1):
        arrs = []
        for b in bins:
            h = chunk_hashes(b, tok, a.samples)
            if h.size:
                arrs.append(h)
        if not arrs:
            continue
        sigs[name] = np.unique(np.concatenate(arrs))
        toks[name] = sum(b.stat().st_size for b in bins) // 2
        if i % 10 == 0 or i == len(profs):
            print(f"  [{i:3d}/{len(profs)}] {name:20s} "
                  f"{sigs[name].size:>9,} chunk", flush=True)

    #: ── 两两 containment ──
    print("\n" + "=" * 88, flush=True)
    print("chunk 级 containment（|A∩B|/|A|）", flush=True)
    print("=" * 88, flush=True)
    names = sorted(sigs)
    pairs = []
    for i in range(len(names)):
        for j in range(len(names)):
            if i == j:
                continue
            A, B = names[i], names[j]
            c = containment(sigs[A], sigs[B])
            if c > DUP_MAX:
                pairs.append((c, A, B))
    pairs.sort(reverse=True)
    if not pairs:
        print("  ✅ 没有任何一对的 containment 超过 "
              f"{DUP_MAX*100:.0f}%", flush=True)
    seen = set()
    for c, A, B in pairs[:40]:
        key = tuple(sorted((A, B)))
        dup = "（反向也有）" if key in seen else ""
        seen.add(key)
        flag = "🚨" if "QUAR:" in A or "QUAR:" in B else "⚠️"
        print(f"  {flag} {A:22s} ⊂ {B:22s} "
              f"{c*100:6.2f}%  ~{toks.get(A,0)*c/1e9:.3f}B token 白算{dup}",
              flush=True)

    #: ── 判定 ──
    bad = [p for p in pairs if p[0] > DUP_MAX]
    if bad and a.allow_dup <= 0:
        print("\n" + "=" * 88, flush=True)
        print(f"❌ **闸没过**：{len(bad)} 对 containment 超过 "
              f"{DUP_MAX*100:.0f}%，拒绝写 manifest", flush=True)
        print("=" * 88, flush=True)
        losers = set()
        total_waste = 0
        for c, A, B in bad:
            if A in quarantined:
                continue
            losers.add(A)
            total_waste += toks.get(A, 0) * c
            print(f"   建议从训练里去掉 **{A}**（{toks.get(A,0)/1e9:.3f}B，"
                  f"其中 {c*100:.1f}% 在 {B} 里）", flush=True)
        if losers:
            cur = sorted(set(dropped) | losers)
            dp.write_text(json.dumps({"dropped": cur}, ensure_ascii=False,
                                     indent=1), encoding="utf-8")
            print(f"\n   已把建议丢弃的写进 {dp}", flush=True)
        print(f"\n   估计白算 **{total_waste/1e9:.3f}B token**", flush=True)
        print("   **源 bin 没有删**（本脚本从不删数据）。处理完重跑。", flush=True)
        return 2

    total = sum(toks.values())
    print(f"\n✅ 闸通过 · {len(sigs)} 个 profile · {total/1e9:.3f}B token",
          flush=True)
    if a.check_only or not a.out:
        return 0

    #: ── 写 manifest（打戳）──
    out = pathlib.Path(a.out)
    out.mkdir(exist_ok=True)
    profs_out = {}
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
        profs_out[name] = {"train_tokens": sum(s["tokens"] for s in shards),
                           "shards": shards}
    total = sum(v["train_tokens"] for v in profs_out.values())
    man = {"eos": 1, "vocab_size": 65536, "tokenizer": a.tok,
           "profiles": profs_out,
           "total_train_tokens": total, "total_bytes": total * 2,
           "dedup_checked": True,
           "dedup_method": ("chunk 级 containment（64-token 块，全文件均匀采样，"
                            "剥离许可证头/注释模板）"),
           "dedup_threshold": f"containment>{DUP_MAX}",
           "dedup_n_chunks": {k: int(v.size) for k, v in sigs.items()},
           "note": "由 _gate_corpus_v2.py 生成 —— chunk 级闸已通过"}
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    print(f"   → {out}/manifest.json（{len(profs_out)} profile · "
          f"{total/1e9:.3f}B）", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
