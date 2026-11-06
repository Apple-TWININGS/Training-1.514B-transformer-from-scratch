# -*- coding: utf-8 -*-
"""查一个可能的系统性 bug：多分片 profile 的掩码是不是被「同一段前缀」错误地套到每个分片。

`_masked_sampler._index_of()`：
    mask = _load_mask(profile)              # 整个 profile 只有一份
    starts, lengths = starts[mask[:len(starts)]], lengths[mask[:len(starts)]]
每个分片都用 mask 的**开头 n 项** -> 分片之间其实共用同一段前缀。

判定依据：
  len(mask) ≈ 所有分片的篇数之和  -> 这是「全局掩码」，正确用法是按分片偏移切片
  len(mask) ≈ 单个分片的篇数      -> 说明它本来就只对应一个分片
"""
import pathlib

import numpy as np

MASKS = pathlib.Path("/root/v21/masks")
PROFILES = ["novel", "books_zh", "code_sc", "qa_v2"]
NEW = pathlib.Path("/root/autodl-tmp/corpus-v21")
V20 = pathlib.Path("/root/autodl-tmp/corpus-v20")


def shards_of(prof):
    for root in (NEW, V20):
        d = root / prof
        if d.is_dir():
            ss = [b for b in sorted(d.glob("*.bin")) if b.stat().st_size > 1 << 20]
            if ss:
                return ss
    return []


def docs_of(sh):
    data = np.memmap(sh, dtype=np.uint16, mode="r")
    ends = np.flatnonzero(data == 1)
    starts = np.concatenate(([0], ends[:-1] + 1))
    lengths = ends - starts
    ok = lengths >= 64
    del data
    return lengths[ok]


for prof in PROFILES:
    ss = shards_of(prof)
    if not ss:
        print("### %-10s 找不到分片" % prof)
        continue
    print("\n" + "=" * 74)
    print("### %s · %d 个分片" % (prof, len(ss)))

    per = []
    for sh in ss:
        ln = docs_of(sh)
        per.append((sh.name, len(ln), int(ln.sum())))

    tot_docs = sum(n for _, n, _ in per)
    tot_tok = sum(t for _, _, t in per)
    print("  %-28s %10s %14s" % ("分片", "篇数", "token"))
    for nm, n, t in per[:12]:
        print("  %-28s %10d %14d" % (nm[:28], n, t))
    if len(per) > 12:
        print("  ... 另 %d 片" % (len(per) - 12))
    print("  合计：篇数 %d · token %d（%.1fM）" % (tot_docs, tot_tok, tot_tok / 1e6))
    print("  单分片最大篇数 = %d" % max(n for _, n, _ in per))

    d = MASKS / prof
    if not d.is_dir():
        print("  [warn] 没有掩码目录")
        continue
    for f in sorted(d.glob("*.npy")):
        m = np.asarray(np.load(f, mmap_mode="r"), dtype=bool)
        print("  掩码 %-16s len=%d (%.2fM) · mean=%.4f · True=%d"
              % (f.name, len(m), len(m) / 1e6, m.mean(), int(m.sum())))
        print("     len/合计篇数 = %.3f · len/最大单分片 = %.3f"
              % (len(m) / tot_docs, len(m) / max(n for _, n, _ in per)))

    #: 两种切片方式的效果对比（只用 dedup_keep）
    f = d / "dedup_keep.npy"
    if not f.is_file():
        continue
    m = np.asarray(np.load(f, mmap_mode="r"), dtype=bool)

    keep_tok_prefix = keep_docs_prefix = 0
    keep_tok_offset = keep_docs_offset = 0
    off = 0
    applied_prefix = applied_offset = 0
    for (nm, n, t), sh in zip(per, ss):
        ln = docs_of(sh)
        if len(m) >= n:                                  #: 现在的做法：每片都用前缀
            k = ln[m[:n]]
            keep_tok_prefix += int(k.sum())
            keep_docs_prefix += int(m[:n].sum())
            applied_prefix += 1
        else:
            k = ln
            keep_tok_prefix += int(k.sum())
            keep_docs_prefix += n
        if off + n <= len(m):                            #: 正确做法：按全局偏移切片
            k2 = ln[m[off:off + n]]
            keep_tok_offset += int(k2.sum())
            keep_docs_offset += int(m[off:off + n].sum())
        else:
            keep_tok_offset += int(ln.sum())
            keep_docs_offset += n
        off += n

    print("\n  ── 两种掩码切片的效果 ──")
    print("  无掩码              %10.1fM token" % (tot_tok / 1e6))
    print("  现在（每片用前缀）   %10.1fM token  (%.1f%%，%d/%d 片真的套上了掩码)"
          % (keep_tok_prefix / 1e6, 100 * keep_tok_prefix / tot_tok,
             applied_prefix, len(per)))
    print("  按全局偏移切片       %10.1fM token  (%.1f%%)"
          % (keep_tok_offset / 1e6, 100 * keep_tok_offset / tot_tok))
    print("  ⇒ 差异 %.1fM token（%.2f 倍）"
          % ((keep_tok_offset - keep_tok_prefix) / 1e6,
             keep_tok_offset / max(1, keep_tok_prefix)))
