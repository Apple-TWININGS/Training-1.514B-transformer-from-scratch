# -*- coding: utf-8 -*-
"""36B 启动前的全部准备（不启动训练！）2026-11-15 03:05

1. 预取：块 8M → 16M、深度 8 → 16
2. dl_wiki_zh：扫 EOS 重建 offsets.json（mode=global）
3. 配额：把 dl_wiki_zh 0.5B 挂回去（从 wiki 里扣，总量仍 36B）
"""
from __future__ import annotations

import json
import pathlib
import shutil

import numpy as np

BS = pathlib.Path("/root/repo/ops/corpus/_block_sampler.py")
TR = pathlib.Path("/root/repo/ops/train/_train_1b_v2.py")
CORPUS = pathlib.Path("/root/autodl-tmp/corpus-v21/dl_wiki_zh")
MASKS = pathlib.Path("/root/v21/masks/dl_wiki_zh")
QUOTA = pathlib.Path("/root/v21/v21_quota_ACTIVE.json")


def patch_prefetch() -> None:
    s = BS.read_text(encoding="utf-8")
    if "readahead_tokens: int = 16_000_000" not in s:
        s = s.replace("readahead_tokens: int = 8_000_000",
                      "readahead_tokens: int = 16_000_000")
        shutil.copy2(BS, BS.with_name(BS.name + ".bak-16M"))
        BS.write_text(s, encoding="utf-8")
        print("✅ 块大小 8M → 16M")
    else:
        print("块大小已是 16M")

    t = TR.read_text(encoding="utf-8")
    if 'PREFETCH_DEPTH", 16' not in t:
        t = t.replace('PREFETCH_DEPTH", 8', 'PREFETCH_DEPTH", 16')
        shutil.copy2(TR, TR.with_name(TR.name + ".bak-16depth"))
        TR.write_text(t, encoding="utf-8")
        print("✅ 预取深度 8 → 16")
    else:
        print("预取深度已是 16")


def build_offsets() -> int:
    shards = sorted(CORPUS.glob("*.bin"))
    if not shards:
        print("❌ dl_wiki_zh 没有 bin")
        return -1
    mask_p = None
    for name in ("keep.npy", "dedup_keep.npy"):
        p = MASKS / name
        if p.is_file():
            mask_p = p
            break
    mask_len = int(np.load(mask_p, mmap_mode="r").shape[0]) if mask_p else -1
    print(f"dl_wiki_zh：{len(shards)} 片 · mask {mask_p.name if mask_p else '无'} · 篇数 {mask_len}")

    out, off = {}, 0
    total_docs = 0
    for sp in shards:
        a = np.memmap(sp, dtype=np.uint16, mode="r")
        ends = np.flatnonzero(a == 1)
        starts = np.concatenate(([0], ends[:-1] + 1))
        lengths = ends - starts
        n = int((lengths >= 64).sum())
        out[sp.name] = {"docs": n, "offset": off}
        off += n
        total_docs += n
        print(f"  {sp.name}: {n:,} 篇 · offset {out[sp.name]['offset']:,}")
        del a

    MASKS.mkdir(parents=True, exist_ok=True)
    payload = {"mode": "global", "shards": out, "total_docs": total_docs,
               "note": "2026-11-15 由 EOS 位置重建"}
    (MASKS / "offsets.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    print(f"✅ offsets.json 已写 · 合计 {total_docs:,} 篇")
    if mask_len >= 0 and mask_len != total_docs:
        print(f"⚠️ 与 mask 篇数不一致（mask {mask_len:,} vs 扫描 {total_docs:,}）"
              " → 采样器会回退，但不影响训练")
    return total_docs


def restore_quota() -> None:
    q = json.loads(QUOTA.read_text(encoding="utf-8"))
    b = q["by_bucket"]
    if "dl_wiki_zh" in b:
        print("配额里已有 dl_wiki_zh，跳过")
        return
    take = 500_000_000
    if b.get("wiki", 0) < take:
        print("❌ wiki 不够扣")
        return
    b["wiki"] -= take
    b["dl_wiki_zh"] = take
    shutil.copy2(QUOTA, QUOTA.with_name("v21_quota_ACTIVE.json.bak-before-restore-dlwiki"))
    QUOTA.write_text(json.dumps(q, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"✅ dl_wiki_zh 挂回 {take/1e9:.2f}B · wiki {b['wiki']/1e9:.2f}B · "
          f"总 {sum(b.values())/1e9:.3f}B")


if __name__ == "__main__":
    patch_prefetch()
    build_offsets()
    restore_quota()
