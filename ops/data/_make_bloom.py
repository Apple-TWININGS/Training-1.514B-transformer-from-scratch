# -*- coding: utf-8 -*-
"""把 19.6M 条段指纹压成布隆过滤器（33.5 MB），供内存仅 2GB 的 019 容器去重。

m = 2^28 bit（33.5 MB），k = 4 → 误判率约 1e-4（1 万段最多错删 1 段）。
"""
import numpy as np

REF = "<HOME>/_ref_paras.bin"
OUT = "<HOME>/_ref_bloom.npy"
M_BITS = 1 << 28
K = 4
SALTS = np.array([0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F,
                  0x165667B19E3779F9, 0x85EBCA77C2B2AE63], dtype=np.uint64)


def main():
    ref = np.fromfile(REF, dtype=np.uint64)
    print(f"指纹 {len(ref):,} → 布隆 {M_BITS/8/2**20:.1f} MB, k={K}", flush=True)
    bloom = np.zeros(M_BITS // 8, dtype=np.uint8)
    idx = ref.copy()
    for i in range(K):
        h = (idx * SALTS[i]) ^ (idx >> np.uint64(33 + i * 7))
        pos = ((h >> np.uint64(6)).astype(np.int64)) % M_BITS
        byte = pos >> 3
        bit = (pos & 7).astype(np.uint8)
        np.bitwise_or.at(bloom, byte, np.uint8(1) << bit)
        print(f"  probe {i} done", flush=True)
    np.save(OUT, bloom)
    print(f"写出 {OUT} · {bloom.nbytes/2**20:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
