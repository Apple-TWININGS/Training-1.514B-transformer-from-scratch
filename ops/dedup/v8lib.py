"""v8lib —— 16-gram 内容定址指纹 / 分块流式读 bin / 文档扫描。

设计约束（今晚踩过的坑，逐条对应）：
  * cgroup 精确 2 GiB，memmap 页缓存算 RSS -> 一律 open().read(CH) 分块，绝不 memmap。
  * 绝不 np.asarray(arr, dtype=np.int64)：token 全程保持 uint16。
  * 绝不用 set[int] 装哈希 -> 只存 sorted uint64 数组 + np.searchsorted。
  * 哈希抽样判据必须是**内容的函数**（先 (prehash & (S-1)) == 0，再算全量 XXH64），
    不能是位置的函数：位置步长（含"全局不重叠 16 步长"）会让同一段内容在别的文件里
    因相位不同而完全失配 —— 见 `_v8_selftest.py` 的 shift-invariance 对照（intersection 0）。

两级哈希
--------
  1) 预筛：只用窗口前两个 token 组一个 uint32 词，乘+异或移位后取低 log2(S) 位，
     内容定址、与位置无关。成本约 6 个 uint32 向量运算。
  2) 被选中的窗口：gather 成 (k,16) 的**连续** uint16 行 -> 一次 view 成 (k,4) uint64
     -> 真 XXH64(32 字节, seed=0) 的 4 路 lane + mergeRound + avalanche。
     已用 python `xxhash` 逐窗口验证 0 mismatch。
"""
from __future__ import annotations

import os
import numpy as np

K = 16
MASK64 = (1 << 64) - 1
P1 = np.uint64(11400714785074694791)
P2 = np.uint64(14029467366897019727)
P3 = np.uint64(1609587929392839161)
P4 = np.uint64(9650029242287828579)
P5 = np.uint64(2870177450012600261)

_V1 = np.uint64((0 + 11400714785074694791 + 14029467366897019727) & MASK64)
_V2 = np.uint64(14029467366897019727)
_V3 = np.uint64(0)
_V4 = np.uint64((-11400714785074694791) & MASK64)

# 预筛常数（奇数、32 位内）
_C32 = np.uint32(2654435761)
_AR16 = np.arange(K, dtype=np.intp)

TOK = 1 << 20
WIN = 1 << 21
BLK = 1 << 23          # 单块窗口数上限（预筛阶段）


def _rotl(x, r):
    return (x << np.uint64(r)) | (x >> np.uint64(64 - r))


def _xh_from_words(W0, W1, W2, W3):
    """对已打包好的 4 个字做 XXH64(seed=0, len=32)。"""
    acc = []
    for init, w in ((_V1, W0), (_V2, W1), (_V3, W2), (_V4, W3)):
        x = w * P2
        x += init
        x = _rotl(x, 31)
        x *= P1
        acc.append(x)
    h = _rotl(acc[0], 1)
    h += _rotl(acc[1], 7)
    h += _rotl(acc[2], 12)
    h += _rotl(acc[3], 18)
    for v in acc:
        r = v * P2
        r = _rotl(r, 31)
        r *= P1
        h ^= r
        h *= P1
        h += P4
    h += np.uint64(32)
    h ^= h >> np.uint64(33)
    h *= P2
    h ^= h >> np.uint64(29)
    h *= P3
    h ^= h >> np.uint64(32)
    return h


def _words_of(a, m):
    """a 长度 m+15，返回 4 个 uint64 字（每个窗口 8 字节，little-endian）。"""
    u = a.astype(np.uint64)          # 一次 cast，后面全靠切片
    out = []
    for j in range(4):
        o = 4 * j
        w = u[o:o + m].copy()
        sh = np.uint64(16)
        for k in range(1, 4):
            w |= u[o + k:o + k + m] << sh
            sh = np.uint64(int(sh) + 16)
        out.append(w)
    return out


def _xh64_block(a, m):
    W0, W1, W2, W3 = _words_of(a, m)
    return _xh_from_words(W0, W1, W2, W3)


def xh64(a):
    """uint16 数组 -> **所有** step-1 16-gram 的 XXH64（精确，无抽样）。长度 len(a)-15。"""
    n = len(a) - K + 1
    if n <= 0:
        return np.empty(0, np.uint64)
    out = np.empty(n, np.uint64)
    i = 0
    while i < n:
        m = WIN if n - i > WIN else n - i
        out[i:i + m] = _xh64_block(a[i:i + m + 15], m)
        i += m
    return out


def _pre32(a, m):
    """内容定址预筛：窗口前 2 个 token。"""
    u = a[:m + 1].astype(np.uint32)
    p = u[:m] | (u[1:m + 1] << np.uint32(16))
    p *= _C32
    p ^= p >> np.uint32(15)
    return p


def xh64_sampled(a, smask):
    """uint16 数组 -> 抽样后的 (hashes, n_windows)。选择判据 = 内容定址。

    smask 必须是 2^k-1（S=2^k 抽样）；smask=0 时退化为全部窗口。
    """
    n = len(a) - K + 1
    if n <= 0:
        return np.empty(0, np.uint64), 0
    if smask == 0:
        return xh64(a), n
    out = []
    i = 0
    while i < n:
        m = BLK if n - i > BLK else n - i
        w = a[i:i + m + 15]
        p = _pre32(w, m)
        sel = np.flatnonzero((p & np.uint32(smask)) == 0)
        del p
        if sel.size:
            rows = w[sel[:, None] + _AR16]          # (k,16) uint16 连续
            u = rows.view(np.uint64)                # (k,4)
            out.append(_xh_from_words(u[:, 0].copy(), u[:, 1].copy(),
                                      u[:, 2].copy(), u[:, 3].copy()))
            del rows, u
        i += m
    if not out:
        return np.empty(0, np.uint64), n
    return np.concatenate(out), n


def xh64_sampled_pos(a, smask):
    """同 xh64_sampled，但同时返回被选中窗口的起始位置（块内相对位置）。"""
    n = len(a) - K + 1
    if n <= 0 or smask == 0:
        raise ValueError("needs smask>0 and n>0")
    out_h = []
    out_p = []
    i = 0
    while i < n:
        m = BLK if n - i > BLK else n - i
        w = a[i:i + m + 15]
        p = _pre32(w, m)
        sel = np.flatnonzero((p & np.uint32(smask)) == 0)
        del p
        if sel.size:
            rows = w[sel[:, None] + _AR16]
            u = rows.view(np.uint64)
            out_h.append(_xh_from_words(u[:, 0].copy(), u[:, 1].copy(),
                                        u[:, 2].copy(), u[:, 3].copy()))
            out_p.append(sel + i)
            del rows, u
        i += m
    if not out_h:
        return np.empty(0, np.uint64), np.empty(0, np.int64)
    return np.concatenate(out_h), np.concatenate(out_p)


def xh64_stream2(path, smask, cb, chunk_tokens=1 << 23):
    """流式抽样哈希 + 绝对窗口位置。cb(hashes, positions, n_windows, idx)。"""
    carry = np.empty(0, np.uint16)
    base = 0
    nwin = 0
    idx = 0
    with open(path, "rb", buffering=0) as f:
        while True:
            raw = f.read(chunk_tokens * 2)
            if not raw:
                break
            a = np.frombuffer(raw, dtype=np.uint16)
            if carry.size:
                a = np.concatenate([carry, a])
            tot = len(a) - K + 1
            if tot <= 0:
                carry = a.copy()
                continue
            h, pos = xh64_sampled_pos(a, smask)
            cb(h, pos + base, tot, idx)
            nwin += tot
            base += tot
            carry = a[tot:].copy()
            idx += 1
    return nwin


def xh64_stream(path, smask, cb, chunk_tokens=1 << 23):
    """流式：对 path 的所有 step-1 16-gram 抽样计算 XXH64，每块调用
    cb(hashes_kept, n_windows_in_chunk, chunk_index)。返回 (n_windows, n_kept)。"""
    carry = np.empty(0, np.uint16)
    nwin = 0
    nkept = 0
    idx = 0
    with open(path, "rb", buffering=0) as f:
        while True:
            raw = f.read(chunk_tokens * 2)
            if not raw:
                break
            a = np.frombuffer(raw, dtype=np.uint16)
            if carry.size:
                a = np.concatenate([carry, a])
            tot = len(a) - K + 1
            if tot <= 0:
                carry = a.copy()
                continue
            keep, n_chunk_windows = xh64_sampled(a, smask)
            assert n_chunk_windows == tot, (n_chunk_windows, tot)
            nwin += tot
            nkept += len(keep)
            if len(keep):
                cb(keep, tot, idx)
            idx += 1
            carry = a[tot:].copy()
    return nwin, nkept


def scan_docs(path, eos=1, chunk_tokens=TOK):
    """逐块统计文档结构：tokens / eos / 空文档 / 最长文档 / 尾残 token。"""
    total = 0
    neos = 0
    empty = 0
    maxlen = 0
    cur = 0
    prev_eos = False
    first = True
    with open(path, "rb", buffering=0) as f:
        while True:
            raw = f.read(chunk_tokens * 2)
            if not raw:
                break
            a = np.frombuffer(raw, dtype=np.uint16)
            total += len(a)
            pos = np.flatnonzero(a == eos)
            if len(pos):
                neos += len(pos)
                if not first and prev_eos and pos[0] == 0:
                    empty += 1
                empty += int(np.count_nonzero(np.diff(pos) == 1))
                bounds = np.empty(len(pos) + 2, np.int64)
                bounds[0] = -1
                bounds[1:-1] = pos
                bounds[-1] = len(a)
                seg = np.diff(bounds) - 1
                m = int(seg.max())
                if m > maxlen:
                    maxlen = m
                cur = int(seg[-1])
                prev_eos = bool(pos[-1] == len(a) - 1)
            else:
                cur += len(a)
                if cur > maxlen:
                    maxlen = cur
                prev_eos = False
            first = False
    return dict(tokens=total, eos=neos, empty_docs=empty,
                max_doc=maxlen, tail_residual=cur)


def cont(a, b):
    """containment(a->b)，a/b 均为 sorted unique uint64。"""
    if a.size == 0 or b.size == 0:
        return 0.0
    pos = np.searchsorted(b, a)
    ok = pos < b.size
    hit = 0
    if ok.any():
        hit = int(np.count_nonzero(b[pos[ok]] == a[ok]))
    return hit / a.size


def cont_mult(a_sorted, b):
    if a_sorted.size == 0 or b.size == 0:
        return 0.0
    pos = np.searchsorted(b, a_sorted)
    ok = pos < b.size
    hit = np.zeros(a_sorted.size, bool)
    hit[ok] = b[pos[ok]] == a_sorted[ok]
    return float(np.count_nonzero(hit)) / a_sorted.size


def uniq(a):
    if a.size == 0:
        return a
    a = np.sort(a)
    m = np.empty(a.size, bool)
    m[0] = True
    np.not_equal(a[1:], a[:-1], out=m[1:])
    return a[m]


# ---------------------------------------------------------------- 基数分桶集合
# 为什么不用裸 np.searchsorted：查询 1M 条哈希到 80M 条的排序数组里，是 1M×24 次
# 随机访存（每次 cache miss ~80 ns）-> 每块 2 秒。按哈希最高 BITS 位分桶后，
# 每桶内的目标切片只有几千条（内存里放得下），批次查询变成局部二分 -> 快一个量级。
class RadixSet:
    def __init__(self, arr, bits=11):
        self.a = arr
        self.bits = bits
        self.shift = np.uint64(64 - bits)
        if arr.size:
            b = (arr >> self.shift).astype(np.int32)
            self.offs = np.searchsorted(b, np.arange((1 << bits) + 1))
            del b
        else:
            self.offs = np.zeros((1 << bits) + 1, np.int64)

    def member(self, h):
        out = np.zeros(h.size, bool)
        if h.size == 0 or self.a.size == 0:
            return out
        b = (h >> self.shift).astype(np.int32)
        order = np.argsort(b, kind="stable")
        bs = b[order]
        lo = np.searchsorted(bs, np.arange((1 << self.bits) + 1))
        a = self.a
        for k in range(1 << self.bits):
            q0 = lo[k]
            q1 = lo[k + 1]
            if q1 <= q0:
                continue
            t0 = self.offs[k]
            t1 = self.offs[k + 1]
            if t1 <= t0:
                continue
            sub = h[order[q0:q1]]
            tgt = a[t0:t1]
            pos = np.searchsorted(tgt, sub)
            ok = pos < tgt.size
            hit = np.zeros(sub.size, bool)
            hit[ok] = tgt[pos[ok]] == sub[ok]
            if hit.any():
                out[order[q0:q1][hit]] = True
        return out


def iter_windows_of_docs(path, eos=1, chunk_tokens=TOK):
    """逐文档产出 (doc_index, uint16 token 数组)，文档内不含 EOS。"""
    carry = np.empty(0, np.uint16)
    dstart = 0
    with open(path, "rb", buffering=0) as f:
        while True:
            raw = f.read(chunk_tokens * 2)
            if not raw:
                break
            a = np.frombuffer(raw, dtype=np.uint16)
            if carry.size:
                a = np.concatenate([carry, a])
            pos = np.flatnonzero(a == eos)
            if len(pos) == 0:
                carry = a.copy()
                continue
            prev = 0
            for p in pos.tolist():
                yield dstart, a[prev:p]
                dstart += 1
                prev = p + 1
            carry = a[prev:].copy()
    if carry.size:
        yield dstart, carry
