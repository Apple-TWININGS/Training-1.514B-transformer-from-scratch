"""**`en.bin` 整篇去重 v3** —— 两遍扫描，内存安全，且**保留 EOS**。

## 修 v1 的两个错

**① EOS 全丢（致命）**
v1 写 `seg = a[s:e]`（不含 EOS）然后直接 `g.write(seg)` —— 从不补回。
结果 `en_dedup.bin` 748,373,165 token / **EOS = 0**。
训练不会崩（固定窗口切 memmap），但**英文这一路永远学不到文档边界**。

**② 内存超限（两遍扫描解决）**
v2 用 `seen: set[int]` 存 1190 万个哈希 ⇒ 700 MB+ 对象开销 ⇒ 在被 cgroup 限制到
2 GiB 的环境中 OOM。

v3 的做法：
  · **第一遍**：只收集每篇的 uint64 哈希（1190 万 × 8B = 95 MB）
  · `np.unique(hashes, return_index=True)` 定出「首次出现」的位置
  · **第二遍**：只写那些位置对应的文档，**每篇后补 EOS**

## 其他静默丢弃也修了
  · 跨块残篇用 `carry` **真正拼到下一篇**，不再 append 后不用
  · `<4` token 的篇**显式计数**，不静默丢
  · 写完**自检 EOS 个数 == 保留篇数**，不等就 exit 1
"""
from __future__ import annotations

import hashlib
import pathlib
import sys
import time

import numpy as np

EOS = 1
T = pathlib.Path("/root/autodl-tmp")
src = T / "corpus-clean" / "_quarantine" / "en.bin"
dst = T / "corpus-clean" / "en_dedup.bin"
CH = 8_000_000
print(f"源 {src}\n→ {dst}", flush=True)
t0 = time.time()


def iter_docs():
    """逐篇产出 (hash, bytes, tok_len)。跨块残篇真正拼接。"""
    carry = b""
    with open(src, "rb", buffering=0) as f:
        while True:
            raw = f.read(CH)
            if not raw:
                break
            if carry:
                raw = carry + raw
                carry = b""
            a = np.frombuffer(raw, dtype=np.uint16)
            eos = np.flatnonzero(a == EOS)
            if eos.size == 0:
                carry = raw
                del a
                continue
            s = 0
            for e in eos.tolist():
                if e > s:
                    body = raw[2 * s: 2 * e]
                else:
                    body = b""
                yield (int.from_bytes(hashlib.blake2b(body, digest_size=8).digest(),
                                      "little") if len(body) >= 8 else 0,
                       body, e - s)
                s = e + 1
            if s < a.size:
                carry = raw[2 * s:]
            del a
    if carry:
        yield (int.from_bytes(hashlib.blake2b(carry, digest_size=8).digest(),
                              "little"), carry, len(carry) // 2)


#: ── 第一遍：只收哈希 ──
print("第一遍：收集哈希……", flush=True)
hs = []
n_in = n_tiny = 0
for h, body, tl in iter_docs():
    if tl >= 4 and h:
        hs.append(h)
        n_in += 1
    else:
        n_tiny += 1
H = np.asarray(hs, dtype=np.uint64)
del hs
print(f"  {n_in:,} 篇 · {H.nbytes/2**20:.0f} MB", flush=True)

_, first_idx = np.unique(H, return_index=True)
keep = np.zeros(len(H), dtype=bool)
keep[first_idx] = True
n_keep = int(keep.sum())
n_dup = len(H) - n_keep
del H, first_idx
print(f"  唯一 {n_keep:,} 篇 · 重复 {n_dup:,} 篇 "
      f"({n_dup/max(len(keep),1)*100:.2f}%)", flush=True)

#: ── 第二遍：只写保留的，补回 EOS ──
print("第二遍：写入（补回 EOS）……", flush=True)
i = 0
cnt_eos = 0
kept_tok = 0
with open(dst, "wb") as g:
    for h, body, tl in iter_docs():
        if tl >= 4 and h:
            if keep[i]:
                g.write(body)
                g.write(np.array([EOS], dtype=np.uint16).tobytes())   #: ⭐
                cnt_eos += 1
                kept_tok += tl + 1
            i += 1

print("自检……", flush=True)
c = 0
with open(dst, "rb", buffering=0) as f:
    while True:
        raw = f.read(CH)
        if not raw:
            break
        c += int(np.count_nonzero(np.frombuffer(raw, dtype=np.uint16) == EOS))

print("=" * 72, flush=True)
print(f"  进           {n_in + n_tiny:,} 篇", flush=True)
print(f"  重复丢       {n_dup:,} 篇", flush=True)
print(f"  <4 token 丢  {n_tiny:,} 篇", flush=True)
print(f"  **保留       {n_keep:,} 篇**", flush=True)
print(f"  写出 EOS     {cnt_eos:,} · 文件里实测 {c:,}", flush=True)
print(f"  **自检       {'✅ EOS == 保留篇数' if c == n_keep else f'❌ {c} != {n_keep}'}**",
      flush=True)
print(f"  token        {kept_tok/1e9:.3f}B · "
      f"文件 {dst.stat().st_size/2e9:.3f} GB", flush=True)
print(f"  {time.time()-t0:.0f}s", flush=True)
print("=" * 72, flush=True)
sys.exit(0 if c == n_keep else 1)
