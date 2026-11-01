"""**`en.bin` 整篇去重 v2** —— 修 v1 的 EOS 丢失 bug。

## v1 触目惊心的错（对抗审计抓出来的）

```
en_dedup.bin        748,373,165 token · **EOS 个数 = 0**
_quarantine/en.bin  1,259,008,231 token · EOS 19,770,489
```

根因：

```python
seg = a[s:e]        # ← 不含 EOS
buf.append(seg)
g.write(np.concatenate(buf).tobytes())   # ← 从来不把 EOS 写回去
```

**后果**：8.4% 的语料没有任何文档边界。训练不会崩（`Shards.batch()` 按固定窗口切
memmap），但**英文这一路永远学不到「文档在哪结束」** —— 而 EOS 恰恰是
「会不会停下来」的唯一信号。这和本轮一直在追的「复读机」问题是同一个根。

同时 v1 还有两处静默丢弃：
  · `if len(seg) >= 4` —— <4 token 的 13 篇（24 token）被丢
  · 每个 8MB 块尾部的残篇 `carry` 只 append 从不使用 —— 丢 14,525 token

## v2 的修法

  · 每篇在**写回时补上 EOS(=1)**
  · 跨块残篇**真正拼接到下一篇**（用 carry 缓冲），不再丢弃
  · 保留 `<4` token 的判定，但**显式计数并报告**（不静默丢）
  · 写完**自检 EOS 个数**，对不上就报错退出

产出：`corpus-clean/en_dedup.bin`（覆盖 v1 那个坏文件）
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
if not src.is_file():
    src = T / "corpus-65k" / "en" / "en.bin"
dst = T / "corpus-clean" / "en_dedup.bin"
print(f"源 {src}")
print(f"→ {dst}", flush=True)

t0 = time.time()
seen: set[int] = set()
n_in = n_dup = n_tiny = 0
kept_tok = 0
CH = 8_000_000          #: 800 万字节 = 400 万 token

with open(src, "rb", buffering=0) as f, open(dst, "wb") as g:
    carry = np.empty(0, dtype=np.uint16)   #: 跨块残篇
    while True:
        raw = f.read(CH)
        if not raw:
            break
        a = np.frombuffer(raw, dtype=np.uint16)
        if carry.size:
            a = np.concatenate((carry, a))
            carry = np.empty(0, dtype=np.uint16)
        eos = np.flatnonzero(a == EOS)
        if eos.size == 0:
            carry = a.copy()
            del a
            continue
        out_parts: list[np.ndarray] = []
        s = 0
        for e in eos.tolist():
            seg = a[s:e]
            n_in += 1
            if seg.size >= 4:
                h = int.from_bytes(hashlib.blake2b(
                    seg.tobytes(), digest_size=8).digest(), "little")
                if h in seen:
                    n_dup += 1
                else:
                    seen.add(h)
                    out_parts.append(seg)          #: 正文
                    out_parts.append(np.array([EOS], dtype=np.uint16))  #: ⭐ 补回 EOS
                    kept_tok += seg.size + 1
            else:
                n_tiny += 1
            s = e + 1
        if s < a.size:
            carry = a[s:].copy()                   #: 真正留住残篇
        if out_parts:
            g.write(np.concatenate(out_parts).tobytes())
        del a, out_parts
    #: 文件末尾残篇
    if carry.size >= 4:
        n_in += 1
        h = int.from_bytes(hashlib.blake2b(carry.tobytes(), digest_size=8).digest(),
                           "little")
        if h in seen:
            n_dup += 1
        else:
            seen.add(h)
            g.write(carry.tobytes())
            g.write(np.array([EOS], dtype=np.uint16).tobytes())
            kept_tok += carry.size + 1

#: ── 自检：EOS 个数必须等于保留的篇数 ──
n_kept = n_in - n_dup
print("\n自检中……", flush=True)
cnt = 0
with open(dst, "rb", buffering=0) as f:
    while True:
        raw = f.read(CH)
        if not raw:
            break
        cnt += int(np.count_nonzero(np.frombuffer(raw, dtype=np.uint16) == EOS))
print("=" * 72, flush=True)
print(f"  进           {n_in:,} 篇", flush=True)
print(f"  重复丢       {n_dup:,} 篇", flush=True)
print(f"  <4 token 丢  {n_tiny:,} 篇", flush=True)
print(f"  **保留       {n_kept:,} 篇**", flush=True)
print(f"  写出 EOS     {cnt:,} 个", flush=True)
print(f"  **EOS 自检   {'✅ 等于保留篇数' if cnt == n_kept else f'❌ {cnt} != {n_kept}'}**",
      flush=True)
print(f"  token        {kept_tok/1e9:.3f}B", flush=True)
print(f"  字节         {dst.stat().st_size/2e9:.3f} GB", flush=True)
print(f"  {time.time()-t0:.0f}s", flush=True)
print("=" * 72, flush=True)
sys.exit(0 if cnt == n_kept else 1)
