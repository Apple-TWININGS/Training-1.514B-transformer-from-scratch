"""**捞回 `java_plus` 的 195M 独家内容** —— 零重复。

## 背景

整份 `java_plus`（785M token）被移进隔离区，因为审计实测它 **75% 嵌在 `code_plus` 里**。
但反过来看：**25% 是 `code_plus` 没有的独家内容**。

审计 B 用两条独立路径量化：
  · 窗口级：`java_plus ⊂ v6并集` = 75.18% ⇒ 独家 **194.9M token**
  · 文档级逐字节：**194.80M token**（176,967 篇 / 25.00% 篇 / 24.81% token）
两条路径互证。

## 做法

**文档级减法**：
  ① 把 `code_plus` 里所有文档的 blake2b-64 收进来（约 45 万篇 × 8B = 3.6 MB，内存无忧）
  ② 流式扫 `java_plus`，**保持顺序**：
     · 文档哈希在 `code_plus` 里 ⇒ **丢**（这 530,798 篇是共享的）
     · 不在 ⇒ **留**（这 176,967 篇是独家的）
  ③ 写 `java_residual.bin`，**每篇补回 EOS**

## 硬约束（这一轮踩过的）

  · cgroup 精确 2 GiB；用 `open().read()` 分块，不用 memmap
  · **必须补 EOS** —— `_dedup_en.py` v1 就是因为不写回，产出 748M token 而 EOS=0，
    8.4% 的语料没有文档边界
  · **先写临时文件，校验后再 `os.replace`** —— 审计 B 的教训：
    19:20 那次原地 `open(dst,"wb")` 重写在 84% 被 OOM 杀，manifest 立刻与磁盘不符
  · 结尾自检：EOS 个数 == 保留篇数

产出：`corpus-clean/java_residual.bin`
"""
from __future__ import annotations

import hashlib
import os
import pathlib
import sys
import time

import numpy as np

EOS = 1
T = pathlib.Path("/root/autodl-tmp")
SRC = T / "corpus-clean" / "_quarantine" / "java_plus.bin"
CODE = T / "corpus-clean" / "code_plus.bin"
DST = T / "corpus-clean" / "java_residual.bin"
TMP = T / "corpus-clean" / "_java_residual.tmp"
CH = 8_000_000

for p in (SRC, CODE):
    if not p.is_file():
        print(f"✗ 找不到 {p}", flush=True)
        sys.exit(1)
print(f"源   {SRC} ({SRC.stat().st_size/2e9:.3f} GB)")
print(f"减去 {CODE} ({CODE.stat().st_size/2e9:.3f} GB)")
print(f"→ {DST}", flush=True)
t0 = time.time()


def iter_docs(path: pathlib.Path):
    """逐篇产出 (hash, bytes)。跨块残篇真正拼接。"""
    carry = b""
    with open(path, "rb", buffering=0) as f:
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
                body = raw[2 * s: 2 * e] if e > s else b""
                yield (int.from_bytes(hashlib.blake2b(body, digest_size=8).digest(),
                                      "little") if body else 0), body
                s = e + 1
            if s < a.size:
                carry = raw[2 * s:]
            del a
    if carry:
        yield int.from_bytes(hashlib.blake2b(carry, digest_size=8).digest(),
                             "little"), carry


#: ── ① code_plus 的哈希集（小，内存无忧）──
print("① 收集 code_plus 的文档哈希……", flush=True)
cs = set()
for h, _ in iter_docs(CODE):
    if h:
        cs.add(h)
print(f"   {len(cs):,} 篇（{len(cs)*8/2**20:.1f} MB）", flush=True)

#: ── ② 流式减法，写临时文件 ──
print("② 扫 java_plus，只留独家（临时文件）……", flush=True)
n_in = n_sh = n_keep = 0
kept_tok = 0
cnt_eos = 0
with open(TMP, "wb") as g:
    for h, body in iter_docs(SRC):
        n_in += 1
        if not body:
            continue
        if h in cs:
            n_sh += 1
            continue
        g.write(body)
        g.write(np.array([EOS], dtype=np.uint16).tobytes())   #: ⭐ 补回 EOS
        cnt_eos += 1
        kept_tok += len(body) // 2 + 1
        n_keep += 1
        if n_keep % 20000 == 0:
            print(f"    {n_keep:,} 篇 · {kept_tok/1e9:.3f}B", flush=True)

#: ── ③ 校验后原子替换 ──
print("③ 校验临时文件……", flush=True)
c = 0
with open(TMP, "rb", buffering=0) as f:
    while True:
        raw = f.read(CH)
        if not raw:
            break
        c += int(np.count_nonzero(np.frombuffer(raw, dtype=np.uint16) == EOS))
ok = (c == n_keep) and (n_keep > 0)
print("=" * 72, flush=True)
print(f"  java_plus 进   {n_in:,} 篇", flush=True)
print(f"  共享丢         {n_sh:,} 篇（在 code_plus 里）", flush=True)
print(f"  **独家保留     {n_keep:,} 篇**", flush=True)
print(f"  写出 EOS       {cnt_eos:,} · 文件实测 {c:,}", flush=True)
print(f"  **自检         {'✅ EOS == 保留篇数' if ok else f'❌ {c} != {n_keep}'}**",
      flush=True)
print(f"  token          {kept_tok/1e9:.4f}B "
      f"（审计预期 0.1948B）", flush=True)
print(f"  {time.time()-t0:.0f}s", flush=True)
if not ok:
    print("  ❌ 校验失败，**不替换**（保留临时文件供检查）", flush=True)
    sys.exit(1)
os.replace(TMP, DST)     #: ⭐ 原子替换：要么旧的，要么新的，绝无半成品
print(f"  ✅ 已原子替换 → {DST}", flush=True)
print("=" * 72, flush=True)
