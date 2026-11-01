"""**profile 内去重**：按「窗口新颖度」整篇取舍，保住文档结构与 EOS。

## 为什么要处理

闸 v4 实测：
  · `go_plus`  内部重复 **53.3%**（unique 窗口 / 总窗口）
  · `cpp_plus` 内部重复 **15.5%**

审计 B 的独立实测：`go_plus` **77.88%** 的出现次数落在自我重复的 chunk 上，
单块最高 **629 次**（`google-api-go-client` 生成代码）；
`jihu_java` 同一段 Apache 许可证头出现 **13,561 次**。

**这类冗余对模型的伤害和重复文档一样** —— 它学到的是「同一个字符串反复出现」。

## 为什么不能按 chunk 切

按 chunk 丢会**破坏文档结构**，而且容易把 EOS 弄丢
（`_dedup_en.py` v1 就是这么把 748M token 的 EOS 全弄成 0 的）。

## 做法：整篇取舍

逐篇扫：
  ① 把文档切成 256-token 的非重叠窗口，算 xxh64
  ② 数「其中有多少个是**本 profile 里没见过的**」
  ③ 新颖度 = 新窗口 / 总窗口
  ④ **新颖度 < 阈值（默认 0.30）⇒ 整篇丢**；否则保留，并把它的窗口记进 seen
  ⑤ 保留的篇**原样写出（含 EOS）**

这样：
  · 文档结构完整，EOS 一个不丢
  · 「同一段代码出现 629 次」里，第 2–629 次的新颖度接近 0 ⇒ 全被丢
  · 真正有信息量、跟前面不重样的文档全部保留

## 硬约束（这一轮踩出来的）

  · cgroup 2 GiB ⇒ `open().read()` 分块，不用 memmap
  · **临时文件 → 校验 → `os.replace`**（审计 B 的教训：原地重写在 84% 被 OOM 杀，
    manifest 立刻与磁盘不符）
  · 结尾自检 EOS 个数 == 保留篇数
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time

import numpy as np
import xxhash

EOS = 1
W = 256
CH = 8_000_000
T = pathlib.Path("/root/autodl-tmp")


def iter_docs(path: pathlib.Path):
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
                yield (raw[2 * s: 2 * e] if e > s else b"")
                s = e + 1
            if s < a.size:
                carry = raw[2 * s:]
            del a
    if carry:
        yield carry


def win_hashes(body: bytes) -> list[int]:
    n = len(body) // 2
    if n < W:
        return []
    a = np.frombuffer(body, dtype=np.uint16)
    out = []
    for s in range(0, n - W + 1, W):
        out.append(xxhash.xxh64_intdigest(body[2 * s: 2 * (s + W)]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="要处理的 bin（扁平路径）")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--novelty", type=float, default=0.30,
                    help="新颖度低于它就整篇丢（默认 0.30）")
    a = ap.parse_args()
    src = pathlib.Path(a.src)
    dst = pathlib.Path(a.dst)
    tmp = dst.with_suffix(".tmp")
    if not src.is_file():
        print(f"✗ 找不到 {src}", flush=True)
        return 1

    print(f"源 {src} ({src.stat().st_size/2e9:.3f} GB)")
    print(f"→ {dst} · 新颖度阈值 {a.novelty:.2f}", flush=True)
    t0 = time.time()

    seen: set[int] = set()
    n_in = n_keep = n_drop = 0
    kept_tok = 0
    cnt_eos = 0
    with open(tmp, "wb") as g:
        for body in iter_docs(src):
            n_in += 1
            if not body:
                continue
            hs = win_hashes(body)
            if not hs:
                #: 太短没有窗口 —— 直接保留（信息量小但无害）
                g.write(body)
                g.write(np.array([EOS], dtype=np.uint16).tobytes())
                cnt_eos += 1
                n_keep += 1
                kept_tok += len(body) // 2 + 1
                continue
            new = sum(1 for h in hs if h not in seen)
            if new / len(hs) < a.novelty:
                n_drop += 1
                continue
            for h in hs:
                seen.add(h)
            g.write(body)
            g.write(np.array([EOS], dtype=np.uint16).tobytes())   #: ⭐ 保 EOS
            cnt_eos += 1
            n_keep += 1
            kept_tok += len(body) // 2 + 1
            if n_keep % 20000 == 0:
                print(f"    {n_keep:,} 篇 · {kept_tok/1e9:.3f}B · "
                      f"seen {len(seen):,} 窗口", flush=True)

    #: 校验
    c = 0
    with open(tmp, "rb", buffering=0) as f:
        while True:
            raw = f.read(CH)
            if not raw:
                break
            c += int(np.count_nonzero(np.frombuffer(raw, dtype=np.uint16) == EOS))
    ok = c == n_keep and n_keep > 0
    print("=" * 72, flush=True)
    print(f"  进         {n_in:,} 篇", flush=True)
    print(f"  **丢       {n_drop:,} 篇**（新颖度 < {a.novelty:.2f}）", flush=True)
    print(f"  **保留     {n_keep:,} 篇**", flush=True)
    print(f"  EOS        {cnt_eos:,} · 实测 {c:,}", flush=True)
    print(f"  **自检     {'✅' if ok else f'❌ {c} != {n_keep}'}**", flush=True)
    print(f"  token      {kept_tok/1e9:.4f}B", flush=True)
    print(f"  {time.time()-t0:.0f}s", flush=True)
    if not ok:
        print("  ❌ 校验失败，**不替换**", flush=True)
        return 1
    os.replace(tmp, dst)
    print(f"  ✅ 原子替换 → {dst}", flush=True)
    print("=" * 72, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
