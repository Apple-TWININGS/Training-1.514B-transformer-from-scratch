# -*- coding: utf-8 -*-
"""重建 code_add 并切成 8 片（带校验）2026-11-15 02:20

步骤：
 1. 如果 code_add 的 bin < 1GB（上一轮切坏了），先用 `_build_code_add2` 重建
 2. 把单文件切成 8 片，逐片校验字节数
 3. 全部校验通过才删除原文件
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

D = pathlib.Path("/root/autodl-tmp/corpus-v21/code_add")
N = 8
MIN = 1_000_000_000


def total_bin() -> int:
    return sum(p.stat().st_size for p in D.glob("*.bin") if p.is_file())


def rebuild() -> None:
    print("→ 重建 code_add（单文件）…", flush=True)
    subprocess.run([sys.executable, "-u", "/root/repo/ops/data/_build_code_add2.py"],
                   check=True, cwd="/root/repo")


def main() -> int:
    t = total_bin()
    print(f"当前 code_add 总量 {t/1024**3:.2f} GB")
    if t < MIN:
        for p in D.glob("*.bin"):
            p.unlink()
        rebuild()
        t = total_bin()
        print(f"重建后 {t/1024**3:.2f} GB")
        if t < MIN:
            print("❌ 重建失败")
            return 1

    src = sorted(D.glob("*.bin"), key=lambda p: -p.stat().st_size)[0]
    if len(list(D.glob("*.bin"))) == N + 0 and all(p.stat().st_size > 1 << 20 for p in D.glob("*.bin")):
        print("已经是分片状态，跳过切分")
        return 0

    total = src.stat().st_size
    step = (total // N) // 2 * 2
    print(f"→ 切分 {src.name}（{total/1024**3:.2f} GB）成 {N} 片，每片 {step/1024**3:.2f} GB")
    parts = []
    with src.open("rb") as fi:
        for i in range(N):
            size = step if i < N - 1 else total - step * (N - 1)
            part = D / f"code_add-{i:03d}.bin"
            left = size
            with part.open("wb") as fo:
                while left > 0:
                    buf = fi.read(min(64 << 20, left))
                    if not buf:
                        break
                    fo.write(buf)
                    left -= len(buf)
            parts.append((part, size))
            print(f"  {part.name}: {part.stat().st_size/1024**3:.2f} GB", flush=True)

    ok = all(p.stat().st_size == s for p, s in parts)
    ssum = sum(p.stat().st_size for p, _ in parts)
    print(f"校验：逐片一致={ok} · 总和 {ssum/1024**3:.2f} GB vs 原 {total/1024**3:.2f} GB")
    if ok and ssum == total:
        src.unlink()
        print("✅ 切分完成，原文件已删")
        return 0
    print("❌ 校验失败，保留原文件")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
