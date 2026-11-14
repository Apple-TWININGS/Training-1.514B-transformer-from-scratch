# -*- coding: utf-8 -*-
"""重建 code_add → 先改名再切 8 片（这次不会自己吃自己）2026-11-15 02:35

上一版 bug：src 就是 code_add-000.bin，切分时打开同名文件写入 → 把自己截成 0 字节。
这版先把源文件改名为 code_add_full.bin，再从它切。
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

D = pathlib.Path("/root/autodl-tmp/corpus-v21/code_add")
FULL = D / "code_add_full.bin"
N = 8
MIN = 1_000_000_000


def total() -> int:
    return sum(p.stat().st_size for p in D.glob("*.bin") if p.is_file())


def main() -> int:
    if total() < MIN:
        for p in D.glob("*.bin"):
            p.unlink()
        print("→ 重建 code_add …", flush=True)
        subprocess.run([sys.executable, "-u", "/root/repo/ops/data/_build_code_add2.py"],
                       check=True, cwd="/root/repo")
    src = sorted((p for p in D.glob("*.bin") if p.is_file()), key=lambda p: -p.stat().st_size)[0]
    if src.stat().st_size < MIN:
        print("❌ 源文件仍太小")
        return 1
    if src != FULL:
        src.rename(FULL)
    size_all = FULL.stat().st_size
    step = (size_all // N) // 2 * 2
    print(f"→ 从 {FULL.name}（{size_all/1024**3:.2f} GB）切 {N} 片", flush=True)

    parts = []
    with FULL.open("rb") as fi:
        for i in range(N):
            want = step if i < N - 1 else size_all - step * (N - 1)
            part = D / f"code_add-{i:03d}.bin"
            left = want
            with part.open("wb") as fo:
                while left > 0:
                    buf = fi.read(min(64 << 20, left))
                    if not buf:
                        break
                    fo.write(buf)
                    left -= len(buf)
            got = part.stat().st_size
            parts.append((part, want, got))
            print(f"  {part.name}: {got/1024**3:.2f} GB (期望 {want/1024**3:.2f})", flush=True)

    ok = all(w == g for _, w, g in parts) and sum(g for _, _, g in parts) == size_all
    print(f"校验：{'✅ 通过' if ok else '❌ 不一致'} · 合计 {sum(g for _, _, g in parts)/1024**3:.2f} GB")
    if ok:
        FULL.unlink()
        print("已删除 code_add_full.bin")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
