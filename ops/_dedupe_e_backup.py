# -*- coding: utf-8 -*-
"""E 盘去重：同一份权重只留一份（用户反馈"有 2 份重复"）。

做法：
1. 扫 `E:\\backup\\D-cleanup-2026-10-20\\`（今天的新备份，带 _MANIFEST + sha256）与
   `E:\\模型权重备份\\`（10-18 的老备份）；
2. 按 (文件名, 字节数) 配对，**只有 sha256 完全相同**才算重复；
3. 删除**老目录**里的那份，保留新备份（更新、带清单、可校验）；
4. 顺带清掉明显垃圾：`*.part`（没下完的残片）。

只删 .pt / .safetensors / .part，不碰 .json 元数据和 git 目录。

用法：
    python ops/_dedupe_e_backup.py --dry-run
    python ops/_dedupe_e_backup.py
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib

NEW = pathlib.Path(r"E:\backup\D-cleanup-2026-10-20")
OLD = pathlib.Path(r"E:\模型权重备份")
EXTS = (".pt", ".safetensors", ".part")


def sha(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def collect(root: pathlib.Path) -> dict[tuple[str, int], list[pathlib.Path]]:
    out: dict[tuple[str, int], list[pathlib.Path]] = {}
    if not root.is_dir():
        return out
    for p in root.rglob("*"):
        if p.is_file() and p.suffix in EXTS:
            out.setdefault((p.name, p.stat().st_size), []).append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    new_idx, old_idx = collect(NEW), collect(OLD)
    dups, junk = [], []
    for key, paths in old_idx.items():
        name, size = key
        if name.endswith(".part"):
            junk += paths
            continue
        if key not in new_idx:
            continue
        #: 同名同大小 → 真比一次哈希，避免"同名不同内容"
        if any(sha(p) == sha(new_idx[key][0]) for p in paths):
            dups += [p for p in paths if sha(p) == sha(new_idx[key][0])]

    dup_bytes = sum(p.stat().st_size for p in dups)
    junk_bytes = sum(p.stat().st_size for p in junk)
    print(f"重复（老目录里、新备份已有）：{len(dups)} 个 · {dup_bytes/1e9:.1f} GB")
    for p in dups[:5]:
        print(f"  {p.stat().st_size/1e9:5.2f} GB  {p.relative_to(OLD)}")
    print(f"残片(*.part)：{len(junk)} 个 · {junk_bytes/1e6:.0f} MB")
    print(f"合计可回收：{(dup_bytes+junk_bytes)/1e9:.1f} GB")
    if a.dry_run:
        return 0

    freed = 0
    for p in dups + junk:
        n = p.stat().st_size
        p.unlink()
        freed += n
    print(f"\n已删除，释放 {freed/1e9:.1f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
