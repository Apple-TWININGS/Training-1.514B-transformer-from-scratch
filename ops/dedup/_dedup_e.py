"""E 盘权重备份**去重扫描**：按内容哈希找重复，只报告不删。

## 为什么按哈希不按文件名

权重文件常被改名搬来搬去（`M500.best.pt` / `sftXL-v3.pt` / 各种备份副本），
**文件名完全不说明内容是否相同**。而同一份 1.26 GB 文件存三份 = 白占 2.5 GB。

判据：**文件大小 + 前 8 MB 的 blake2b**。
  · 大小不同 ⇒ 必不同（秒过）
  · 大小相同 + 前 8 MB 哈希相同 ⇒ **极可能同一份**（.pt 的头部含 config/张量顺序，
    不同训出来的权重几乎不可能前 8 MB 一致）
  · 只对「大小相同」的做哈希，避免把 200 GB 全读一遍

## 也检查跨盘重复

D 盘（工作盘）和 E 盘（备份盘）之间如果有同内容文件，**E 盘那份是冗余的**
（备份的意义是「另一份」，不是「另一份相同内容」—— 但如果 D 盘那份会被删，
E 盘就得留。所以只报告，让用户决定）。
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
from collections import defaultdict

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

ROOTS = [
    (pathlib.Path(r"E:\模型权重备份"), "E:备份"),
    (pathlib.Path(r"E:\backup"), "E:backup"),
    (pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\checkpoints"), "D:checkpoints"),
    (pathlib.Path(r"D:\my_projects\_sft250m"), "D:sft250m"),
]
EXTS = {".pt", ".pth", ".safetensors", ".bin"}


def head_hash(p: pathlib.Path, n: int = 8 * 1024 * 1024) -> str:
    h = hashlib.blake2b(digest_size=16)
    with open(p, "rb") as f:
        h.update(f.read(n))
    return h.hexdigest()


def main() -> int:
    by_size: dict[int, list[tuple[pathlib.Path, str]]] = defaultdict(list)
    total_files = 0
    total_bytes = 0
    for root, tag in ROOTS:
        if not root.is_dir():
            continue
        for f in root.rglob("*"):
            if not f.is_file() or f.suffix.lower() not in EXTS:
                continue
            try:
                sz = f.stat().st_size
            except OSError:
                continue
            if sz < 10 * 2 ** 20:      #: 只看 >10 MB 的（小文件不值得）
                continue
            by_size[sz].append((f, tag))
            total_files += 1
            total_bytes += sz

    print(f"扫描 {total_files:,} 个权重文件 · {total_bytes/2**30:.1f} GB")
    print(f"按大小分组：{len(by_size):,} 组\n")

    dups: list[dict] = []
    for sz, items in by_size.items():
        if len(items) < 2:
            continue
        groups: dict[str, list] = defaultdict(list)
        for f, tag in items:
            try:
                groups[head_hash(f)].append((f, tag))
            except OSError:
                continue
        for hh, grp in groups.items():
            if len(grp) < 2:
                continue
            dups.append({"bytes": sz, "hash": hh,
                         "files": [{"path": str(f), "tag": t} for f, t in grp]})

    if not dups:
        print("✅ 没有发现内容重复的文件")
        return 0

    dups.sort(key=lambda d: -d["bytes"] * (len(d["files"]) - 1))
    print("=" * 92)
    print("**重复组**（同大小 + 同前 8MB 哈希）")
    print("=" * 92)
    wasted = 0
    for d in dups:
        extra = d["bytes"] * (len(d["files"]) - 1)
        wasted += extra
        print(f"\n  {d['bytes']/2**30:.2f} GB × {len(d['files'])} 份 "
              f"⇒ 冗余 {extra/2**30:.2f} GB · hash {d['hash'][:12]}")
        for x in d["files"]:
            print(f"      [{x['tag']:14s}] {x['path']}")
    print("\n" + "=" * 92)
    print(f"**总冗余 {wasted/2**30:.1f} GB**")

    out = pathlib.Path(r"D:\my_projects\_dedup_report.json")
    out.write_text(json.dumps({"dups": dups, "wasted_bytes": wasted},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
