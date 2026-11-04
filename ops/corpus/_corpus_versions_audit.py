"""语料版本盘点（真实 inode 口径）。

worker 的报告把"22 个目录 / 422 GB"当作实测；实际 `du -sb` 合计 **165.3 GB**，
而且大量文件是**硬链接**（corpus-v21 基本是 corpus-v20 的硬链视图）。
所以"删掉能省多少"不能按目录大小相加，必须排除与保留集共享 inode 的部分。

    python _corpus_versions_audit.py --root /root/autodl-tmp \
        --json /root/repo/docs/_corpus_versions.json
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

KEEP = ("corpus-v20", "corpus-v21", "corpus-clean-v2", "corpus722")


def walk(d: pathlib.Path):
    for root, _dirs, files in os.walk(d):
        for f in files:
            p = pathlib.Path(root) / f
            try:
                st = p.lstat()
            except OSError:
                continue
            yield p, st


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/root/autodl-tmp")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    root = pathlib.Path(a.root)
    dirs = sorted([d for d in root.iterdir() if d.is_dir() and d.name.startswith("corpus")])
    stats = {}
    keep_inodes = set()
    for d in dirs:
        n = bytes_ = 0
        mtime = 0
        for _p, st in walk(d):
            n += 1
            bytes_ += st.st_size
            mtime = max(mtime, st.st_mtime)
            if d.name in KEEP:
                keep_inodes.add((st.st_dev, st.st_ino))
        stats[d.name] = {"files": n, "bytes": bytes_, "mtime": mtime, "keep": d.name in KEEP}
    print(f"保留集 inode 数 {len(keep_inodes):,}")

    #: 每个待删目录里"不跟保留集共享 inode"的字节数 = 真能省下的空间
    freeable = 0
    for d in dirs:
        s = stats[d.name]
        if s["keep"]:
            s["unique_bytes"] = 0
            continue
        u = 0
        for _p, st in walk(d):
            if (st.st_dev, st.st_ino) not in keep_inodes:
                u += st.st_size
        s["unique_bytes"] = u
        freeable += u

    tot = sum(v["bytes"] for v in stats.values())
    print(f"目录数 {len(dirs)} · 文件字节合计 {tot/1e9:.1f} GB")
    print(f"删掉非保留集**实可释放** {freeable/1e9:.1f} GB "
          f"（合计里 {tot/1e9 - freeable/1e9:.1f} GB 是与保留集共享的硬链接）")
    for k, v in sorted(stats.items(), key=lambda x: -x[1]["bytes"]):
        print(f"  {k:16s} {v['bytes']/1e9:8.2f} GB  独有 {v['unique_bytes']/1e9:8.2f} GB  "
              f"{v['files']:7,} 文件  {'保留' if v['keep'] else '可删'}")

    if a.json:
        out = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "root": str(a.root),
               "total_bytes": tot, "freeable_bytes": freeable,
               "keep": list(KEEP), "dirs": stats}
        pathlib.Path(a.json).write_text(json.dumps(out, indent=1, ensure_ascii=False),
                                        encoding="utf-8")
        print("写出", a.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
