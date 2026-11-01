# -*- coding: utf-8 -*-
"""搬料第 1 步：把**老语料**（corpus-65k，14.77B token / 29.5 GB）从训练机直连复制到 2 卡机。

为什么必须复制：1B 主跑在新机上，而 `--data` 只能指一个目录 —— 新补的 10B token 和老的 14.77B
必须在同一个 `manifest.json` 下（否则权重按 profile 算、配比按 profile 写，两份语料没法一起采）。

为什么用 paramiko 而不是 scp：盒子之间只有密码认证，没有 sshpass；盒子间同机房，实测 4–5 MB/s
（本地中转只有 0.05 MB/s，29.5 GB 要 7 天，别想）。

用法（在新机上跑）：
    python ops/_copy_corpus.py --dry-run     # 先看要搬多少
    python ops/_copy_corpus.py               # 真搬（可重复跑，已存在的会跳过）
"""
from __future__ import annotations

import argparse
import pathlib
import time

REMOTE = dict(host="connect.nma1.seetacloud.com", port=41577, user="root",
              password="Y1rJaanWr/k+")
REMOTE_ROOT = "/root/autodl-tmp/corpus-65k"
LOCAL_ROOT = pathlib.Path("/root/autodl-tmp/corpus-65k")
#: 只搬必要的东西：manifest + 各 profile 的 train/val 分片；日志与 _report 不搬
SKIP_DIRS = {"__pycache__"}


def connect():
    import paramiko
    tr = paramiko.Transport((REMOTE["host"], REMOTE["port"]))
    tr.connect(username=REMOTE["user"], password=REMOTE["password"])
    return tr, paramiko.SFTPClient.from_transport(tr)


def walk(sf, root: str) -> list[tuple[str, int]]:
    out = []
    for attr in sf.listdir_attr(root):
        name = attr.filename
        if name in SKIP_DIRS:
            continue
        full = f"{root}/{name}"
        if attr.st_mode & 0o040000:            #: 目录
            out += walk(sf, full)
        elif name.endswith((".bin", ".json")):
            out.append((full, attr.st_size))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    LOCAL_ROOT.mkdir(parents=True, exist_ok=True)

    tr, sf = connect()
    files = walk(sf, REMOTE_ROOT)
    total = sum(s for _, s in files)
    print(f"远端 {len(files)} 个文件 · 合计 {total/1e9:.1f} GB")
    if a.dry_run:
        for f, s in sorted(files, key=lambda x: -x[1])[:10]:
            print(f"  {s/1e9:6.2f} GB  {f}")
        tr.close()
        return 0

    done, t0 = 0, time.time()
    for remote, size in files:
        local = LOCAL_ROOT / remote.replace(REMOTE_ROOT, "").lstrip("/")
        local.parent.mkdir(parents=True, exist_ok=True)
        if local.is_file() and local.stat().st_size == size:
            done += size
            continue
        tmp = local.with_name(local.name + ".part")
        with sf.open(remote, "rb") as r, tmp.open("wb") as w:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                w.write(b)
        if tmp.stat().st_size != size:
            print(f"✗ 大小不符 {remote}: {tmp.stat().st_size} != {size}")
            return 1
        tmp.replace(local)
        done += size
        if time.time() - t0 > 5:
            sp = done / max(1e-6, time.time() - t0) / 1e6
            eta = (total - done) / max(1e-6, done / max(1e-9, time.time() - t0)) / 60
            print(f"  {done/1e9:5.1f}/{total/1e9:5.1f} GB · {sp:5.1f} MB/s · 约剩 {eta:.0f} 分钟", flush=True)
    sf.close()
    tr.close()
    print(f"完成：{total/1e9:.1f} GB · {(time.time()-t0)/60:.0f} 分钟 → {LOCAL_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
