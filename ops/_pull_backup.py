# -*- coding: utf-8 -*-
"""把切好的语料**拉回本机 E 盘备份**（用户要求：下好、切完要备份到 E）。

为什么单独写一个而不是用 `_copy_corpus.py`：那个是盒子→盒子，这个是**盒子→本机 Windows**，
而且要求：① 断点续传（`.part` + 大小校验）；② 拉完写 `_MANIFEST.txt`（大小 + sha256 前 16 位），
方便以后核对"本地转写的语料和远端是不是同一份"；③ 不覆盖已存在且大小一致的文件。

用法（在本机跑，需 paramiko）：
    python ops/_pull_backup.py --env gpu.env.b1b --remote /root/autodl-tmp/corpus-65k --local E:\\backup\\corpus-65k
    python ops/_pull_backup.py --env gpu.env.b1b --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
_ENVS = {"gpu.env.b1b": r"D:\my_projects\_dsh_gpu\gpu.env.b1b",
         "gpu.env.nma1b": r"D:\my_projects\_dsh_gpu\gpu.env.nma1b"}


def parse_env(path: str) -> dict:
    d = {}
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            d[k.strip()] = v.strip()
    return {"host": d["GPU_HOST"], "port": int(d["GPU_PORT"]),
            "user": d["GPU_USER"], "password": d["GPU_PASS"]}


def sha16(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="gpu.env.b1b", choices=list(_ENVS))
    ap.add_argument("--remote", default="/root/autodl-tmp/corpus-65k")
    ap.add_argument("--local", default=r"E:\backup\corpus-65k")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    import paramiko
    cfg = parse_env(_ENVS[a.env])
    tr = paramiko.Transport((cfg["host"], cfg["port"]))
    tr.connect(username=cfg["user"], password=cfg["password"])
    sf = paramiko.SFTPClient.from_transport(tr)

    def walk(root: str) -> list[tuple[str, int]]:
        out = []
        for at in sf.listdir_attr(root):
            full = f"{root}/{at.filename}"
            if at.st_mode & 0o040000:
                out += walk(full)
            elif at.filename.endswith((".bin", ".json")):
                out.append((full, at.st_size))
        return out

    files = walk(a.remote)
    total = sum(s for _, s in files)
    print(f"远端 {len(files)} 文件 · {total/1e9:.2f} GB → {a.local}")
    if a.dry_run:
        tr.close()
        return 0

    local_root = pathlib.Path(a.local)
    local_root.mkdir(parents=True, exist_ok=True)
    done, t0 = 0, time.time()
    manifest = []
    for remote, size in files:
        rel = remote.replace(a.remote, "").lstrip("/")
        dst = local_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_file() and dst.stat().st_size == size:
            manifest.append({"file": rel, "bytes": size, "sha256_16": sha16(dst)})
            done += size
            continue
        tmp = dst.with_name(dst.name + ".part")
        with sf.open(remote, "rb") as r, tmp.open("wb") as w:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                w.write(b)
        if tmp.stat().st_size != size:
            print(f"✗ 大小不符 {rel}")
            return 1
        tmp.replace(dst)
        manifest.append({"file": rel, "bytes": size, "sha256_16": sha16(dst)})
        done += size
        sp = done / max(1e-9, time.time() - t0) / 1e6
        print(f"  {done/1e9:5.1f}/{total/1e9:5.1f} GB · {sp:5.1f} MB/s", flush=True)

    (local_root / "_MANIFEST.json").write_text(
        json.dumps({"remote": a.remote, "files": manifest, "checked_at": time.strftime("%F %T")},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    sf.close()
    tr.close()
    print(f"完成：{total/1e9:.2f} GB · {(time.time()-t0)/60:.0f} 分钟")
    return 0


if __name__ == "__main__":
    sys.exit(main())
