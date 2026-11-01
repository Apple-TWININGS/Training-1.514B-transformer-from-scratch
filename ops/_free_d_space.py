# -*- coding: utf-8 -*-
"""把 D 盘上"能重造/已记录结果"的臂权重备份到 E，再删 D 腾空间（用户授权）。

安全规则（这是删文件，必须可回溯）：
1. **先备份、后删除**：每个文件拷到 E 后比对字节数；任何一个不一致 → **整体中止，不删任何东西**；
2. 备份目录按日期隔离：`E:\\backup\\D-cleanup-<日期>\\`，保持原相对路径；
3. 写 `_MANIFEST.json`（含 sha256 前 16 位 + 字节数），E 盘这份就是"删之前的证据"；
4. 只删清单里的文件，不递归删目录（避免误伤同目录里没备份的东西）。

用法：
    python ops/_free_d_space.py --dry-run   # 只列清单和总量
    python ops/_free_d_space.py             # 备份 + 校验 + 删除
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import time

D = pathlib.Path("D:/my_projects")
E = pathlib.Path("E:/backup")

#: 清单：删谁、为什么能删
TARGETS: list[tuple[str, str]] = []
#: ① 250M 臂扫描（结果全在 docs/臂扫描 与 判据表里，权重只为复现）
for p in sorted((D / "_sft250m").glob("sft250m-r*.pt")):
    TARGETS.append((str(p), "250M 臂扫描权重（结果已入档）"))
#: ② 外部模型的 HF 权重（可重新下载）
for p in sorted((D / "_sft250m" / "hf").rglob("model.safetensors*")):
    TARGETS.append((str(p), "外部基线 HF 权重（可重下）"))
for p in sorted((D / "_refmodels").rglob("model.safetensors")):
    TARGETS.append((str(p), "参考模型权重（可重下）"))
q = D / "_local_models" / "Qwen2.5-0.5B-Instruct" / "model.safetensors"
if q.is_file():
    TARGETS.append((str(q), "Qwen0.5B 本地权重（可重下）"))
#: ③ lesson L1–L5（L6/L7/L8 保留，那是评测主力）
for i in (1, 2, 3, 4, 5):
    p = D / "_sft250m" / "lesson" / f"L{i}.pt"
    if p.is_file():
        TARGETS.append((str(p), "lesson 早期臂 L{0}（L6-L8 保留）".format(i)))
#: ④ 仓库里的跑测 checkpoint（评测日志已入档）
for p in sorted((D / "Training-a-transformer-from-scratch" / "checkpoints" / "runs").glob("*.pt")):
    TARGETS.append((str(p), "跑测临时 checkpoint"))


def sha16(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    files = [(pathlib.Path(p), why) for p, why in TARGETS if pathlib.Path(p).is_file()]
    if not files:
        print("清单为空（可能已经删过了）")
        return 0
    total = sum(p.stat().st_size for p, _ in files)
    print(f"{len(files)} 个文件 · {total/1e9:.1f} GB")
    for p, why in files[:4]:
        print(f"  {p.stat().st_size/1e9:5.2f} GB  {p.name}  ({why})")
    print(f"  … 其余 {max(0, len(files)-4)} 个")
    if a.dry_run:
        return 0

    stamp = time.strftime("%Y-%m-%d")
    dest_root = E / f"D-cleanup-{stamp}"
    dest_root.mkdir(parents=True, exist_ok=True)
    copied, manifest = 0, []
    for p, why in files:
        rel = p.relative_to(D)
        dst = dest_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not (dst.is_file() and dst.stat().st_size == p.stat().st_size):
            shutil.copy2(p, dst)
        if dst.stat().st_size != p.stat().st_size:
            print(f"✗ 备份大小不一致，**中止，未删除任何文件**：{rel}")
            return 1
        manifest.append({"file": str(rel), "bytes": p.stat().st_size,
                         "sha256_16": sha16(dst), "why": why})
        copied += p.stat().st_size
        print(f"  ✓ {rel} ({p.stat().st_size/1e9:.2f} GB)", flush=True)

    (dest_root / "_MANIFEST.json").write_text(
        json.dumps({"freed_from": str(D), "files": manifest,
                    "checked_at": time.strftime("%F %T")}, ensure_ascii=False, indent=1),
        encoding="utf-8")

    freed = 0
    for p, _ in files:
        n = p.stat().st_size
        p.unlink()
        freed += n
    print(f"\n备份 {copied/1e9:.1f} GB → {dest_root}")
    print(f"释放 {freed/1e9:.1f} GB（D 盘）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
