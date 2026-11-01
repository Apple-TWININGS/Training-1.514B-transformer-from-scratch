# -*- coding: utf-8 -*-
"""把 E 盘备份里"还要用、但不属于我们训练产出"的权重**搬回 D 盘**，并只清理临时 checkpoint。

用户口径（原话）：
    - 参考模型权重 / 外部基线 HF 权重 / lesson L1–L5 / Qwen0.5B —— "还要用，搬回 D"；
    - 跑测临时 checkpoint —— "可以清理"；
    - 其余（250M 臂扫描）留在 E 备档，不动。

规则同前：目标已存在且大小一致就跳过；搬完逐个核对字节数；任何不一致就报错不删。
"""
from __future__ import annotations

import json
import pathlib
import shutil
import time

E_BACKUP = pathlib.Path(r"E:\backup\D-cleanup-2026-10-20")
D = pathlib.Path("D:/my_projects")
#: 搬回来的四组（相对路径按备份目录的结构）
RESTORE = [
    "_refmodels",
    "_sft250m/hf",
    "_local_models/Qwen2.5-0.5B-Instruct",
]
RESTORE_FILES = ["_sft250m/lesson/L1.pt", "_sft250m/lesson/L2.pt", "_sft250m/lesson/L3.pt",
                 "_sft250m/lesson/L4.pt", "_sft250m/lesson/L5.pt"]
#: 只清理这一组（临时跑测 checkpoint）
JUNK_DIR = "Training-a-transformer-from-scratch/checkpoints/runs"


def main() -> int:
    copied, skipped = 0, 0
    for rel in RESTORE:
        src = E_BACKUP / rel
        if not src.is_dir():
            print(f"· 跳过（备份里没有）：{rel}")
            continue
        for p in src.rglob("*"):
            if not p.is_file() or p.suffix not in (".pt", ".safetensors", ".json"):
                continue
            dst = D / rel / p.relative_to(src)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.is_file() and dst.stat().st_size == p.stat().st_size:
                skipped += 1
                continue
            shutil.copy2(p, dst)
            if dst.stat().st_size != p.stat().st_size:
                print(f"✗ 大小不符：{dst}")
                return 1
            copied += p.stat().st_size
            print(f"  ✓ 搬回 {rel}/{p.relative_to(src)} ({p.stat().st_size/1e9:.2f} GB)", flush=True)

    for rel in RESTORE_FILES:
        p = E_BACKUP / rel
        dst = D / rel
        if not p.is_file():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_file() and dst.stat().st_size == p.stat().st_size:
            skipped += 1
            continue
        shutil.copy2(p, dst)
        if dst.stat().st_size != p.stat().st_size:
            print(f"✗ 大小不符：{dst}")
            return 1
        copied += p.stat().st_size
        print(f"  ✓ 搬回 {rel} ({p.stat().st_size/1e9:.2f} GB)", flush=True)

    #: 只清理临时 checkpoint
    junk = E_BACKUP / JUNK_DIR
    freed = 0
    if junk.is_dir():
        for p in junk.glob("*.pt"):
            n = p.stat().st_size
            p.unlink()
            freed += n
    print(f"\n搬回 {copied/1e9:.1f} GB（跳过 {skipped} 个已存在）")
    print(f"清理临时 checkpoint {freed/1e9:.1f} GB")
    (E_BACKUP / "_RESTORE_LOG.json").write_text(json.dumps(
        {"restored_at": time.strftime("%F %T"), "restored_bytes": copied,
         "cleaned_temp_checkpoints_bytes": freed,
         "kept_on_e": "_sft250m/sft250m-r*.pt（250M 臂扫描，20.8 GB 备档）"},
        ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
