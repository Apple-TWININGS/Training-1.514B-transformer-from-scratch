"""用 Python 打 tar（bsdtar 处理不了中文路径），保留相对路径，供 019 解包 OCR。"""
from __future__ import annotations

import pathlib
import tarfile
import time

ROOT = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027")
LIST = pathlib.Path(r"D:\my_projects\_dsh_gpu\_ocr_upload.txt")
TAR = pathlib.Path(r"D:\_ocr_bundle.tar")

rels = [x.strip() for x in LIST.read_text(encoding="utf-8").splitlines() if x.strip()]
print(f"{len(rels)} 本")

if TAR.exists():
    TAR.unlink()

t0 = time.time()
miss = 0
with tarfile.open(TAR, "w", format=tarfile.PAX_FORMAT) as tf:
    for i, rel in enumerate(rels, 1):
        p = ROOT / rel
        if not p.is_file():
            miss += 1
            continue
        tf.add(p, arcname=rel)
        if i % 100 == 0:
            print(f"  {i}/{len(rels)} · {TAR.stat().st_size/1e9:.2f} GB · "
                  f"{(time.time()-t0)/60:.1f} min", flush=True)

sz = TAR.stat().st_size / 1e9
print(f"完成 {sz:.2f} GB · 缺 {miss} · {(time.time()-t0)/60:.1f} 分钟")
print(f"按 3 MB/s 上传预计 {sz*1024/3:.0f} 分钟")
