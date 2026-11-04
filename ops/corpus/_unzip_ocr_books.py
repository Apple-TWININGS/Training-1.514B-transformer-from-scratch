#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""解 OCR 书压缩包：**文件名是 GBK，且有个别超长文件名**（OSError: File name too long）。

处理
----
1. 用 cp437→gbk 还原中文名（Windows zip 的经典坑）；
2. 文件名清洗：去掉 `/ : * ? " < > |`，截断到 60 字符，避免超长；
3. 同名冲突加序号；解不出来的记日志跳过，不中断。
"""
from __future__ import annotations

import pathlib
import re
import sys
import zipfile

SRC = pathlib.Path("/root/autodl-tmp/corpus-v21/books_zh_src")
ZIP = SRC / "corpus_train (2).zip"
OUT = SRC / "unpacked"


def fix_name(name: str) -> str:
    raw = name.encode("cp437", errors="ignore")
    for enc in ("gbk", "utf-8", "big5"):
        try:
            name = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    name = re.sub(r'[\\/:*?"<>|]', "_", name)
    if not name.lower().endswith(".txt"):
        name += ".txt"
    stem = pathlib.Path(name).stem[:60]
    return stem + ".txt"


def main() -> int:
    if not ZIP.is_file():
        print("压缩包不存在:", ZIP)
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    n = bad = 0
    with zipfile.ZipFile(ZIP) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            try:
                data = z.read(info)
            except Exception as e:  # noqa: BLE001
                bad += 1
                print(f"  读失败 {info.filename[:30]}: {type(e).__name__}", flush=True)
                continue
            name = fix_name(info.filename.split("/")[-1])
            dst = OUT / name
            k = 1
            while dst.exists():
                dst = OUT / f"{pathlib.Path(name).stem}_{k}.txt"
                k += 1
            dst.write_bytes(data)
            n += 1
    print(f"解出 {n} 个 txt（失败 {bad}）→ {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
