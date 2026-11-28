# -*- coding: utf-8 -*-
"""在 002 上找 v8.3 时代『工具补课 14k』的数据包。"""
from __future__ import annotations

import json
import pathlib
import subprocess


def sh(cmd: str, limit: int = 2000) -> str:
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)
        return (r.stdout + r.stderr)[:limit]
    except Exception as ex:
        return f"ERR {ex}"


print("== /root/_analyze_v83.py ==")
print(sh("head -50 /root/_analyze_v83.py"))
print("== grep 工具补课 ==")
print(sh("grep -ril '工具补课' /root 2>/dev/null | head -5"))
print("== sft 目录 tool/patch 候选 ==")
print(sh("ls -lh /root/autodl-tmp/sft/ | grep -iE 'tool|patch|v83|v8_3' | head -25"))
print("== 全盘候选 ==")
print(sh("find /root/autodl-tmp -maxdepth 3 -iname '*tool*' | head -30"))
print("== 按大小找 ~14k 行文件（11-14/15 前后） ==")
for p in sorted(pathlib.Path("/root/autodl-tmp").rglob("*.jsonl"))[:0]:
    pass
cands = []
for p in pathlib.Path("/root/autodl-tmp").rglob("*.jsonl"):
    try:
        st = p.stat()
    except Exception:
        continue
    if 3_000_000 <= st.st_size <= 20_000_000 and 1731000000 <= st.st_mtime <= 1732000000:
        cands.append((p, st.st_size))
print("candidates:", [(str(p), round(s / 1e6, 1)) for p, s in cands[:20]])
