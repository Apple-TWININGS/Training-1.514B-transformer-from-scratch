# -*- coding: utf-8 -*-
"""把 E 盘归档区里**值得对话**的权重复制回 D 盘（用户要求：都是当初 D 盘吃紧搬过去的）。

## 为什么用复制而不是移动
E 盘那份留着当**备份**（同一块机器上两块盘，多一份是便宜的保险）；
页面与所有工具都是"先找 D 盘、找不到再回落 E 盘"⇒ D 盘有副本之后自动变"本机"态，
加载快、也不用再依赖那块盘。

## 复制哪些（可对话 = 做过 SFT 的臂；E 盘上正好只有这两类）
  · `E:\\模型权重备份\\XL\\*.pt`    —— 336M BPE 的 SFT 臂
  · `E:\\模型权重备份\\*.pt`        —— 250M char 的 SFT 臂（r4c / r13b–r19b 等，用户常聊的那批）
跳过：目录、非 .pt、以及 D 盘已存在且**大小相同**的（不重复搬）。

## 判据（不是"复制了几个"）
逐文件比**字节数**：一致才算成功；不一致的列出来。另外打印盘余量前后。
"""
from __future__ import annotations

import pathlib
import shutil
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DST = pathlib.Path(r"D:\my_projects\_sft250m")
SRC_DIRS = [pathlib.Path(r"E:\模型权重备份\XL"), pathlib.Path(r"E:\模型权重备份")]


def gb(n: float) -> float:
    return n / 2**30


items: list[tuple[pathlib.Path, pathlib.Path]] = []
seen: set[str] = set()
for d in SRC_DIRS:
    if not d.is_dir():
        continue
    for p in sorted(d.glob("*.pt")):
        if p.name in seen:
            continue
        seen.add(p.name)
        items.append((p, DST / p.name))

total = sum(p.stat().st_size for p, _ in items if p.is_file())
todo = [(s, t) for s, t in items
        if not (t.is_file() and t.stat().st_size == s.stat().st_size)]
todo_gb = sum(s.stat().st_size for s, _ in todo)

f0 = shutil.disk_usage("D:\\").free
print(f"E 盘可对话的臂：{len(items)} 个 · {gb(total):.1f} GB")
print(f"其中 D 盘还没有的：{len(todo)} 个 · {gb(todo_gb):.1f} GB")
print(f"D 盘现在剩 {gb(f0):.1f} GB ⇒ 复制完约剩 {gb(f0 - todo_gb):.1f} GB")
if todo_gb > f0 - 1e9 * 10:
    print("✗ D 盘余量不足 10GB 缓冲，停止（先腾盘）")
    raise SystemExit(1)

print()
ok, bad = 0, []
for s, t in todo:
    print(f"  复制 {s.name}  {gb(s.stat().st_size):.2f} GB ...", end="", flush=True)
    shutil.copy2(s, t)
    same = t.is_file() and t.stat().st_size == s.stat().st_size
    print(" ✓" if same else f" ✗ 目标 {t.stat().st_size if t.is_file() else 0} ≠ 源 {s.stat().st_size}")
    if same:
        ok += 1
    else:
        bad.append(s.name)

f1 = shutil.disk_usage("D:\\").free
print()
print(f"结果：成功 {ok}/{len(todo)} · 失败 {bad}")
print(f"D 盘：{gb(f0):.1f} → {gb(f1):.1f} GB（用掉 {gb(f0 - f1):.1f} GB）")

print()
print("D 盘 _sft250m 现在有什么（按大小）：")
allp = sorted(DST.glob("*.pt"), key=lambda p: -p.stat().st_size)
print(f"  共 {len(allp)} 个 .pt · {gb(sum(p.stat().st_size for p in allp)):.1f} GB")
for p in allp[:40]:
    print(f"    {p.name:<28} {gb(p.stat().st_size):5.2f} GB")
