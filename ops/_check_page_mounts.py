# -*- coding: utf-8 -*-
"""直接问 `webchat.py` 自己：这些臂现在是什么状态（ok / arch / pend）？

为什么不看截图猜：按钮有三种态 ——
    ok   = 权重在本机 D 盘，直接可点
    arch = 权重在 E 盘归档区（**可点，首次加载慢一点**）
    pend = 本机没有（灰掉，点不了）
截图分不出 arch 和 pend（都是"看起来不一样"），而这决定了要不要"重新挂载"。

顺带把"名字不在 MODELS 里"这种单独报出来 —— 那种情况点不了与磁盘无关。
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
P = pathlib.Path(r"D:\my_projects\_dsh_gpu\webchat.py")
spec = importlib.util.spec_from_file_location("webchat_probe", P)
wc = importlib.util.module_from_spec(spec)
sys.modules["webchat_probe"] = wc
spec.loader.exec_module(wc)          #: 有 __main__ 守卫，import 不会起服务器

print(f"MODELS 共 {len(wc.MODELS)} 条臂")
for name in ("ARCHIVE", "ARCHIVES", "_ARCHIVE_ROOTS"):
    if hasattr(wc, name):
        print(f"  {name} = {getattr(wc, name)}")
import inspect
print(f"  find_archived 签名: {inspect.signature(wc.find_archived)}")
try:
    src = inspect.getsource(wc.find_archived)
    print("  --- find_archived 源码 ---")
    for line in src.splitlines()[:18]:
        print("   ", line)
except OSError:
    pass

print()
print("=" * 100)
print("被框住的那批（按名字片段筛）")
print("=" * 100)
PATS = ("v3", "v0", "v1lr", "v4xl", "xlv7", "xlv9", "place", "kao")
rows = []
for k, v in wc.MODELS.items():
    if not any(x in k.lower() for x in PATS):
        continue
    path = v[1]
    st = wc._load_state(path)
    arch = wc.find_archived(path.name) if hasattr(path, "name") else None
    rows.append((k, st, str(path), arch))
for k, st, path, arch in sorted(rows, key=lambda r: r[1]):
    mark = {"ok": "✓ 本机", "arch": "◆ E盘归档", "pend": "✗ 找不到"}[st]
    extra = f"  → 归档命中 {arch}" if arch else ""
    print(f"  {k:<18} {mark:<9} {path}{extra}")

print()
print("=" * 100)
print("汇总")
print("=" * 100)
from collections import Counter
c = Counter(wc._load_state(v[1]) for v in wc.MODELS.values())
print(f"  全部 {len(wc.MODELS)} 条：ok={c.get('ok',0)} · arch={c.get('arch',0)} · pend={c.get('pend',0)}")
print("  --- 找不到的那些（pend）---")
for k, v in wc.MODELS.items():
    if wc._load_state(v[1]) == "pend":
        print(f"    {k:<18} {v[1]}")
