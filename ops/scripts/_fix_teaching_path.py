"""让 `teaching/build_corpus.py` 也能直接跑（不必用 -m）。

问题：它 `from data.build_corpus import main`，但 `python teaching/build_corpus.py`
会把 `sys.path[0]` 设成 `teaching/`，于是 import 失败。加一段 sys.path 注入即可。
"""
from __future__ import annotations

import ast
import pathlib

P = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\teaching\build_corpus.py")
src = P.read_text(encoding="utf-8")

GUARD = '''import sys
from pathlib import Path as _Path
#: 直接 `python teaching/build_corpus.py` 时，sys.path[0] 是 teaching/，
#: 导致 `from data.build_corpus import ...` 失败。把仓库根插到最前面即可。
_ROOT = _Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

'''
if "_ROOT = _Path(__file__)" in src:
    print("已处理过")
    raise SystemExit(0)

lines = src.splitlines(keepends=True)
pos = 0
for i, ln in enumerate(lines):
    if ln.startswith(("import ", "from ")) or ln.strip() in ("", '"""') or ln.lstrip().startswith("#"):
        pos = i + 1
        continue
    break

new = "".join(lines[:pos]) + "\n" + GUARD + "".join(lines[pos:])
ast.parse(new)
P.write_text(new, encoding="utf-8")
print(f"✅ 已加 sys.path 注入（插入位置第 {pos+1} 行后）")
