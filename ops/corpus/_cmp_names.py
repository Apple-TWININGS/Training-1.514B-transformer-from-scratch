# -*- coding: utf-8 -*-
"""比对 019 / 002 的文件名清单：019 是 002 的子集 ⇒ 019 上这些目录可安全删。"""
from pathlib import Path


def load(p: Path) -> set[str]:
    return {ln.strip() for ln in p.read_text(encoding="utf-8-sig", errors="replace").splitlines() if ln.strip()}


a = load(Path(r"D:\_n019.txt"))
b = load(Path(r"D:\_n002.txt"))
print("019 文件", len(a), "/ 002 文件", len(b))
only = sorted(a - b)
print("019 独有", len(only))
for x in only[:60]:
    print("  ", x)
Path(r"D:\_only019.txt").write_text("\n".join(only), encoding="utf-8")
