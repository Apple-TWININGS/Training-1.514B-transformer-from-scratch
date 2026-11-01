# -*- coding: utf-8 -*-
"""检查本地所有 `.pt` 是否**真的能加载**（不是只看文件大小）。

背景：`M500L_S2.pt` 大小和远端一致（2,038,807,868 B），但 `zipfile.is_zipfile` 为 False、
`torch.load` 报 "failed finding central directory" —— 说明它是**截断/半截文件**，
而这种文件在页面上会显示成"可点"，点下去才炸。`_load_state` 里已有的 zip 检查正是为此。

用法：python ops/verify_ckpts.py [--fix-plan]
"""
from __future__ import annotations

import pathlib
import sys
import zipfile

R = pathlib.Path(__file__).resolve().parent.parent


def main() -> int:
    rows = []
    for p in sorted((R / "checkpoints").rglob("*.pt")):
        ok_zip = zipfile.is_zipfile(p)
        rows.append((p.relative_to(R).as_posix(), p.stat().st_size / 1e9, ok_zip))
    bad = [r for r in rows if not r[2]]
    print(f"扫描 {len(rows)} 个权重：完好 {len(rows)-len(bad)} · **损坏/截断 {len(bad)}**")
    for name, gb, _ in bad:
        print(f"  ✗ {name} · {gb:.2f} GB")
    if bad:
        print("\n处理建议：")
        for name, _, _ in bad:
            print(f"  · {name}：远端若还在 → 重拉；远端已删 → 用原配方重训（10 分钟）")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
