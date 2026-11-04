#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""只打「代码 + 配置 + 文档」，把权重/语料/截图排除 —— 给 051 传过去用。

为什么不用前面那个 8.4 GB 的包：`ops/` 里有 763 MB、`docs/` 1.5 GB（截图、pdf、bin、jsonl 混在一起），
上传通道只有 ~1 MB/s，8.4 GB 要两个多小时。051 要的是**能跑的代码**，不是这些产物。

规则：只收 .py/.sh/.ps1/.yaml/.yml/.toml/.cfg/.md/.json（且 < 3 MB），跳过 __pycache__/node_modules/.git。
"""
from __future__ import annotations

import pathlib
import tarfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT.parent / "repo_slim.tgz"
DIRS = ["ops", "researcher", "tests", "docs"]
EXTS = {".py", ".sh", ".ps1", ".yaml", ".yml", ".toml", ".cfg", ".md", ".json", ".cmd"}
SKIP_PARTS = {"__pycache__", ".git", "node_modules", ".ipynb_checkpoints"}
MAX_BYTES = 3 * 1024 * 1024


def main() -> int:
    files: list[pathlib.Path] = []
    for d in DIRS:
        base = ROOT / d
        if not base.is_dir():
            continue
        for p in base.rglob("*"):
            if not p.is_file():
                continue
            if any(part in SKIP_PARTS for part in p.parts):
                continue
            if p.suffix.lower() not in EXTS:
                continue
            try:
                if p.stat().st_size > MAX_BYTES:
                    continue
            except OSError:
                continue
            files.append(p)
    for f in ("config-1_5b.yaml", "pyproject.toml", "README.md", ".gitignore"):
        p = ROOT / f
        if p.is_file():
            files.append(p)

    with tarfile.open(OUT, "w:gz") as tf:
        for p in sorted(set(files)):
            tf.add(p, arcname=str(p.relative_to(ROOT)))
    print(f"{len(set(files))} 个文件 · {OUT.stat().st_size / 1024 / 1024:.1f} MB → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
