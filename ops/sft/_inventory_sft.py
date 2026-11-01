#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""盘点三个地方的 SFT 资产：仓库 docs/sft、小模型语料、E 盘 _SFT_20261027。

用户口径（2026-10-30）：「SFT 资产 应该还有那些臂的训练数据和 E 盘的问答数据集吧」
—— 所以不能只看我这两天新造的 33 条，得把散在各处的都摸清。

做法
----
对每个 `.jsonl` / `.json`：
  · 记文件大小；
  · 抽样前 200 行判断 schema（`prompt/answer` / `q/a` / `messages` / `{"sft": [...]}` / 纯文本）；
  · 能数的就数总条数（大文件只按 2 MB 采样估速率再外推，避免扫几个 GB）。
产物
----
    docs/sft/_inventory.md
    docs/sft/_inventory.json
"""
from __future__ import annotations

import json
import pathlib

ROOTS = [
    pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs"),
    pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\小模型语料"),
    pathlib.Path(r"E:\BaiduNetdiskDownload\_SFT_20261027"),
]
OUT_MD = pathlib.Path("docs/sft/_inventory.md")
OUT_JSON = pathlib.Path("docs/sft/_inventory.json")
SAMPLE_BYTES = 2 * 1024 * 1024


def peek_lines(path: pathlib.Path, max_lines: int = 200) -> tuple[list[str], int]:
    """读前 max_lines 行 + 这 max_lines 行的字节数（用来外推总条数）。"""
    lines: list[str] = []
    nbytes = 0
    try:
        with open(path, "rb") as f:
            for _ in range(max_lines):
                ln = f.readline()
                if not ln:
                    break
                nbytes += len(ln)
                lines.append(ln.decode("utf-8", "replace"))
    except OSError:
        pass
    return lines, nbytes


def schema_of(first: str) -> str:
    s = first.strip()
    if not s:
        return "空"
    if not s.startswith("{"):
        return "纯文本"
    try:
        d = json.loads(s)
    except json.JSONDecodeError:
        return "行不是合法 JSON"
    if not isinstance(d, dict):
        return f"{type(d).__name__}"
    keys = set(d)
    if "sft" in keys:
        return "混合包 {sft:[...]}"
    if {"prompt", "answer"} <= keys:
        return "prompt/answer"
    if {"q", "a"} <= keys:
        return "q/a"
    if "messages" in keys:
        return "messages"
    if {"question", "answer"} <= keys:
        return "question/answer"
    if {"instruction", "output"} <= keys:
        return "instruction/output"
    return "其它键：" + ",".join(sorted(keys)[:5])


def main() -> int:
    rows = []
    for root in ROOTS:
        if not root.is_dir():
            rows.append({"root": str(root), "file": "(目录不存在)", "mb": 0, "n": 0, "schema": "-"})
            continue
        for p in sorted(root.rglob("*")):
            if p.suffix.lower() not in (".jsonl", ".json"):
                continue
            if not p.is_file():
                continue
            size = p.stat().st_size
            if size == 0:
                continue
            lines, nbytes = peek_lines(p)
            schema = schema_of(lines[0]) if lines else "空"
            if size <= SAMPLE_BYTES or nbytes == 0:
                n = len(lines)
            else:  # 外推
                n = int(len(lines) * size / max(nbytes, 1))
            rows.append({"root": root.name, "path": str(p), "file": str(p.relative_to(root)),
                         "mb": round(size / 1e6, 2), "n": n, "schema": schema})

    rows.sort(key=lambda r: -r["mb"])
    OUT_JSON.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    lines = ["# SFT 资产盘点（2026-10-30）", "",
             "三个来源：仓库 `docs/`、`小模型语料/`、`E:\\BaiduNetdiskDownload\\_SFT_20261027`。",
             f"共 {len(rows)} 个文件；条数带 ~ 的是按 2 MB 采样外推的。", "",
             "| 来源 | 文件 | 大小 MB | 条数 | schema |", "|---|---|---|---|---|"]
    tot_mb = 0.0
    for r in rows:
        if r["file"] == "(目录不存在)":
            lines.append(f"| {r['root']} | 目录不存在 | 0 | 0 | - |")
            continue
        tot_mb += r["mb"]
        lines.append(f"| {r['root']} | `{r['file']}` | {r['mb']:.2f} | {r['n']:,} | {r['schema']} |")
    lines += ["", f"合计 **{tot_mb:.1f} MB**", ""]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")

    print(f"{len(rows)} 个文件 · {tot_mb:.1f} MB → {OUT_MD}")
    for r in rows[:25]:
        print(f"  {r['mb']:>7.2f} MB  {r['n']:>9,} 条  {r['schema']:<22} {r['file'][:60]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
