# -*- coding: utf-8 -*-
"""扫 `D:\\my_projects` 下所有项目，看哪些能进训练（代码 / 知识 / 数据）。

只做**元数据统计**（大小、扩展名），不读内容 —— 先把候选缩小，再对少数目录抽文本。
跳过 `.git / node_modules / .venv / __pycache__ / *weights*`，并按时间与文件数设上限。

产出：
    docs/素材盘点-全盘.md
    ops/_scan_d_projects.json
"""
from __future__ import annotations

import collections
import json
import os
import pathlib
import time

ROOT = pathlib.Path(r"D:\my_projects")
SKIP = {".git", "node_modules", "__pycache__", ".venv", "venv", ".next", "dist", "build",
        ".mypy_cache", ".pytest_cache", "site-packages"}
GROUPS = {
    "code": {".py", ".c", ".cc", ".cpp", ".h", ".hpp", ".java", ".go", ".rs", ".js", ".ts",
             ".tsx", ".jsx", ".cs", ".rb", ".php", ".swift", ".kt", ".scala", ".m", ".jl"},
    "doc": {".md", ".txt", ".docx", ".pdf", ".rst", ".tex", ".html", ".htm"},
    "data": {".jsonl", ".json", ".parquet", ".csv", ".tsv", ".bin", ".npy", ".npz"},
    "weight": {".pt", ".pth", ".safetensors", ".ckpt", ".onnx", ".gguf"},
}
TIME_LIMIT = 240.0
MAX_FILES = 500_000


def group_of(ext: str) -> str:
    for g, exts in GROUPS.items():
        if ext in exts:
            return g
    return "other"


def main() -> int:
    t0 = time.time()
    stats: dict[str, dict[str, dict]] = {}
    n_files = 0
    for top in sorted(ROOT.iterdir()):
        if not top.is_dir():
            continue
        name = top.name
        if name in SKIP or name.startswith("."):
            continue
        agg = collections.defaultdict(lambda: {"files": 0, "bytes": 0})
        for dirpath, dirnames, filenames in os.walk(top):
            dirnames[:] = [d for d in dirnames if d not in SKIP and not d.startswith(".")]
            for fn in filenames:
                n_files += 1
                if n_files > MAX_FILES or time.time() - t0 > TIME_LIMIT:
                    break
                ext = os.path.splitext(fn)[1].lower()
                g = group_of(ext)
                try:
                    size = os.path.getsize(os.path.join(dirpath, fn))
                except OSError:
                    continue
                agg[g]["files"] += 1
                agg[g]["bytes"] += size
            if n_files > MAX_FILES or time.time() - t0 > TIME_LIMIT:
                break
        stats[name] = {g: dict(v) for g, v in agg.items()}

    rows = []
    for name, agg in stats.items():
        code = agg.get("code", {}).get("bytes", 0)
        doc = agg.get("doc", {}).get("bytes", 0)
        data = agg.get("data", {}).get("bytes", 0)
        w = agg.get("weight", {}).get("bytes", 0)
        rows.append({"dir": name, "code_mb": code / 1e6, "doc_mb": doc / 1e6,
                     "data_mb": data / 1e6, "weight_mb": w / 1e6,
                     "code_files": agg.get("code", {}).get("files", 0),
                     "doc_files": agg.get("doc", {}).get("files", 0),
                     "data_files": agg.get("data", {}).get("files", 0)})
    rows.sort(key=lambda r: -(r["code_mb"] + r["doc_mb"] + r["data_mb"]))

    pathlib.Path("ops/_scan_d_projects.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    md = ["# D 盘项目盘点（可训练资产）", "",
          f"扫描 {len(rows)} 个顶层目录 · {n_files:,} 个文件 · 用时 {time.time()-t0:.0f}s", "",
          "| 目录 | 代码 MB | 文档 MB | 数据 MB | 权重 MB | 有价值的文件数 |",
          "|---|---:|---:|---:|---:|---:|"]
    for r in rows[:30]:
        if r["code_mb"] + r["doc_mb"] + r["data_mb"] < 0.5:
            continue
        md.append(f"| {r['dir']} | {r['code_mb']:.1f} | {r['doc_mb']:.1f} | "
                  f"{r['data_mb']:.1f} | {r['weight_mb']:.0f} | "
                  f"{r['code_files']+r['doc_files']+r['data_files']:,} |")
    pathlib.Path("docs/素材盘点-全盘.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:36]))
    print(f"\n→ docs/素材盘点-全盘.md · ops/_scan_d_projects.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
