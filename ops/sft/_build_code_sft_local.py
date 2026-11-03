"""在本机抽 D 盘自己的仓库里的「docstring → 函数」对（不用上传）。

为什么优先用自己仓库：
  · 真实项目结构（多文件/有 import/有注释），不是 LeetCode 单函数
  · 已经进过 `my_code` 的那部分说明质量过了一道
  · 不用传 82 KB/s 的慢链路

    py _build_code_sft_local.py --roots D:\\my_projects --out docs/sft/buckets_final4/sft_code_repo.jsonl
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1].parent))
from ops.sft._build_code_sft import extract  # noqa: E402  复用同一套抽取逻辑

SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".mypy_cache",
             ".pytest_cache", "site-packages", "build", "dist", ".ruff_cache"}


def iter_py(roots: list[pathlib.Path]):
    for root in roots:
        if not root.is_dir():
            continue
        for p in root.rglob("*.py"):
            if any(x in p.parts for x in SKIP_DIRS):
                continue
            if p.stat().st_size > 400_000:
                continue
            yield p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", default=[r"D:\my_projects"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--max", type=int, default=40000)
    a = ap.parse_args()

    roots = [pathlib.Path(r) for r in a.roots]
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    n_file = n_item = 0
    seen: set[str] = set()
    per_repo: dict[str, int] = {}
    with open(out, "w", encoding="utf-8") as fh:
        for p in iter_py(roots):
            n_file += 1
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            repo = p.relative_to(p.anchor).parts[2] if len(p.parts) > 3 else "?"
            for r in extract(text, str(p.relative_to(p.parent))):
                key = hashlib.md5((re.sub(r"\s+", "", r["prompt"]) + r["answer"]).encode()).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                r["source"] = f"own_repo:{repo}"
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                n_item += 1
                per_repo[repo] = per_repo.get(repo, 0) + 1
                if n_item >= a.max:
                    break
            if n_item >= a.max:
                break

    lens = []
    for line in open(out, encoding="utf-8"):
        lens.append(len(json.loads(line)["answer"]))
    lens.sort()
    p50 = lens[len(lens) // 2] if lens else 0
    print(f"扫 {n_file:,} 个 .py → 抽出 **{n_item:,}** 条 · 代码长度 p50 {p50} 字符")
    print("  按仓库:", dict(sorted(per_repo.items(), key=lambda x: -x[1])[:10]))
    print(f"→ {out} ({out.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
