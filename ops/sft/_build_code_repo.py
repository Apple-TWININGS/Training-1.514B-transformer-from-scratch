# -*- coding: utf-8 -*-
"""用仓库里的真实代码造 SFT 样本（2026-11-14 20:05）

思路：不用「长得像代码的网页片段」，改用我们自己的 1,756 个 .py 文件里的真实函数。
每条样本 = (docstring/签名 作为题面, 完整函数源码 作为答案)，用 ast 抽取 + 去重。

产物：/root/autodl-tmp/sft/api_gen/code_repo.jsonl
"""
from __future__ import annotations

import ast
import collections
import hashlib
import io
import json
import os
import pathlib
import textwrap

ROOTS = [pathlib.Path("/root/repo")]
OUT = pathlib.Path("/root/autodl-tmp/sft/api_gen/code_repo.jsonl")
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", "site-packages",
             "checkpoints", "corpus", "docs", ".mypy_cache", ".pytest_cache", "tests"}
MAX_LINES = 60
MIN_LINES = 4

HEAD = ("用 Python 完成下面的题目。只输出代码，不要解释。\n"
        "题目：{q}\n签名：{sig}\n答：\n```python\n")


def iter_py():
    for root in ROOTS:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d.lower() not in SKIP_DIRS]
            for f in filenames:
                if f.endswith(".py"):
                    yield pathlib.Path(dirpath) / f


def main() -> int:
    rows, seen = [], set()
    stats = collections.Counter()
    for p in iter_py():
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except Exception:
            stats["解析失败"] += 1
            continue
        lines = src.splitlines()
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            span = (node.end_lineno or node.lineno) - node.lineno + 1
            if not (MIN_LINES <= span <= MAX_LINES):
                stats["长度不符"] += 1
                continue
            doc = ast.get_docstring(node)
            if not doc or len(doc.strip()) < 12:
                stats["无 docstring"] += 1
                continue
            args = [a.arg for a in node.args.args if a.arg not in ("self", "cls")]
            if not args and not node.args.vararg:
                stats["无参数"] += 1
                continue
            body_src = textwrap.dedent("\n".join(lines[node.lineno - 1: node.end_lineno]))
            h = hashlib.sha256(body_src.encode("utf-8")).hexdigest()
            if h in seen:
                stats["重复"] += 1
                continue
            seen.add(h)
            sig_line = f"def {node.name}({', '.join(a.arg for a in node.args.args)}):"
            q = "实现下面这个函数（Python）：" + doc.strip().splitlines()[0][:80]
            prompt = HEAD.format(q=q, sig=sig_line)
            rows.append({"prompt": prompt, "answer": body_src, "tag": "code_repo"})
            stats["收录"] += 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with io.open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(dict(stats))
    print(f"写出 {len(rows)} 条 → {OUT}（{OUT.stat().st_size/1024:.0f} KB）")
    for r in rows[:3]:
        print("---")
        print("Q:", r["prompt"].split("\n")[1][:90])
        print("A:", r["answer"].splitlines()[0][:80], "…",
              f"({len(r['answer'].splitlines())} 行)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
