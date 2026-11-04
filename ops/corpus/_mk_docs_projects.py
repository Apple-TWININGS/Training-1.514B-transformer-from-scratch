# -*- coding: utf-8 -*-
"""扫用户自有项目 → 三个 profile 的 jsonl.gz（零版权，风格源）

  camel_astro   D:\\my_projects\\camel\\**            （天体物理，补物理）
  my_code       *.py/.sh/.ps1/.c/.h/.cpp/.cu/.jl/.rs/.go/.java/.ts/.js/.sql/.toml
  my_docs       *.md/.tex/.bib/.ipynb/.rst

排除（交接文档第二节要求 + 安全）：
  - 所有以 `_` 开头的顶层目录（_audit/_backup/_lesson/_dsh_gpu/_pdf_md/_skypile_transfer …）
  - .git / node_modules / site-packages / __pycache__ / .venv / venv / dist / build
  - 文件名含 env/secret/credential/passwd/token/key 的（防止把 gpu.env 之类塞进语料）
  - 二进制扩展名、>2 MB 的单文件（避免把数据 dump 当代码）

去重：归一化（去多余空白）后 blake2b-64 精确哈希。
"""
from __future__ import annotations

import gzip
import hashlib
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(r"D:\my_projects")
OUT = pathlib.Path(r"D:\my_projects\_stage_projects")
OUT.mkdir(exist_ok=True)

SKIP_DIRS = {".git", "node_modules", "site-packages", "__pycache__", ".venv", "venv",
             "dist", "build", ".pytest_cache", ".mypy_cache", "htmlcov", ".idea"}
SKIP_NAME = re.compile(r"(env$|env\.|secret|credential|passwd|password|token|\.key$|\.pem$|\.p12$)",
                       re.I)
MAX_BYTES = 2 * 1024 * 1024

CODE_EXT = {".py", ".sh", ".ps1", ".c", ".h", ".cpp", ".cu", ".jl", ".rs", ".go",
            ".java", ".ts", ".js", ".sql", ".toml", ".cmake"}
DOC_EXT = {".md", ".tex", ".bib", ".ipynb", ".rst"}


def norm(t: str) -> str:
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def walk(base: pathlib.Path, skip_top: set | None = None):
    for p in base.rglob("*"):
        if not p.is_file():
            continue
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        rel = p.relative_to(ROOT).parts
        #: 2026-10-26：`camel/` 单独成 profile（camel_astro），
        #: my_code / my_docs 里必须排除，否则同一份 md 进两个 profile ——
        #: 联合闸实测 camel_astro × my_docs 143 对、containment 28.6%（maxJ 1.0）。
        if skip_top and rel and rel[0] in skip_top:
            continue
        if any(part.startswith("_") for part in rel[:-1]):
            continue
        if any(part.startswith(".") for part in rel[:-1]):
            continue
        yield p


def build(profile: str, exts: set, base: pathlib.Path, min_chars: int, skip_top: set | None = None):
    seen = set()
    docs, dup, skipped = [], 0, 0
    for p in walk(base, skip_top):
        if p.suffix.lower() not in exts:
            continue
        if SKIP_NAME.search(p.name):
            skipped += 1
            continue
        try:
            if p.stat().st_size > MAX_BYTES:
                skipped += 1
                continue
            text = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            skipped += 1
            continue
        text = norm(text)
        if len(text) < min_chars:
            skipped += 1
            continue
        h = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
        if h in seen:
            dup += 1
            continue
        seen.add(h)
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        docs.append({"source": f"{profile}:{rel}", "text": text})

    out = OUT / f"{profile}.jsonl.gz"
    with gzip.open(out, "wt", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    chars = sum(len(d["text"]) for d in docs)
    print(f"{profile:11s} docs={len(docs):5d} dup={dup:4d} skip={skipped:4d} "
          f"chars={chars:10,d} gz={out.stat().st_size/1e6:6.2f} MB")
    return len(docs), chars


if __name__ == "__main__":
    tot = 0
    for prof, exts, base, mc, skip in [
        ("camel_astro", CODE_EXT | DOC_EXT, ROOT / "camel", 300, None),
        ("my_code", CODE_EXT, ROOT, 200, {"camel"}),
        ("my_docs", DOC_EXT, ROOT, 300, {"camel"}),
    ]:
        n, c = build(prof, exts, base, mc, skip)
        tot += c
    print(f"TOTAL chars {tot:,}  ≈ {tot*0.55/1e6:.1f}M token (粗估)")
