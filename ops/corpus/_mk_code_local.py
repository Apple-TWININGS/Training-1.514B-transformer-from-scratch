# -*- coding: utf-8 -*-
"""本机代码语料收集（codeparrot 是脚本式数据集，新 datasets 不支持，改用本地）

扫 E:\\ 和 D:\\my_projects 的源码文件，过滤后打包成 code_extra.jsonl.gz。
排除：node_modules、site-packages、.git、build、dist、venv、缓存、minified。
"""
import gzip
import json
import pathlib
import re

OUT = pathlib.Path(r"D:\my_projects\_stage_code")
OUT.mkdir(exist_ok=True)
EXTS = {".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".c", ".cc", ".cpp", ".h", ".hpp",
        ".go", ".rs", ".rb", ".php", ".cs", ".kt", ".swift", ".scala", ".m", ".lua"}
SKIP = ("node_modules", "site-packages", ".git", "dist-packages", "__pycache__",
        "build", "dist", ".venv", "venv", "target", ".cache", "AppData", "Windows",
        "Program Files", "$Recycle.Bin", "System Volume Information", ".pnpm-store")
MAX_BYTES = 400_000


def ok(p: pathlib.Path) -> bool:
    return not any(s in p.parts for s in SKIP)


def main():
    roots = [pathlib.Path(r"E:\\"), pathlib.Path(r"D:\my_projects")]
    docs, seen, total = [], set(), 0
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if not ok(p) or p.suffix.lower() not in EXTS:
                continue
            try:
                if p.stat().st_size > MAX_BYTES or p.stat().st_size < 200:
                    continue
                code = p.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            lines = code.count("\n")
            if lines < 10:
                continue
            if len(code) / max(1, lines) > 200:
                continue
            h = hash(code[:2000])
            if h in seen:
                continue
            seen.add(h)
            docs.append({"source": f"local:{p.suffix}:{p.name}", "text": code})
            total += len(code)
        print(f"{root} 累计 {len(docs)} 文件 · {total/1e6:.1f}M 字符", flush=True)
    out = OUT / "code_extra.jsonl.gz"
    with gzip.open(out, "wt", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"完成 {len(docs)} 文件 · {total:,} 字符 · {out.stat().st_size/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
