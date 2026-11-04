# -*- coding: utf-8 -*-
"""补代码语料：从 codeparrot/github-code 流式抓 Python/JS/TS/Java/C++

目标：约 3–5 亿 token（1.2–2 GB 文本），过滤掉 minified / 超短 / 无函数体的文件。
输出 /root/autodl-tmp/_stage_code/code_extra.jsonl.gz
"""
import gzip
import json
import os
import pathlib
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from datasets import load_dataset  # noqa: E402

OUT = pathlib.Path("/root/autodl-tmp/_stage_code")
OUT.mkdir(parents=True, exist_ok=True)
LANGS = ["Python", "JavaScript", "TypeScript", "Java", "C++"]
TARGET_CHARS = int(sys.argv[1]) if len(sys.argv) > 1 else 1_500_000_000


def ok(code: str) -> bool:
    if len(code) < 800 or len(code) > 200_000:
        return False
    lines = code.count("\n")
    if lines < 20:
        return False
    avg = len(code) / max(1, lines)
    if avg > 200:            #: 压缩/一行流
        return False
    if "def " not in code and "function " not in code and "class " not in code \
            and "public " not in code and "fn " not in code:
        return False
    return True


def main():
    docs, chars, per_lang = [], 0, {}
    for lg in LANGS:
        try:
            ds = load_dataset("codeparrot/github-code", split="train",
                              streaming=True, languages=[lg])
        except Exception as e:  # noqa: BLE001
            print(f"[{lg}] 加载失败 {type(e).__name__}: {e}", flush=True)
            continue
        n = 0
        for ex in ds:
            code = ex.get("code") or ""
            if not ok(code):
                continue
            docs.append({"source": f"github:{lg}:{ex.get('repo_name','')}:{ex.get('path','')}",
                         "language": lg, "text": code})
            chars += len(code)
            n += 1
            if n % 2000 == 0:
                print(f"  {lg} {n} 文件 · 总 {chars/1e6:.0f}M 字符", flush=True)
            if chars >= TARGET_CHARS:
                break
        per_lang[lg] = n
        if chars >= TARGET_CHARS:
            break
    out = OUT / "code_extra.jsonl.gz"
    with gzip.open(out, "wt", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"完成 {len(docs)} 文件 · {chars:,} 字符 · {per_lang} · "
          f"{out.stat().st_size/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
