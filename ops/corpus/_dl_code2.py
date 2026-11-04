# -*- coding: utf-8 -*-
"""代码补料：bigcode/starcoderdata，流式写盘（b1b 无卡只有 2 GiB，不能攒内存）"""
import gzip
import json
import os
import pathlib
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "/root/hf")
from datasets import load_dataset  # noqa: E402

OUT = pathlib.Path("/root/autodl-tmp/_stage_code")
OUT.mkdir(parents=True, exist_ok=True)
LANGS = ["python", "javascript", "typescript", "java", "cpp"]
TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 1_200_000_000


def ok(code: str) -> bool:
    if len(code) < 800 or len(code) > 200_000:
        return False
    lines = code.count("\n")
    if lines < 20:
        return False
    if len(code) / max(1, lines) > 200:
        return False
    return any(k in code for k in ("def ", "function ", "class ", "public ", "func "))


def main():
    chars, per, ndoc = 0, {}, 0
    out = OUT / "code_extra.jsonl.gz"
    fo = gzip.open(out, "wt", encoding="utf-8")
    for lg in LANGS:
        try:
            ds = load_dataset("bigcode/starcoderdata", data_dir=lg,
                              split="train", streaming=True)
        except Exception as e:  # noqa: BLE001
            print(f"[{lg}] 失败 {type(e).__name__}: {str(e)[:120]}", flush=True)
            continue
        n = 0
        for ex in ds:
            code = ex.get("content") or ""
            if not ok(code):
                continue
            fo.write(json.dumps({"source": "sc:" + lg + ":" + str(ex.get("max_stars_repo_name", "")),
                                 "language": lg, "text": code}, ensure_ascii=False) + "\n")
            chars += len(code)
            n += 1
            ndoc += 1
            if n % 3000 == 0:
                print(f"  {lg} {n} · 总 {chars/1e6:.0f}M 字符", flush=True)
            if chars >= TARGET:
                break
        per[lg] = n
        print(f"[{lg}] 完成 {n} 文件", flush=True)
        if chars >= TARGET:
            break
    fo.close()
    print(f"完成 {ndoc} 文件 · {chars:,} 字符 · {per} · {out.stat().st_size/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
