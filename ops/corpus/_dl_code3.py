# -*- coding: utf-8 -*-
"""代码补料（防 OOM 版）：每 5000 个文件重建一次流式迭代器

datasets 的长流有内存累积，跑到 ~9000 文件就被 OOM 杀掉。
这里按 offset 分段：每段都新建 ds 迭代器、跳过 offset、只取 CHUNK 个，
然后丢弃 ds 重新来过。内存始终是一个 chunk 的量级。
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
LANGS = ["python", "javascript", "typescript", "java", "cpp"]
TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 1_200_000_000
CHUNK = 4000


def ok(code):
    if len(code) < 800 or len(code) > 200_000:
        return False
    lines = code.count("\n")
    if lines < 20:
        return False
    if len(code) / max(1, lines) > 200:
        return False
    return any(k in code for k in ("def ", "function ", "class ", "public ", "func "))


def main():
    chars, ndoc, per = 0, 0, {}
    out = OUT / "code_extra.jsonl.gz"
    fo = gzip.open(out, "wt", encoding="utf-8")
    for lg in LANGS:
        offset, n = 0, 0
        while chars < TARGET:
            try:
                ds = load_dataset("bigcode/starcoderdata", data_dir=lg,
                                  split="train", streaming=True)
            except Exception as e:  # noqa: BLE001
                print(f"[{lg}] 失败 {type(e).__name__}: {str(e)[:120]}", flush=True)
                break
            got = 0
            for i, ex in enumerate(ds):
                if i < offset:
                    continue
                code = ex.get("content") or ""
                if ok(code):
                    fo.write(json.dumps({"source": "sc:" + lg + ":" + str(ex.get("max_stars_repo_name", "")),
                                         "language": lg, "text": code},
                                        ensure_ascii=False) + "\n")
                    chars += len(code)
                    n += 1
                    ndoc += 1
                    got += 1
                if got >= CHUNK or chars >= TARGET:
                    break
            fo.flush()
            offset += CHUNK
            print(f"  {lg} offset={offset} · 本段 {got} · 总 {chars/1e6:.0f}M 字符", flush=True)
            del ds
            if got == 0:
                break
        per[lg] = n
        print(f"[{lg}] 完成 {n} 文件", flush=True)
    fo.close()
    print(f"完成 {ndoc} 文件 · {chars:,} 字符 · {per} · {out.stat().st_size/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
