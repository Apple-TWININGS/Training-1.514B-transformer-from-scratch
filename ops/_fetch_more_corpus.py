# -*- coding: utf-8 -*-
"""在数据机上补抓语料：**数学 + 新语言代码**，当时的目标是把 22.78B 推到 25B。

⚠️ 2026-10-29 记：25B 是 2026-10-20 的旧预算，已被实测取代 —— 现行预算是 **20.6B token /
6.8 天**（35,100 tok/s · 66 GB/卡），语料实际也早过了 25B：corpus-v20 = **33,026,524,661 token**。
下面的选源与用法仍然是当时那一轮的做法。

选源原则：**都绕开 gated**（`the-stack-v2` / `starcoderdata` 官方仓需要审批），走 HF 镜像
`hf-mirror.com` 与 ModelScope。每个源下完立刻转成 `raw/<name>.jsonl.gz`，供
`ops/_tokenize_append.py` 切分。

用法（在数据机上）：
    python ops/_fetch_more_corpus.py --only numina
    python ops/_fetch_more_corpus.py --only ajibawa_cs ajibawa_js
    python ops/_fetch_more_corpus.py --list
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import pathlib
import sys
import time

RAW = pathlib.Path("/root/autodl-tmp/raw")
RAW.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

#: name → (repo, 说明)
SOURCES = {
    "numina": ("AI-ModelScope/NuminaMath-CoT",
               "数学推理（CoT 解题，中英混合），补 profile: math_plus"),
    "ajibawa_js": ("ajibawa-2023/JavaScript-Code-Large", "JavaScript 代码"),
    "ajibawa_c": ("ajibawa-2023/C-Code-Large", "C 代码"),
    "ajibawa_py": ("ajibawa-2023/Python-Code-Large", "Python 代码"),
    "ajibawa_php": ("ajibawa-2023/PHP-Code-Large", "PHP 代码"),
    "ajibawa_rb": ("ajibawa-2023/Ruby-Code-Large", "Ruby 代码"),
    "ajibawa_sh": ("ajibawa-2023/Shell-Code-Large", "Shell 脚本"),
    #: 合成数据那一路（配比表里长期是 0）：Cosmopedia v2 = 教科书/故事/博客式的**合成**语料，
    #: 28B token，和 fineweb-edu 同一个仓库，不需要申请权限。
    "cosmopedia": ("HuggingFaceTB/smollm-corpus:cosmopedia-v2",
                   "合成教科书/故事（28B token，补『合成』那一路）"),
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fetch(name: str) -> int:
    repo, desc = SOURCES[name]
    from datasets import load_dataset
    out = RAW / f"{name}.jsonl.gz"
    if out.is_file() and out.stat().st_size > 1_000_000:
        log(f"{name} 已存在（{out.stat().st_size/1e6:.0f} MB），跳过")
        return 0
    log(f"开始 {name} ← {repo}（{desc}）")
    t0, n, chars = time.time(), 0, 0
    with gzip.open(out, "wt", encoding="utf-8") as f:
        if ":" in repo:
            _r, _cfg = repo.split(":", 1)
            ds = load_dataset(_r, _cfg, split="train", streaming=True)
        else:
            ds = load_dataset(repo, split="train", streaming=True)
        for row in ds:
            #: 不同源字段名不同，按优先级取正文
            text = ""
            for key in ("code", "text", "content", "problem", "question", "output", "solution"):
                v = row.get(key)
                if isinstance(v, str) and len(v) > 40:
                    text = v if len(v) > len(text) else text
            if not text:
                continue
            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            n += 1
            chars += len(text)
            if n % 5000 == 0:
                el = time.time() - t0
                log(f"  {name}: {n} 篇 · {chars/1e9:.3f}B 字符 · {chars/1e6/el:.2f} MB/s")
    log(f"完成 {name}：{n} 篇 · {chars/1e9:.3f}B 字符 · {out.stat().st_size/1e6:.0f} MB")
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for k, (r, d) in SOURCES.items():
            print(f"  {k:<12} {r:<44} {d}")
        return 0
    names = a.only or list(SOURCES)
    for n in names:
        if n not in SOURCES:
            print("未知源:", n)
            continue
        try:
            fetch(n)
        except Exception as exc:                        # noqa: BLE001
            log(f"✗ {n} 失败：{type(exc).__name__}: {str(exc)[:120]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
