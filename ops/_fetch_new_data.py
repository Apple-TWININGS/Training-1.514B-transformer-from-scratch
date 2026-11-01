# -*- coding: utf-8 -*-
"""搬料第 2 步：下载**新补的 10B token**（英文 / 多语言代码 / 数学 / 工具）原始文本。

设计原则（都是我们踩过的）：
1. **按 token 预算而不是按文件数取**：每路给一个目标 token 数，取样到够就停；
2. **只存文本、不存 token**：切分统一交给 `_tokenize_append.py`（一份 tokenizer、一个口径）；
3. **流式**：HF 的 `datasets` 流式读 + 边写边估 token（中文≈1.5 字符/token、英文≈4 字符/token、
   代码≈3 字符/token），不把 100GB 落盘再处理；
4. 每路写 `raw/<profile>.jsonl.gz`，**跳过已存在且够量的**（可重复跑）。

用法（在新机上跑，建议 `nohup`）：
    HF_ENDPOINT=https://hf-mirror.com python ops/_fetch_new_data.py --target en 3.0
    python ops/_fetch_new_data.py --target code 3.15 --langs cpp,java,go
"""
from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import time

RAW = pathlib.Path("/root/autodl-tmp/raw")
#: 字符/token 的粗估（只用于"够没够"的进度判断，精确值由 tokenizer 决定）
CPT = {"en": 4.0, "code": 3.0, "math": 3.0, "tool": 2.5}


def budget_chars(tokens_b: float, kind: str) -> int:
    return int(tokens_b * 1e9 * CPT.get(kind, 3.5))


def stream_en(target_chars: int, out: pathlib.Path) -> None:
    """英文：`HuggingFaceTB/smollm-corpus` 的 `fineweb-edu-dedup`（parquet，能流式）。

    为什么不用 `HuggingFaceFW/fineweb-edu` 原库：它是**脚本式**数据集，`datasets>=5` 不再支持脚本；
    走 mirror 拉元数据也会卡在 `Cannot assign requested address`。smollm 这份是同一来源的去重版，
    单条 `text` 字段，流式验证可用。
    """
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", split="train",
                      streaming=True)
    write_stream(ds, "text", target_chars, out)


def stream_openwebmath(target_chars: int, out: pathlib.Path) -> None:
    from datasets import load_dataset
    ds = load_dataset("open-web-math/open-web-math", split="train", streaming=True)
    write_stream(ds, "text", target_chars, out)


def stream_code(target_chars: int, out: pathlib.Path, langs: list[str]) -> None:
    """代码：`smollm-corpus/python-edu`（Python）+ `open-r1/codeforces-cots`（C++ 竞赛解）。

    ⚠️ 这是**折中**：`bigcode/starcoderdata` 与 `bigcode/the-stack-dedup` 都是 **gated**（要过审），
    `codeparrot/github-code(-clean)` 是**脚本式**数据集（datasets>=5 不支持）。
    所以 Java/Go 我们**补不厚**，这件事要写进限制：code 里的 Java/Go 仍是弱项。
    """
    from datasets import load_dataset
    fields = ("content", "text", "code", "problem")
    py_target = int(target_chars * 0.75)
    cpp_target = target_chars - py_target

    got = 0
    ds = load_dataset("HuggingFaceTB/smollm-corpus", "python-edu", split="train", streaming=True)
    with gzip.open(out, "at", encoding="utf-8") as f:
        for row in ds:
            body = next((row[k] for k in fields if isinstance(row.get(k), str) and len(row[k]) > 200), "")
            if not body:
                continue
            f.write(json.dumps({"lang": "python", "code": body}, ensure_ascii=False) + "\n")
            got += len(body)
            if got >= py_target:
                break
    print(f"  python-edu: {got/1e9:.2f}B 字符")

    got = 0
    try:
        ds = load_dataset("open-r1/codeforces-cots", split="train", streaming=True)
        with gzip.open(out, "at", encoding="utf-8") as f:
            for row in ds:
                sols = row.get("solutions") or []
                for s in sols if isinstance(sols, list) else []:
                    body = s.get("solution") if isinstance(s, dict) else str(s)
                    if not body or len(body) < 200:
                        continue
                    f.write(json.dumps({"lang": "cpp", "code": body}, ensure_ascii=False) + "\n")
                    got += len(body)
                if got >= cpp_target:
                    break
        print(f"  codeforces-cpp: {got/1e9:.2f}B 字符")
    except Exception as exc:                        # noqa: BLE001
        print(f"  · codeforces 跳过：{type(exc).__name__}: {str(exc)[:60]}")


def stream_tool(target: int, out: pathlib.Path) -> None:
    """工具调用：xLAM-60k + APIGen-MT（SFT 形态，预训练里只放 3% 当"格式先验"）。"""
    from datasets import load_dataset
    for name, field in (("Salesforce/xlam-function-calling-60k", None),
                        ("Salesforce/APIGen-MT-5k", None)):
        try:
            ds = load_dataset(name, split="train", streaming=True)
        except Exception as exc:                       # noqa: BLE001
            print(f"  · 跳过 {name}: {type(exc).__name__}")
            continue
        with gzip.open(out, "at", encoding="utf-8") as f:
            n = 0
            for row in ds:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
                if n >= target:
                    break
        print(f"  {name}: {n} 条")


def write_stream(ds, field: str, target_chars: int, out: pathlib.Path) -> None:
    got, t0, n = 0, time.time(), 0
    with gzip.open(out, "wt", encoding="utf-8") as f:
        for row in ds:
            text = row.get(field) or ""
            if len(text) < 200:
                continue
            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            got += len(text)
            n += 1
            if got >= target_chars:
                break
            if time.time() - t0 > 10:
                print(f"  {got/1e9:.2f}B 字符（约 {got/4/1e9:.2f}B token）· {n:,} 条", flush=True)
                t0 = time.time()
    print(f"  ✓ {out.name}: {got/1e9:.2f}B 字符 · {n:,} 条")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, choices=["en", "code", "math", "tool"])
    ap.add_argument("--tokens", type=float, default=3.0, help="目标 token 数（单位 B）")
    ap.add_argument("--langs", default="cpp,java,go")
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / f"{a.target}.jsonl.gz"
    if out.is_file() and out.stat().st_size > 1e8:
        print(f"已存在 {out}（{out.stat().st_size/1e9:.2f} GB），跳过；要重下先删它")
        return 0

    print(f"下载 {a.target} · 目标 {a.tokens}B token ≈ {budget_chars(a.tokens, a.target)/1e9:.1f}B 字符")
    if a.target == "en":
        stream_en(budget_chars(a.tokens, "en"), out)
    elif a.target == "math":
        stream_openwebmath(budget_chars(a.tokens, "math"), out)
    elif a.target == "code":
        stream_code(budget_chars(a.tokens, "code"), out, [x.strip() for x in a.langs.split(",") if x.strip()])
    else:
        stream_tool(int(a.tokens * 1e6), out)
    print(f"→ {out}  {out.stat().st_size/1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
