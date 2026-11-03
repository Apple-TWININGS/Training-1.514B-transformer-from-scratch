"""从真实代码分片里抽「指令 → 代码」SFT（零 API 成本，不生成代码）。

为什么这样做
------------
代码 SFT 缺 10 万条，而「让大模型生成代码」会复制它的风格与错误。
正确做法是**从真实代码里反向构造指令**：
  函数 + docstring/注释 → prompt 用 docstring 当"需求"，answer 用函数原文

这样答案 100% 是真实工程代码，可编译、可校验。

抽什么
------
1. **带 docstring 的函数**：docstring 当需求，函数体当答案（主力）
2. **类的方法**：同上，prompt 里带上类名作为上下文
3. 太短（<3 行）或太长（>120 行）的丢掉

    python _build_code_sft.py --src /root/autodl-tmp/corpus-v21/dl_code2 \
        --out /root/autodl-tmp/sft/code_sft.jsonl --max 30000
"""
from __future__ import annotations

import argparse
import ast
import json
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, "/root/repo")
from tokenizers import Tokenizer

EOS = 1
MIN_LINES = 3
MAX_LINES = 120


def docs_from_shards(src: pathlib.Path, tk: Tokenizer, limit: int):
    """逐篇解码代码文件。"""
    n = 0
    for shard in sorted(src.glob("*.bin")):
        if shard.stat().st_size < (1 << 20):
            continue
        data = np.memmap(shard, dtype=np.uint16, mode="r")
        ends = np.flatnonzero(data == EOS)
        if ends.size == 0:
            continue
        starts = np.concatenate(([0], ends[:-1] + 1))
        for s, e in zip(starts.tolist(), ends.tolist()):
            if n >= limit:
                return
            toks = np.asarray(data[s:e])
            if toks.size < 80 or toks.size > 20000:
                continue
            text = tk.decode(toks.tolist(), skip_special_tokens=True)
            if "def " not in text:
                continue
            n += 1
            yield text
        del data


def extract(text: str, source: str) -> list[dict]:
    """从一个代码文件里抽出可用的「docstring → 函数」对。"""
    out = []
    #: 只解析能完整解析的文件；解析失败就跳过（不做部分抽取，避免切坏函数）
    try:
        tree = ast.parse(text)
    except Exception:
        return out
    lines = text.splitlines()

    def one(node, cls_name: str = "") -> None:
        doc = ast.get_docstring(node)
        if not doc or len(doc) < 20:
            return
        start, end = node.lineno - 1, node.end_lineno
        if end - start < MIN_LINES or end - start > MAX_LINES:
            return
        code = "\n".join(lines[start:end])
        if len(code) > 4000:
            return
        name = node.name
        if cls_name:
            name = f"{cls_name}.{name}"
        out.append({
            "prompt": f"实现下面这个函数（Python）：\n\n{doc.strip()}\n\n"
                      f"函数名：{name}",
            "answer": code,
            "source": f"code_repo:{source[:40]}",
            "tag": "code_impl",
            "reason": "真实代码反向构造（docstring→函数原文，未生成）",
        })

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            one(node)
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    one(sub, node.name)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/root/autodl-tmp/corpus-v21/dl_code2")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--out", default="/root/autodl-tmp/sft/code_sft.jsonl")
    ap.add_argument("--max", type=int, default=30000)
    ap.add_argument("--docs", type=int, default=120000, help="最多解码多少个代码文件")
    a = ap.parse_args()

    tk = Tokenizer.from_file(a.tok)
    src = pathlib.Path(a.src)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    n_doc = n_item = 0
    seen_sig: set[str] = set()
    with open(out, "w", encoding="utf-8") as fh:
        for text in docs_from_shards(src, tk, a.docs):
            n_doc += 1
            if n_doc % 5000 == 0:
                print(f"  解码 {n_doc:,} 文件 → 已抽 {n_item:,} 条", flush=True)
            for r in extract(text, src.name):
                key = re.sub(r"\s+", "", r["prompt"])[:80] + r["answer"][:80]
                if key in seen_sig:
                    continue
                seen_sig.add(key)
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                n_item += 1
                if n_item >= a.max:
                    break
            if n_item >= a.max:
                break

    lens = []
    for line in open(out, encoding="utf-8"):
        lens.append(len(json.loads(line)["answer"]))
    lens.sort()
    p = lambda q: lens[min(len(lens) - 1, int(q * len(lens)))] if lens else 0
    print(f"\n解码 {n_doc:,} 个代码文件 → 抽出 **{n_item:,}** 条")
    print(f"  代码长度 p10 {p(.1)} / p50 {p(.5)} / p90 {p(.9)} 字符")
    print(f"→ {out} ({out.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
