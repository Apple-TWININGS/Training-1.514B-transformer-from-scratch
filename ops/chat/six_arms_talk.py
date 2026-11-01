"""六个臂在同一提示词上各说一段 —— 论文 §5.5 那张定性表的**本地可复现版**。

为什么值得单独跑一遍：`research.qualitative.py` 是正式工具（还会统计「等 token 预算下
写出多少字」「多少条以截断字符收尾」），但它要跑 6 个臂 × 若干提示词，比较重。
这里只取**同一提示词、同一 token 预算**，把六个臂并排看一眼 —— 这正是「等算力 ≠ 等文本」
最直接的读法：token 数相同，写出来的字数不同。
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import torch

REPO = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
sys.path.insert(0, str(REPO))

from research.qualitative import resolve_checkpoint  # noqa: E402
from research.sample import generate_text, load_checkpoint, resolve_tokenizer  # noqa: E402

RESULTS = REPO / "research/results/pilot-l.jsonl"
PROMPT = "中国的首都是"
N_TOKENS = 96


def main() -> int:
    rows = [json.loads(l) for l in RESULTS.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r.get("checkpoint") and r.get("seed") == 0]
    rows.sort(key=lambda r: r["variant"])

    for r in rows:
        ck = resolve_checkpoint(r["checkpoint"])
        t0 = time.time()
        model, meta = load_checkpoint(ck)
        bundle = resolve_tokenizer(meta)
        out = generate_text(model, bundle, PROMPT, N_TOKENS, temperature=0.9, top_k=400)
        text = PROMPT + out["text"]
        n_char = len(text)
        tail = "  ⟨尾字符被截断⟩" if out["truncated"] else ""
        print(f"=== {r['variant']:<16} BPB {r['val_bpb']:.4f}  "
              f"{N_TOKENS} token → {n_char} 字{tail}  ({time.time() - t0:.0f}s)")
        print(text.replace("\n", " ⏎ ")[:260])
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
