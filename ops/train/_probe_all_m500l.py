#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 `checkpoints/m500l/` 里所有 500M 权重逐个探一句话，分出「会说话」和「复读/坏」。

背景
----
2026-10-31 早上实测：`M500L_S11` 能说「你是我的陈深。你是我的陈深，深怕被看穿。」，
而 `M500L.best` / `M500L_S16`（文件字节都是完整的）输出 `9%6":$` 这种噪声。
用户要求：**把整目录探一遍**，别再靠猜选基座。

判据（每份权重看两个问题的贪心输出）
    ok      输出里有 ≥4 个汉字，且不像噪声
    noise   有输出但没有中文（标点/字母/数字混排）
    empty   立刻 EOS 或空
连续相同 4-gram 出现 ≥2 次 → 标 rep（复读）

用法
----
    python ops/train/_probe_all_m500l.py [--max-new 16]
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

import torch

sys.path.insert(0, ".")
from ops.train._probe_local_cpu import build  # noqa: E402

TOK = "checkpoints/_sft250m/n336/tokenizer65k/tokenizer.json"
PROMPTS = ["问：你是谁？\n答：", "问：北京豆汁什么味道？\n答："]
CJK = re.compile(r"[\u4e00-\u9fff]")


def classify(text: str, n_tok: int) -> str:
    if n_tok == 0 or not text.strip():
        return "empty"
    if len(CJK.findall(text)) >= 4:
        return "ok" + ("+rep" if _rep(text) else "")
    return "noise"


def _rep(text: str) -> bool:
    t = text.split()
    if len(t) < 8:
        return False
    grams = [" ".join(t[i:i + 4]) for i in range(len(t) - 3)]
    return len(grams) - len(set(grams)) >= 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--dir", default="checkpoints/m500l")
    args = ap.parse_args()

    from tokenizers import Tokenizer  # noqa: PLC0415
    tk = Tokenizer.from_file(TOK)
    files = sorted(pathlib.Path(args.dir).glob("*.pt"))
    print(f"共 {len(files)} 份权重 · 分词器 vocab {tk.get_vocab_size()}", flush=True)

    rows = []
    for p in files:
        try:
            model, cfg, nm, nu = build(p)
        except Exception as e:  # noqa: BLE001
            print(f"  {p.name:<20} 加载失败 {type(e).__name__}: {e}", flush=True)
            rows.append((p.name, "load-fail", "", 0))
            continue
        outs, verdicts = [], []
        for q in PROMPTS:
            ids = [1] + tk.encode(q).ids
            x = torch.tensor([ids])
            out = []
            with torch.no_grad():
                for _ in range(args.max_new):
                    logits = model(x[:, -1024:])[:, -1, :].float()
                    nxt = int(logits.argmax(-1))
                    if nxt == 1:
                        break
                    out.append(nxt)
                    x = torch.cat([x, torch.tensor([[nxt]])], 1)
            text = tk.decode(out, skip_special_tokens=True)
            outs.append(text[:60])
            verdicts.append(classify(text, len(out)))
        best = "ok" if any(v.startswith("ok") for v in verdicts) else verdicts[0]
        rows.append((p.name, best, " | ".join(outs), sum(1 for v in verdicts if v.startswith("ok"))))
        print(f"  {p.name:<20} {best:<10} {outs[0][:50]!r}", flush=True)

    print("\n== 汇总 ==")
    ok = [r for r in rows if r[1].startswith("ok")]
    for name, verdict, outs, n_ok in rows:
        print(f"  {name:<20}{verdict:<10}好答 {n_ok}/2  {outs[:70]}")
    print(f"\n能说话的：{', '.join(r[0] for r in ok) if ok else '（无）'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
