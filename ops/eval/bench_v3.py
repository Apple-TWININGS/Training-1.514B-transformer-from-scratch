# -*- coding: utf-8 -*-
"""bench300-v3 统一跑分器（2026-11-12）

为什么重写一个：
  仓库里多个跑分器口径不一（有的没开 3-gram 禁用、代码闸只有严格口径），
  导致数字不可比。这个脚本把两个已知关键口径**固化**：

  ① 生成时**硬禁 3-gram**（只禁已生成 token；算式题按惯例关闭）
     —— 不开的话基础模型会「问：…答：…」无限续写，分数腰斩
        （实测 Qwen3.5-base 11.4% → 28.4%）
  ② 判定时**代码题双口径**：严格（中文即失败）+ 放宽（只查括号/语法骨架）
     —— 严格口径会把「以下是代码：…」整题判死，两者都要报

用法：
  python ops/eval/bench_v3.py --ckpt /root/.../latest.pt --out /root/monitor/bench/v3_460k.json
  python ops/eval/bench_v3.py --ckpt ... --limit 20          # 冒烟
  python ops/eval/bench_v3.py --ckpt ... --no-ban-ngram      # 对照（不推荐）
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import time

import torch

sys.path.insert(0, "/root/repo")

BENCH = "/root/repo/docs/bench/bench300-v3.json"
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
STRIP = ("module.", "_orig_mod.")
MATH_HINT = re.compile(r"(算|乘|除|加|减|多少|几|求|等于)")


def strip(k: str) -> str:
    changed = True
    while changed:
        changed = False
        for p in STRIP:
            if k.startswith(p):
                k = k[len(p):]
                changed = True
    return k


def load_model(ckpt, device="cuda", dtype=torch.bfloat16):
    from research.pretrain500 import GPT500
    ck = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    arch, vocab = ck["arch"], ck["vocab"]
    sd = {strip(k): v for k, v in ck["model"].items()}
    m = GPT500(vocab=vocab, modern=arch.get("modern", True), tie=True, **arch)
    m.load_state_dict(sd, strict=True)
    m.eval().to(device, dtype=dtype)
    return m, vocab


@torch.no_grad()
def generate(model, tok, prompt, max_new=96, ban_ngram=3, device="cuda"):
    """贪心 + 硬禁 n-gram（只禁已生成的 token 组合）。"""
    ids = tok.encode(prompt).ids
    logits, past = model(torch.tensor([ids], device=device), None, True)
    hist, out, why = list(ids), [], "max"
    for _ in range(max_new):
        lg = logits[0, -1].clone()
        if ban_ngram > 0:
            for i in range(len(hist) - ban_ngram + 1):
                pre = tuple(hist[i:i + ban_ngram - 1]) if ban_ngram > 1 else ()
                if not pre:
                    continue
                if tuple(hist[i:i + ban_ngram - 1]) == tuple(hist[len(hist) - (ban_ngram - 1):]):
                    lg[hist[i + ban_ngram - 1]] = float("-inf")
        t = int(torch.argmax(lg).item())
        if t == 1:
            why = "eos"
            break
        out.append(t)
        hist.append(t)
        logits, past = model(torch.tensor([[t]], device=device), past, True)
    return tok.decode(out), why


def score(items, texts, whys, relaxed: bool):
    import research.bench_judge as bj
    old = bj.CODE_RELAXED
    bj.CODE_RELAXED = relaxed
    try:
        res = [bj.judge_item(it, tx, wy) for it, tx, wy in zip(items, texts, whys)]
    finally:
        bj.CODE_RELAXED = old
    by_dim = collections.Counter()
    tot = collections.Counter()
    for it, r in zip(items, res):
        by_dim[it["dim"]] += 1 if r["ok"] else 0
        tot[it["dim"]] += 1
    per_q = 100.0 * sum(1 for r in res if r["ok"]) / max(1, len(res))
    dim_avg = 100.0 * sum(by_dim[d] / max(1, tot[d]) for d in tot) / max(1, len(tot))
    return {"per_item": per_q, "dim_equal": dim_avg,
            "by_dim": {d: f"{by_dim[d]}/{tot[d]}" for d in sorted(tot)},
            "fails": collections.Counter(r["why"] for r in res if not r["ok"]).most_common(8)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bench", default=BENCH)
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--ban-ngram", type=int, default=3)
    ap.add_argument("--no-ban-ngram", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOK)
    items = json.load(open(a.bench, encoding="utf-8"))
    if a.limit:
        items = items[: a.limit]
    model, _vocab = load_model(a.ckpt, a.device)

    texts, whys = [], []
    t0 = time.time()
    for i, it in enumerate(items, 1):
        q = it["q"]
        prompt = f"问：{q}\n答："
        #: 算式题按惯例关掉 n-gram 禁用（推理过程天然重复）
        ban = 0 if (a.no-ban-ngram or MATH_HINT.search(it.get("cls", "") + q)) else a.ban_ngram
        n = min(int(it.get("max_tok", 96) or 96), a.max_new)
        txt, why = generate(model, tok, prompt, n, ban, a.device)
        texts.append(txt)
        whys.append(why)
        if i % 25 == 0:
            print(f"  {i}/{len(items)} · {time.time()-t0:.0f}s", flush=True)

    strict = score(items, texts, whys, relaxed=False)
    relaxed = score(items, texts, whys, relaxed=True)
    out = {"ckpt": a.ckpt, "n": len(items), "ban_ngram": 0 if a.no_ban_ngram else a.ban_ngram,
           "strict": strict, "relaxed": relaxed,
           "items": [{"id": it.get("id"), "dim": it["dim"], "q": it["q"][:40],
                      "ans": tx[:200], "why": wy} for it, tx, wy in zip(items, texts, whys)]}
    print(f"\n严格口径：逐题 {strict['per_item']:.1f}% · 维度等权 {strict['dim_equal']:.1f}%")
    print(f"  分维：{strict['by_dim']}")
    print(f"放宽口径（代码题不判中文）：逐题 {relaxed['per_item']:.1f}% · "
          f"维度等权 {relaxed['dim_equal']:.1f}%")
    print(f"  分维：{relaxed['by_dim']}")
    print(f"  失败原因 Top：{strict['fails']}")
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"写入 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
