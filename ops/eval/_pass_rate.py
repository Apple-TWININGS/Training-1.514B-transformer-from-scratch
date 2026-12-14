# -*- coding: utf-8 -*-
"""通过率采样：每个 prompt 采样 G 条，用 610 判据判对错，算 pass rate（2026-11-19）

用途：GRPO/RFT 前的难度筛选——只保留 0.2 ≤ p ≤ 0.8 的题（组内才有梯度）。

用法（bench 模式）：
  python ops/eval/_pass_rate.py --ckpt /root/autodl-tmp/ckpt1p5/sft_demo_soft_v5.pt \
      --samples 8 --limit 40 --out /root/autodl-tmp/eval/passrate_pilot.jsonl
  # 正式：--limit 0（全部）--suite v3,arith --out ...passrate_full.jsonl

用法（RL pool 模式，2026-12-15）：
  python ops/eval/_pass_rate.py --ckpt <ckpt> --pool .cache/rl_pool_v0.jsonl \
      --samples 8 --out /root/autodl-tmp/eval/passrate_pool.jsonl
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import sys
import time

import torch
from tokenizers import Tokenizer

ROOT = pathlib.Path("/root/repo")
if not ROOT.exists():
    ROOT = pathlib.Path(__file__).resolve().parents[2]
EV = str(ROOT / "ops/eval/_eval610.py")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("ev610", EV)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)          # 复用 build / load_items / BENCH / TOK

EOS = 1


@torch.no_grad()
def sample(model, tok: Tokenizer, prompt: str, max_new: int = 256,
           temp: float = 0.9, top_p: float = 0.95) -> str:
    """温度采样（带 KV cache + 3-gram 硬禁）。"""
    dev = next(model.parameters()).device
    ids = tok.encode(prompt).ids
    out = list(ids)
    recent: dict = {}
    x = torch.tensor([ids], dtype=torch.long, device=dev)
    past = None
    for _ in range(max_new):
        cur = x[:, -1:] if past is not None else x[:, -2048:]
        o = model(cur, past, use_cache=True)
        if isinstance(o, tuple) and len(o) == 2 and o[1] is not None:
            logits, past = o
        else:
            logits, past = (o[0] if isinstance(o, tuple) else o), None
        nt = logits[0, -1].float() / max(temp, 1e-6)
        if len(out) >= 2:
            pre = tuple(out[-2:])
            for b in recent.get(pre, ()):
                nt[b] = -float("inf")
        #: top-p
        sp, si = torch.sort(torch.softmax(nt, dim=-1), descending=True)
        cum = torch.cumsum(sp, dim=-1)
        keep = cum <= top_p
        keep[0] = True
        mask = torch.zeros_like(nt, dtype=torch.bool)
        mask[si[keep]] = True
        nt = torch.where(mask, nt, torch.full_like(nt, -float("inf")))
        probs = torch.softmax(nt, dim=-1)
        nxt = int(torch.multinomial(probs, 1))
        if len(out) >= 2:
            recent.setdefault(tuple(out[-2:]), set()).add(nxt)
        out.append(nxt)
        if nxt == EOS:
            break
        x = torch.tensor([nxt], dtype=torch.long, device=dev).view(1, 1)
    return tok.decode(out[len(ids):])


def _load_rl_reward():
    spec = importlib.util.spec_from_file_location(
        "rl_reward", ROOT / "ops/train/_rl_reward.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run_pool(a, tok, model) -> int:
    rl = _load_rl_reward()
    rows = [json.loads(l) for l in open(a.pool, encoding="utf-8") if l.strip()]
    if a.limit:
        rows = rows[:a.limit]
    print(f"RL pool {len(rows)} 题 × 采样 {a.samples} 条", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    t0 = time.time()
    elig = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for i, it in enumerate(rows, 1):
            prompt = f"问：{it['q']}\n答："
            max_new = min(int(it.get("max_tok") or a.max_new), a.max_new)
            oks, texts, rews = [], [], []
            for _ in range(a.samples):
                ans = sample(model, tok, prompt, max_new=max_new)
                sc = rl.score_answer(it, ans, n_tokens=len(tok.encode(ans).ids))
                oks.append(bool(sc["ok"]))
                rews.append(float(sc["reward"]))
                texts.append(ans)
            p = sum(oks) / max(len(oks), 1)
            if 0.2 <= p <= 0.8:
                elig += 1
            rec = {"src": it.get("src"), "tag": it.get("tag"), "dim": it.get("dim"),
                   "q": it["q"], "p": round(p, 3), "n": len(oks), "ok": sum(oks),
                   "mean_reward": round(sum(rews) / max(len(rews), 1), 4),
                   "sample_ok": texts[0] if texts else ""}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 5 == 0 or i == len(rows):
                el = time.time() - t0
                print(f"  {i}/{len(rows)} · {el/max(i,1):.1f}s/题 · 合格 0.2≤p≤0.8: {elig}", flush=True)
    print(f"写出 {a.out}（合格 {elig}/{len(rows)}）", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="0=全部；>0 只跑前 N 题")
    ap.add_argument("--suite", default="v3", help="v3 / tool / supp / trick，逗号分隔")
    ap.add_argument("--dims", default="", help="只跑这些维度，逗号分隔（空=全部）")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--pool", default="", help="RL pool jsonl（用 _rl_reward 判分）")
    a = ap.parse_args()

    tok = Tokenizer.from_file(ev.TOK)
    model = ev.build(a.ckpt)
    print(f"模型 {os.path.basename(a.ckpt)} 已加载", flush=True)
    if a.pool:
        return run_pool(a, tok, model)

    items = []
    for suite in a.suite.split(","):
        path = ev.BENCH.get(suite)
        if not path or not os.path.isfile(path):
            continue
        for it in ev.load_items(path, drop_dims=("agent",) if suite == "v3" else ()):
            it["_suite"] = suite
            items.append(it)
    if a.dims:
        keep = {d.strip() for d in a.dims.split(",")}
        items = [it for it in items if it.get("dim") in keep]
    if a.limit:
        items = items[:a.limit]
    print(f"题目 {len(items)} 道 × 采样 {a.samples} 条", flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    t0 = time.time()
    with open(a.out, "w", encoding="utf-8") as f:
        for i, it in enumerate(items, 1):
            q = it.get("q") or it.get("prompt")
            prompt = f"问：{q}\n答："
            oks, texts = [], []
            for _ in range(a.samples):
                ans = sample(model, tok, prompt, max_new=min(int(it.get("max_tok") or a.max_new), a.max_new))
                try:
                    v = ev.judge_item(it, ans)
                    ok = bool(v.get("ok")) if isinstance(v, dict) else bool(v)
                except Exception:
                    ok = False
                oks.append(ok)
                texts.append(ans)
            p = sum(oks) / max(len(oks), 1)
            rec = {"suite": it["_suite"], "dim": it.get("dim"), "q": q,
                   "p": round(p, 3), "n": len(oks), "ok": sum(oks),
                   "sample_ok": texts[0] if oks and oks[0] else (texts[0] if texts else "")}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 5 == 0 or i == len(items):
                el = time.time() - t0
                print(f"  {i}/{len(items)} · {el/max(i,1):.1f}s/题 · 累计通过率 {sum(1 for r in oks if r)}/{len(oks)}", flush=True)
    print(f"写出 {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
