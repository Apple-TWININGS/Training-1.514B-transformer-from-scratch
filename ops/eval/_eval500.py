# -*- coding: utf-8 -*-
"""在 021 上评 500M 臂：bench300-v3 + supp200 + tool100（2026-11-13）

为什么不在 002：002 在跑预训练（GPU 68GB 占满），且用户要求小模型实验别抢资源。
本脚本跑在 021（A800 80GB），只用一个 ckpt、贪心 + 硬禁 3-gram。

用法：
    python ops/eval/_eval500.py --ckpt /root/autodl-tmp/ckpt_arms500/armB_pro.pt \
        --out /root/autodl-tmp/eval/armB_pro.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time

import torch

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500          # noqa: E402
from research.bench_judge import judge_item      # noqa: E402
from tokenizers import Tokenizer                 # noqa: E402

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
SUITES = {
    "v3": "/root/repo/docs/bench/bench300-v3.json",
    "supp": "/root/autodl-tmp/bench/supp_200.json",
    "tool": "/root/autodl-tmp/bench/tool_100.json",
}
EOS = 1


def build(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    m = ck["model"]
    cfg = dict((ck.get("meta") or {}).get("arch_cfg") or {})
    tok = m.get("tok_emb.weight")
    cfg["vocab"], cfg["d"] = int(tok.shape[0]), int(tok.shape[1])
    wpe = m.get("wpe.weight")
    max_seq = int(wpe.shape[0]) if wpe is not None else 4096
    layers = 0
    while f"blocks.{layers}.ln1.weight" in m:
        layers += 1
    wq, wk = m.get("blocks.0.attn.wq.weight"), m.get("blocks.0.attn.wk.weight")
    n_head = int(cfg.get("heads") or wq.shape[0] // 64)
    cfg.update(layers=layers, heads=n_head,
               kv_heads=max(1, int(round(n_head * wk.shape[0] / wq.shape[1]))),
               hidden=int(m["blocks.0.mlp.fc.weight"].shape[0]) if "blocks.0.mlp.fc.weight" in m
               else int(m["blocks.0.mlp.w1.weight"].shape[0]),
               arch="modern" if wpe is None else "legacy", tie=False)
    model = GPT500(vocab=cfg["vocab"], d=cfg["d"], n_layer=cfg["layers"], n_head=cfg["heads"],
                   n_kv=cfg["kv_heads"], hidden=cfg["hidden"], max_seq=max_seq,
                   modern=cfg["arch"] == "modern", tie=False)
    sd = {k.replace("module._orig_mod.", "").replace("module.", ""): v.float()
          for k, v in m.items() if torch.is_tensor(v)}
    model.load_state_dict(sd, strict=False)
    return model.eval().cuda(), cfg


@torch.no_grad()
def gen(model, tok, prompt: str, max_new: int = 256, ban_ngram: int = 3) -> str:
    ids = tok.encode(prompt).ids
    out = list(ids)
    x = torch.tensor([ids], dtype=torch.long, device="cuda")
    recent = {}
    for _ in range(max_new):
        logits = model(x[:, -2048:])
        if isinstance(logits, tuple):
            logits = logits[0]
        nt = logits[0, -1].clone()
        if ban_ngram and len(out) >= ban_ngram - 1:
            pre = tuple(out[-(ban_ngram - 1):])
            for b in recent.get(pre, ()):
                nt[b] = -float("inf")
        nxt = int(nt.argmax())
        if len(out) >= ban_ngram - 1:
            pre = tuple(out[-(ban_ngram - 1):])
            recent.setdefault(pre, set()).add(nxt)
        out.append(nxt)
        if nxt == EOS:
            break
        x = torch.tensor([out[-2048:]], dtype=torch.long, device="cuda")
    return tok.decode(out[len(ids):])


def load_items(path):
    d = json.load(open(path, encoding="utf-8"))
    if isinstance(d, list):
        items = d
    else:
        items = d.get("items") or d.get("questions") or []
    out = []
    for it in items:
        q = it.get("q") or it.get("prompt") or ""
        if q:
            out.append(it)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    tok = Tokenizer.from_file(TOK)
    model, cfg = build(a.ckpt)
    print(f"模型 {a.ckpt.split('/')[-1]} · d={cfg['d']} L={cfg['layers']} · "
          f"{sum(p.numel() for p in model.parameters())/1e6:.0f}M", flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    summary = {}
    for name, path in SUITES.items():
        if not os.path.isfile(path):
            print(f"缺 {path}")
            continue
        items = load_items(path)
        if a.limit:
            items = items[: a.limit]
        t0 = time.time()
        recs, ok = [], 0
        for i, it in enumerate(items, 1):
            q = it.get("q") or it.get("prompt")
            mt = int(it.get("max_tok") or 256)
            ans = gen(model, tok, f"问：{q}\n答：", max_new=min(mt, 256))
            try:
                v = judge_item(it, ans)
            except Exception as e:
                v = {"ok": False, "why": f"judge error {type(e).__name__}"}
            ok += 1 if v.get("ok") else 0
            recs.append({"qid": it.get("id") or i, "dim": it.get("dim"),
                         "q": q, "text": ans, "ok": bool(v.get("ok")),
                         "why": v.get("why", "")})
            if i % 25 == 0:
                el = time.time() - t0
                print(f"  [{name}] {i}/{len(items)} · {ok}/{i} 通过 · "
                      f"{i/el:.2f} 题/s", flush=True)
        summary[name] = {"n": len(recs), "ok": ok, "rate": ok / max(1, len(recs))}
        with open(a.out.replace(".json", f"_{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[{name}] {ok}/{len(recs)} = {ok/max(1,len(recs)):.1%}", flush=True)

    json.dump(summary, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n=== 汇总 ===")
    tot = sum(v["ok"] for v in summary.values())
    n = sum(v["n"] for v in summary.values())
    for k, v in summary.items():
        print(f"  {k:<6}{v['ok']:>4}/{v['n']:<4} {v['rate']:.1%}")
    print(f"  合计  {tot}/{n} = {tot/max(1,n):.1%}")


if __name__ == "__main__":
    main()
