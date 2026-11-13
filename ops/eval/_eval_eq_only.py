# -*- coding: utf-8 -*-
"""只评情商（v3 的 18 题），用于 ms2 臂的快速验收（2026-11-13 19:00）"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500          # noqa: E402
from research.bench_judge import judge_item      # noqa: E402
from tokenizers import Tokenizer                 # noqa: E402

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
BENCH = "/root/repo/docs/bench/bench300-v3.json"
EOS = 1


def build(path):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    m = ck["model"]
    cfg = dict((ck.get("meta") or {}).get("arch_cfg") or {})
    tok = m["tok_emb.weight"]
    cfg["vocab"], cfg["d"] = int(tok.shape[0]), int(tok.shape[1])
    wpe = m.get("wpe.weight")
    max_seq = int(wpe.shape[0]) if wpe is not None else 4096
    layers = 0
    while f"blocks.{layers}.ln1.weight" in m:
        layers += 1
    wq, wk = m["blocks.0.attn.wq.weight"], m["blocks.0.attn.wk.weight"]
    nh = int(cfg.get("heads") or wq.shape[0] // 64)
    hidden = (m["blocks.0.mlp.fc.weight"].shape[0] if "blocks.0.mlp.fc.weight" in m
              else m["blocks.0.mlp.w1.weight"].shape[0])
    model = GPT500(vocab=cfg["vocab"], d=cfg["d"], n_layer=layers, n_head=nh,
                   n_kv=max(1, int(round(nh * wk.shape[0] / wq.shape[1]))),
                   hidden=int(hidden), max_seq=max_seq, modern=wpe is None, tie=False)
    sd = {k.replace("module._orig_mod.", "").replace("module.", ""): v.float()
          for k, v in m.items() if torch.is_tensor(v)}
    model.load_state_dict(sd, strict=False)
    return model.eval().cuda()


@torch.no_grad()
def gen(model, tok, prompt, max_new=256, ban=3):
    ids = tok.encode(prompt).ids
    out = list(ids)
    recent = {}
    x = torch.tensor([ids], dtype=torch.long, device="cuda")
    for _ in range(max_new):
        logits = model(x[:, -2048:])
        if isinstance(logits, tuple):
            logits = logits[0]
        nt = logits[0, -1].clone()
        if len(out) >= ban - 1:
            for b in recent.get(tuple(out[-(ban - 1):]), ()):
                nt[b] = -float("inf")
        nxt = int(nt.argmax())
        if len(out) >= ban - 1:
            recent.setdefault(tuple(out[-(ban - 1):]), set()).add(nxt)
        out.append(nxt)
        if nxt == EOS:
            break
        x = torch.tensor([out[-2048:]], dtype=torch.long, device="cuda")
    return tok.decode(out[len(ids):])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="/root/autodl-tmp/eval/eq_only.json")
    ap.add_argument("--dim", default="eq")
    a = ap.parse_args()

    tok = Tokenizer.from_file(TOK)
    model = build(a.ckpt)
    items = json.load(open(BENCH, encoding="utf-8"))
    items = items if isinstance(items, list) else items["items"]
    sel = [it for it in items if it.get("dim") == a.dim]
    print(f"{a.dim} 题 {len(sel)}", flush=True)
    recs, ok = [], 0
    for it in sel:
        ans = gen(model, tok, f"问：{it['q']}\n答：", max_new=min(int(it.get("max_tok") or 256), 256))
        try:
            v = judge_item(it, ans)
        except Exception as e:
            v = {"ok": False, "why": f"judge error {type(e).__name__}"}
        ok += 1 if v.get("ok") else 0
        recs.append({"q": it["q"], "text": ans, "ok": bool(v.get("ok")), "why": v.get("why", "")})
        print(f"  {'✓' if v.get('ok') else '✗'} {it['q'][:36]} → {ans[:60]!r}", flush=True)
    print(f"\n=== {a.dim} {ok}/{len(sel)} ===")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"dim": a.dim, "ok": ok, "n": len(sel), "recs": recs},
              open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
