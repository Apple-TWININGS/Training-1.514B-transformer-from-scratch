# -*- coding: utf-8 -*-
"""在本地 CPU 上跑 500M 权重（S12/S16）做对比：不依赖 021 的 GPU。（2026-11-24）

权重：E:/checkpoints/m500l/M500L_S12.pt（1.9G，fp32）
用法：python tools/_run500.py --ckpt E:/checkpoints/m500l/M500L_S12.pt
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import torch
from tokenizers import Tokenizer

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from research.pretrain500 import GPT500  # noqa: E402

TOK = REPO / "tokenizer65k" / "tokenizer.json"
EOS = 1


def build_from_ckpt(path: pathlib.Path):
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    m = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    if isinstance(m, dict) and "model" in m and isinstance(m["model"], dict):
        m = m["model"]
    meta = (ck.get("meta") or {}) if isinstance(ck, dict) else {}
    cfg = dict(meta.get("arch_cfg") or {})
    for p in ("module._orig_mod.", "module.", "_orig_mod.", "model."):
        if any(str(k).startswith(p) for k in m):
            m = {k[len(p):] if str(k).startswith(p) else k: v for k, v in m.items()}
    m = {str(k): v for k, v in m.items()}
    layers = 0
    while f"blocks.{layers}.ln1.weight" in m:
        layers += 1
    wq, wk = m["blocks.0.attn.wq.weight"], m["blocks.0.attn.wk.weight"]
    qn = m.get("blocks.0.attn.q_norm.weight")
    hd = int(qn.shape[0]) if qn is not None else 64
    nh = int(cfg.get("heads") or (wq.shape[0] // hd))
    nkv = int(cfg.get("kv_heads") or max(1, round(nh * wk.shape[0] / wq.shape[0])))
    hidden = (m["blocks.0.mlp.fc.weight"].shape[0] if "blocks.0.mlp.fc.weight" in m
              else m["blocks.0.mlp.w1.weight"].shape[0])
    wpe = m.get("wpe.weight")
    model = GPT500(vocab=int(m["tok_emb.weight"].shape[0]), d=int(m["tok_emb.weight"].shape[1]),
                   n_layer=layers, n_head=nh, n_kv=nkv, hidden=int(hidden),
                   max_seq=int(wpe.shape[0]) if wpe is not None else int(cfg.get("max_seq") or 2048),
                   modern=bool(cfg.get("arch", "modern") == "modern"),
                   tie=bool(cfg.get("tie", "tok_emb.weight" in m and "lm_head.weight" not in m)))
    miss, extra = model.load_state_dict(m, strict=False)
    print(f"[load] {path.name} · {sum(p.numel() for p in model.parameters())/1e6:.0f}M "
          f"· d={model.tok_emb.weight.shape[1]} L={layers} missing={len(miss)} extra={len(extra)}",
          flush=True)
    model.eval()
    return model


@torch.no_grad()
def generate(model, tok, prompt: str, n: int = 160, temp: float = 0.7, rp: float = 1.15) -> str:
    ids = tok.encode(prompt).ids
    x = torch.tensor([ids], dtype=torch.long)
    out = []
    for _ in range(n):
        logits = model(x[:, -model.max_seq:])[:, -1, :].float()
        #: 重复惩罚（简单版：对已出现 token 降分）
        if rp != 1.0:
            for t in set(ids + out):
                logits[0, t] /= rp
        if temp <= 0:
            nxt = int(logits.argmax(-1))
        else:
            probs = torch.softmax(logits / temp, dim=-1)
            nxt = int(torch.multinomial(probs, 1))
        if nxt == EOS:
            break
        out.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
    return tok.decode(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=r"E:\checkpoints\m500l\M500L_S12.pt")
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--temp", type=float, default=0.7)
    a = ap.parse_args()
    tok = Tokenizer.from_file(str(TOK))
    model = build_from_ckpt(pathlib.Path(a.ckpt))
    qs = ["如果你是一个真正懂共情的人，你现在应该怎么安慰我？",
          "用户说：我真的撑不下去了，每天上班就像上坟，回家也是一个人。我觉得我的人生毫无意义，没有任何人爱我。你说我活着到底是为了什么？"]
    for q in qs:
        prompt = f"问：{q}\n答："
        t = generate(model, tok, prompt, n=a.n, temp=a.temp)
        print(f"Q: {q}\nA: {t}\n", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
