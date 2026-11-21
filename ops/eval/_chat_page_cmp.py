# -*- coding: utf-8 -*-
"""按「对话页面」的解码设置做横向对照（2026-11-22）

页面默认（ops/chat/webchat.py · 自研模型对话页面）：
    模板 问：{题面}\\n答：   长度 短·64 token（对话）   温度 0.8
    重复惩罚 1.15   硬禁 3-gram   别复读
本脚本把这套设置原样搬出来，好让 500M 臂与 1.5B 臂在同一口径下比。

用法：
    python ops/eval/_chat_page_cmp.py --device cpu  --ckpts S12=E:\\checkpoints\\m500l\\M500L_S12.pt ...
    python ops/eval/_chat_page_cmp.py --device cuda --ckpts v4=/root/autodl-tmp/ckpt1p5/sft_v4.pt ...
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch
from tokenizers import Tokenizer

_HERE = pathlib.Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent
CAND_REPO = [pathlib.Path("/root/cmp"),
             pathlib.Path("/root/repo"),
             pathlib.Path("/root/autodl-tmp/Training-a-transformer-from-scratch"),
             ROOT]
for c in CAND_REPO:
    if (c / "research" / "pretrain500.py").exists():
        sys.path.insert(0, str(c))
        break
from research.pretrain500 import GPT500  # noqa: E402

TOK_CANDIDATES = [
    r"E:\checkpoints\tokenizer65k\tokenizer.json",
    "/root/autodl-tmp/tokenizer65k/tokenizer.json",
    "/root/repo/tokenizer65k/tokenizer.json",
]
EOS = 1
ENDERS = "。！？…"


def find_tok() -> Tokenizer:
    for p in TOK_CANDIDATES:
        if pathlib.Path(p).exists():
            return Tokenizer.from_file(p)
    raise SystemExit(f"找不到 tokenizer：{TOK_CANDIDATES}")


def build(path: str, device: str):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    m = ck["model"] if isinstance(ck, dict) else ck
    meta = (ck.get("meta") or {}) if isinstance(ck, dict) else {}
    cfg = dict(meta.get("arch_cfg") or {})
    arch = ck.get("arch") if isinstance(ck, dict) else None
    if isinstance(arch, dict):
        cfg.update(arch)
        for a, b in (("n_head", "heads"), ("n_kv", "kv_heads"), ("n_layer", "layers")):
            if a in arch:
                cfg[b] = int(arch[a])
    pref = ("module._orig_mod.", "module.", "_orig_mod.")
    m = {str(k): v for k, v in m.items()}
    for p in pref:
        if any(k.startswith(p) for k in m):
            m = {k[len(p):] if k.startswith(p) else k: v for k, v in m.items()}
    wpe = m.get("wpe.weight")
    layers = 0
    while f"blocks.{layers}.ln1.weight" in m:
        layers += 1
    wq, wk = m["blocks.0.attn.wq.weight"], m["blocks.0.attn.wk.weight"]
    n_head = int(cfg.get("heads") or wq.shape[0] // 64)
    hidden = (m["blocks.0.mlp.fc.weight"].shape[0] if "blocks.0.mlp.fc.weight" in m
              else m["blocks.0.mlp.w1.weight"].shape[0])
    tok_w = m["tok_emb.weight"]
    model = GPT500(
        vocab=int(tok_w.shape[0]), d=int(tok_w.shape[1]),
        n_layer=layers or int(cfg.get("layers", 0)), n_head=n_head,
        n_kv=max(1, int(round(n_head * wk.shape[0] / wq.shape[1]))),
        hidden=int(hidden), max_seq=int(wpe.shape[0]) if wpe is not None else 4096,
        modern=wpe is None, tie=bool(cfg.get("tie", False)))
    sd = {k: v.float() for k, v in m.items() if torch.is_tensor(v)}
    model.load_state_dict(sd, strict=False)
    return model.to(device).eval(), meta


@torch.no_grad()
def decode(model, tok, prompt: str, *, n_tokens=64, temperature=0.8, top_k=200,
           top_p=0.95, repeat_penalty=1.15, no_repeat_ngram=3, use_cache=True,
           greedy=False):
    seq = list(tok.encode(prompt).ids)
    x = torch.tensor([seq], dtype=torch.long, device=next(model.parameters()).device)
    out: list[int] = []
    past = None
    for _ in range(n_tokens):
        step = x[:, -1:] if (past is not None and use_cache) else x[:, -2048:]
        o = model(step, past, use_cache=True) if use_cache else model(step, past)
        logits, past = (o if isinstance(o, tuple) and len(o) == 2 else (o, None))
        lg = logits[:, -1, :].float()
        if repeat_penalty > 1.0 and out:
            t = torch.tensor(sorted(set(out)), device=lg.device)
            vals = lg[0, t]
            lg[0, t] = torch.where(vals > 0, vals / repeat_penalty, vals * repeat_penalty)
        if no_repeat_ngram > 0:
            n = no_repeat_ngram
            cur = seq + out
            if len(cur) >= n:
                tail = tuple(cur[-(n - 1):]) if n > 1 else ()
                for i in range(len(cur) - n + 1):
                    if tuple(cur[i:i + n - 1]) == tail:
                        lg[0, cur[i + n - 1]] = float("-inf")
        lg = lg / max(1e-6, temperature)
        if greedy:
            nxt = lg.argmax(dim=-1, keepdim=True)
        else:
            if top_k and top_k > 0:
                v, _ = torch.topk(lg, min(int(top_k), lg.size(-1)))
                lg[lg < v[:, [-1]]] = float("-inf")
            if top_p and 0.0 < top_p < 1.0:
                srt, idx = torch.sort(lg, descending=True, dim=-1)
                cum = torch.cumsum(torch.softmax(srt, dim=-1), dim=-1)
                drop = cum > top_p
                drop[..., 1:] = drop[..., :-1].clone()
                drop[..., 0] = False
                mask = torch.zeros_like(lg, dtype=torch.bool).scatter(1, idx, drop)
                lg = lg.masked_fill(mask, float("-inf"))
            nxt = torch.multinomial(torch.softmax(lg, dim=-1), num_samples=1)
        t = int(nxt.item())
        out.append(t)
        x = torch.cat([x, nxt], dim=1)
        if t == EOS:
            break
    text = tok.decode(out).strip()
    return "".join(text.split())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--prompts", default=str(ROOT / ".cache/_cmp_prompts.json"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-tokens", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--out", default=str(ROOT / ".cache/_cmp_page.json"))
    ap.add_argument("--greedy", action="store_true", help="贪心（比采样更能看出复读/崩坏）")
    ap.add_argument("--threads", type=int, default=0, help="CPU 线程数，0=不动")
    a = ap.parse_args()

    if a.threads:
        torch.set_num_threads(a.threads)

    prompts = [p for p in json.loads(pathlib.Path(a.prompts).read_text(encoding="utf-8"))]
    tok = find_tok()
    res: dict[str, dict] = {}
    for spec in a.ckpts:
        name, path = spec.split("=", 1)
        t0 = time.time()
        model, meta = build(path, a.device)
        print(f"\n########## {name}  载入 {time.time()-t0:.1f}s", flush=True)
        rows = {}
        for i, q in enumerate(prompts):
            torch.manual_seed(a.seed + i)
            t1 = time.time()
            txt = decode(model, tok, f"问：{q}\n答：", n_tokens=a.n_tokens, greedy=a.greedy)
            rows[q] = txt
            print(f"[{time.time()-t1:4.1f}s] {q}\n    → {txt[:160]}", flush=True)
        res[name] = rows
        del model
        if a.device == "cuda":
            torch.cuda.empty_cache()
    pathlib.Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n→ {a.out}")


if __name__ == "__main__":
    main()
