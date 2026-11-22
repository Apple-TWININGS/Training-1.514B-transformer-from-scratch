# -*- coding: utf-8 -*-
"""基座发疯判定：对 sanity30（20 普通 + 10 长提示）跑生成，两种解码（greedy / 采样），输出 JSON。"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch
from tokenizers import Tokenizer

ROOT = pathlib.Path("/root/repo")
if not (ROOT / "research").is_dir():
    ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.pretrain500 import GPT500  # noqa: E402

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
EOS = 1


def build(path: str):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    m = ck["model"] if isinstance(ck, dict) else ck
    if isinstance(m, dict) and "model" in m and isinstance(m["model"], dict):
        m = m["model"]
    meta = (ck.get("meta") or {}) if isinstance(ck, dict) else {}
    cfg = dict(meta.get("arch_cfg") or {})
    m = {str(k): v for k, v in m.items()}
    for p in ("module._orig_mod.", "module.", "_orig_mod.", "model."):
        if any(k.startswith(p) for k in m):
            m = {k[len(p):] if k.startswith(p) else k: v for k, v in m.items()}
    layers = 0
    while f"blocks.{layers}.ln1.weight" in m:
        layers += 1
    if layers == 0:
        raise SystemExit(f"无法识别结构：keys 示例 {list(m)[:6]}")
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
                   max_seq=int(wpe.shape[0]) if wpe is not None else 4096,
                   modern=wpe is None, tie=bool(cfg.get("tie", False)))
    model.load_state_dict({k: v.float() for k, v in m.items() if torch.is_tensor(v)}, strict=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return model.eval().to(dev)


@torch.no_grad()
def gen(model, tok, prompt: str, n: int, temp: float, top_p: float = 0.9, rp: float = 1.15,
        ban: int = 3) -> str:
    ids = tok.encode(prompt).ids
    out: list[int] = []
    x = torch.tensor([ids], device=next(model.parameters()).device)
    past = None
    for _ in range(n):
        step = x[:, -1:] if past is not None else x[:, -1024:]
        logits, past = model(step, past, use_cache=True)
        lg = logits[:, -1, :].float()
        if out and rp > 1.0:
            t = torch.tensor(sorted(set(out)), device=lg.device)
            vals = lg[0, t]
            lg[0, t] = torch.where(vals > 0, vals / rp, vals * rp)
        cur = ids + out
        if ban and len(cur) >= ban:
            tail = tuple(cur[-(ban - 1):])
            for i in range(len(cur) - ban + 1):
                if tuple(cur[i:i + ban - 1]) == tail:
                    lg[0, cur[i + ban - 1]] = float("-inf")
        if temp > 0:
            lg = lg / temp
            srt, idx = torch.sort(lg, descending=True, dim=-1)
            cum = torch.cumsum(torch.softmax(srt, dim=-1), dim=-1)
            drop = cum > top_p
            drop[..., 1:] = drop[..., :-1].clone()
            drop[..., 0] = False
            lg = lg.masked_fill(torch.zeros_like(lg, dtype=torch.bool).scatter(1, idx, drop),
                                float("-inf"))
            nxt = torch.multinomial(torch.softmax(lg, dim=-1), num_samples=1)
        else:
            nxt = lg.argmax(dim=-1, keepdim=True)
        t = int(nxt.item())
        out.append(t)
        x = torch.cat([x, nxt], dim=1)
        if t == EOS:
            break
    return tok.decode(out).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bench", default="/root/repo/docs/bench/sanity30.json")
    ap.add_argument("--tokenizer", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--ntok", type=int, default=220)
    ap.add_argument("--ntok-long", type=int, default=400)
    a = ap.parse_args()
    data = json.loads(pathlib.Path(a.bench).read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(a.tokenizer)
    model = build(a.ckpt)
    recs = []
    for group, temp in (("ordinary", 0.0), ("long", 0.7)):
        for it in data[group]:
            n = a.ntok if group == "ordinary" else a.ntok_long
            ans = gen(model, tok, f"问：{it['q']}\n答：", n=n, temp=temp)
            recs.append({"id": it["id"], "group": group, "q": it["q"], "ans": ans, "temp": temp})
            print(f"[{it['id']}] {ans[:70]}", flush=True)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"name": a.name, "records": recs}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"{a.name}: {len(recs)} 条 → {out}")


if __name__ == "__main__":
    main()
