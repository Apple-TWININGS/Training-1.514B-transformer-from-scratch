#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""自研 GPT500 ckpt 的 610 评测（只生成答案，输出 jsonl；判分在本地做）。"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
EOS = 1
BENCH = pathlib.Path("/root/autodl-tmp/bench")
SUITES = [("v3", 285), ("tool", 125), ("supp", 200)]


def load_model(ckpt_path: str, device: str = "cuda"):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    m = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    for pref in ("module._orig_mod.", "module.", "_orig_mod."):
        if any(str(k).startswith(pref) for k in m):
            m = {str(k)[len(pref):] if str(k).startswith(pref) else str(k): v for k, v in m.items()}
    cfg = dict((ck.get("meta") or {}).get("arch_cfg") or {}) if isinstance(ck, dict) else {}
    arch = ck.get("arch") if isinstance(ck, dict) else None
    if isinstance(arch, dict):
        cfg.update(arch)
        for a, b in (("n_head", "heads"), ("n_kv", "kv_heads"), ("n_layer", "layers")):
            if a in arch:
                cfg[b] = int(arch[a])
    if "vocab" not in cfg or "d" not in cfg:
        emb = m["tok_emb.weight"]
        vocab, d = int(emb.shape[0]), int(emb.shape[1])
        layers = len({int(k.split(".")[1]) for k in m
                      if k.startswith("blocks.") and k.split(".")[1].isdigit()}) or 28
        w1 = next((v for k, v in m.items() if "mlp.w1.weight" in k), None)
        hidden = int(w1.shape[0]) if w1 is not None else int(d * 8 / 3)
        cfg.update({"vocab": vocab, "d": d, "layers": layers, "hidden": hidden,
                    "heads": int(cfg.get("heads") or 16), "kv_heads": int(cfg.get("kv_heads") or 4),
                    "max_seq": int(cfg.get("max_seq") or 4096)})
        if "tie" not in cfg:
            hd = m.get("head.weight")
            cfg["tie"] = bool(hd is not None and hd.shape == emb.shape)
    if "tie" not in cfg:
        te, hd = m.get("tok_emb.weight"), m.get("head.weight")
        cfg["tie"] = bool(te is not None and hd is not None and te.shape == hd.shape)
    model = GPT500(
        vocab=int(cfg["vocab"]), d=int(cfg["d"]), n_layer=int(cfg["layers"]),
        n_head=int(cfg["heads"]), n_kv=int(cfg["kv_heads"]), hidden=int(cfg["hidden"]),
        max_seq=int(cfg.get("max_seq") or 4096), modern=bool(cfg.get("modern", True)),
        tie=bool(cfg.get("tie", True)))
    missing, unexpected = model.load_state_dict(m, strict=False)
    print(f"[load] missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    return model.to(device).eval(), Tokenizer.from_file(TOK)


@torch.no_grad()
def gen(model, tok, prompt: str, max_new: int = 256, ban: int = 4,
        temperature: float = 0.0, top_p: float = 1.0, rep_penalty: float = 1.0) -> str:
    ids = tok.encode(prompt).ids
    x = torch.tensor([ids], dtype=torch.long, device="cuda")
    out = model.generate(x, max_new_tokens=max_new, temperature=max(temperature, 1e-5),
                         top_p=top_p, repetition_penalty=rep_penalty, ban_ngram=ban,
                         eos_id=EOS)
    return tok.decode(out[0][len(ids):].tolist()).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    model, tok = load_model(args.ckpt)
    files = {"v3": BENCH / "bench300-v3.json", "tool": BENCH / "tool_125.json", "supp": BENCH / "supp_200.json"}
    out = open(args.out, "w", encoding="utf-8")
    n = 0
    t0 = time.time()
    for suite, want in SUITES:
        items = json.loads(files[suite].read_text(encoding="utf-8"))[:want]
        if args.limit:
            items = items[:args.limit]
        for it in items:
            q = it.get("q") or it.get("question") or ""
            text = gen(model, tok, f"问：{q}\n答：", max_new=args.max_new)
            out.write(json.dumps({"suite": suite, "qid": it.get("qid") or it.get("id") or n,
                                  "q": q, "text": text}, ensure_ascii=False) + "\n")
            n += 1
            if n % 50 == 0:
                out.flush(); print(f"[{suite}] {n} · {time.time()-t0:.0f}s", flush=True)
    out.close()
    print(f"DONE {n} -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
