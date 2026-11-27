# -*- coding: utf-8 -*-
"""视觉冒烟：用 100% 主干 + 新投影层，看 11 类场景图能「看出什么」（2026-11-26）。

注意：本轮投影层对齐数据是 CC-OCR 的**文字识别**数据，不是场景描述数据；
所以预期是「看图链路通、能读图里的文字」，场景语义识别要等 instruct 数据。
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import torch

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500          # noqa: E402
from ops.vlm.projector import VisionProjector    # noqa: E402

STRIP = ("module.", "_orig_mod.")
IMG_DIR = pathlib.Path("/root/autodl-tmp/vlm_probe")


def strip(k: str) -> str:
    changed = True
    while changed:
        changed = False
        for p in STRIP:
            if k.startswith(p):
                k = k[len(p):]; changed = True
    return k


def load_backbone(path, dev, dtype):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    sd = ck["model"]
    meta = ck.get("meta") or {}
    cfg = dict(meta.get("arch_cfg") or ck.get("arch") or {})
    vocab = int(cfg.pop("vocab", ck.get("vocab") or 65536))
    for _k in ("heads", "kv_heads", "layers", "arch", "modern", "tie", "tokenizer"):
        cfg.pop(_k, None)
    sd = {strip(k): v for k, v in sd.items()}
    m = GPT500(vocab=vocab, modern=True, tie=True, **cfg)
    m.load_state_dict(sd, strict=False)
    m.eval()
    for p in m.parameters():
        p.requires_grad = False
    return m.to(device=dev, dtype=dtype), cfg


@torch.no_grad()
def _next_token(logits, cur, rp=1.3, ban=3, temp=0.0):
    lg = logits[0, -1].float().clone()
    if rp and rp > 1.0:
        for t in set(cur[-40:]):
            if lg[t] > 0:
                lg[t] = lg[t] / rp
            else:
                lg[t] = lg[t] * rp
    if ban and ban >= 2 and len(cur) >= ban - 1:
        tail = tuple(cur[-(ban - 1):])
        for i in range(len(cur) - ban + 1):
            if tuple(cur[i:i + ban - 1]) == tail:
                lg[cur[i + ban - 1]] = -1e9
    if temp and temp > 0:
        probs = torch.softmax(lg / temp, dim=-1)
        return int(torch.multinomial(probs, 1))
    return int(lg.argmax())


def describe(model, proj, enc, proc, tok, img, prompt_ids, max_new=32, rp=1.3, ban=3, temp=0.0):
    pix = proc(images=[img], return_tensors="pt")["pixel_values"].cuda().to(torch.bfloat16)
    vis = proj(enc.vision_model(pixel_values=pix).last_hidden_state)        # [1, N, d]
    pe = model.tok_emb(torch.tensor(prompt_ids, device="cuda"))             # [P, d]
    emb = torch.cat([vis[0], pe], 0).unsqueeze(0)                           # [1, N+P, d]
    out = model(torch.zeros(1, emb.shape[1], dtype=torch.long, device="cuda"),
                use_cache=True, inputs_embeds=emb)
    logits, past = out
    cur: list[int] = []
    for _ in range(max_new):
        nx = _next_token(logits, cur, rp=rp, ban=ban, temp=temp)
        if nx in (0, 1):
            break
        cur.append(nx)
        out = model(torch.tensor([[nx]], device="cuda"), past=past, use_cache=True,
                    inputs_embeds=model.tok_emb(torch.tensor([[nx]], device="cuda")))
        logits, past = out
    return tok.decode(cur).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/root/autodl-tmp/ckpt_100p/base100p.pt")
    ap.add_argument("--proj", default="/root/autodl-tmp/vlm_data/projector_align100_1126.pt")
    ap.add_argument("--siglip", default="google/siglip-so400m-patch14-384")
    ap.add_argument("--prompt", default="请用一句话描述这张图片。")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--rp", type=float, default=1.3)
    ap.add_argument("--ban", type=int, default=3)
    ap.add_argument("--temp", type=float, default=0.0)
    a = ap.parse_args()
    from PIL import Image
    from tokenizers import Tokenizer
    from transformers import AutoImageProcessor, SiglipModel

    tok = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    model, arch = load_backbone(a.ckpt, dev, dtype)
    print(f"主干 OK · {arch['n_layer']} 层", flush=True)
    enc = SiglipModel.from_pretrained(a.siglip, torch_dtype=dtype).to(dev).eval()
    proc = AutoImageProcessor.from_pretrained(a.siglip)
    proj = VisionProjector(in_dim=enc.config.vision_config.hidden_size,
                           hidden=4096, out_dim=arch["d"], depth=2).to(dev).to(dtype)
    ck = torch.load(a.proj, map_location=dev, weights_only=False)
    sd = ck["projector"] if isinstance(ck, dict) and "projector" in ck else ck
    proj.load_state_dict(sd)
    proj.eval()
    print(f"投影层 OK · {a.proj}", flush=True)

    pid = tok.encode(a.prompt).ids
    images = sorted(IMG_DIR.glob("*.jpg"))
    print(f"图片 {len(images)} 张 · prompt={a.prompt!r}", flush=True)
    lines = []
    for p in images:
        txt = describe(model, proj, enc, proc, tok, Image.open(p).convert("RGB"), pid, a.max_new)
        lines.append(f"{p.name}\t{txt}")
        print(f"  {p.name}: {txt[:120]}", flush=True)
    out = pathlib.Path("/root/autodl-tmp/eval/vlm_scene_probe.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print("写出", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
