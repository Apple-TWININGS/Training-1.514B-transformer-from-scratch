# -*- coding: utf-8 -*-
"""视觉 instruct 对齐：冻结 1.5B 主干 + 冻结 SigLIP，只训投影层（2026-11-26）。

与 train_align.py 的区别：
  · 数据是「图像 + 指令 + 描述」图文对（ALLaVA caption 子集），不是 OCR TSV；
  · 指令/回答都进序列，**只对回答 token 计 loss**；
  · 从 projector_align100_1126.pt 继续（先 OCR 对齐、再场景描述，避免灾难性遗忘用的 lr 更小）。

用法（051）：
  python ops/vlm/train_instruct.py --pairs /root/autodl-tmp/vlm_scene/allava_pairs.jsonl \
      --ckpt /root/autodl-tmp/ckpt_100p/base100p.pt \
      --init-proj /root/autodl-tmp/vlm_data/projector_align100_1126.pt \
      --steps 3000 --batch 4 --lr 3e-4 \
      --out /root/autodl-tmp/vlm_data/projector_scene_1126.pt
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500          # noqa: E402
from ops.vlm.projector import VisionProjector    # noqa: E402

STRIP = ("module.", "_orig_mod.")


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
    arch, vocab, sd = ck["arch"], ck["vocab"], ck["model"]
    sd = {strip(k): v for k, v in sd.items()}
    m = GPT500(vocab=vocab, modern=arch.get("modern", True), tie=True, **arch)
    m.load_state_dict(sd, strict=True)
    m.eval()
    for p in m.parameters():
        p.requires_grad = False
    return m.to(device=dev, dtype=dtype), arch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--ckpt", default="/root/autodl-tmp/ckpt_100p/base100p.pt")
    ap.add_argument("--init-proj", default="/root/autodl-tmp/vlm_data/projector_align100_1126.pt")
    ap.add_argument("--out", default="/root/autodl-tmp/vlm_data/projector_scene_1126.pt")
    ap.add_argument("--siglip", default="google/siglip-so400m-patch14-384")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-ans", type=int, default=128)
    ap.add_argument("--max-q", type=int, default=48)
    ap.add_argument("--log-every", type=int, default=100)
    a = ap.parse_args()

    from PIL import Image
    from tokenizers import Tokenizer
    from transformers import AutoImageProcessor, SiglipModel

    tok = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    model, arch = load_backbone(a.ckpt, dev, dtype)
    enc = SiglipModel.from_pretrained(a.siglip, torch_dtype=dtype).to(dev).eval()
    for p in enc.parameters():
        p.requires_grad = False
    proc = AutoImageProcessor.from_pretrained(a.siglip)
    proj = VisionProjector(in_dim=enc.config.vision_config.hidden_size, hidden=4096,
                           out_dim=arch["d"], depth=2).to(dev).to(dtype)
    if a.init_proj:
        sd = torch.load(a.init_proj, map_location=dev, weights_only=False)
        if isinstance(sd, dict) and "projector" in sd:
            sd = sd["projector"]
        proj.load_state_dict(sd)
        print(f"投影层从 {a.init_proj} 继续", flush=True)
    proj.train()
    opt = torch.optim.AdamW(proj.parameters(), lr=a.lr, betas=(0.9, 0.95))

    pairs = [json.loads(l) for l in pathlib.Path(a.pairs).open(encoding="utf-8") if l.strip()]
    print(f"样本 {len(pairs)} 条", flush=True)
    rnd = random.Random(20261126)
    n_patch = (enc.config.vision_config.image_size // enc.config.vision_config.patch_size) ** 2
    print(f"每图 {n_patch} patch", flush=True)

    t0, step, acc = time.time(), 0, []
    while step < a.steps:
        batch = [rnd.choice(pairs) for _ in range(a.batch)]
        imgs = [Image.open(b["image"]).convert("RGB") for b in batch]
        pix = proc(images=imgs, return_tensors="pt")["pixel_values"].to(dev, dtype=dtype)
        with torch.no_grad():
            patches = enc.vision_model(pixel_values=pix).last_hidden_state
        vis = proj(patches)                                     # [B,N,d]
        qs = [tok.encode(b["prompt"]).ids[: a.max_q] for b in batch]
        ans = [tok.encode(b["answer"]).ids[: a.max_ans] for b in batch]
        T = n_patch + max(len(q) for q in qs) + max(len(x) for x in ans)
        embs, labs = [], []
        for i in range(len(batch)):
            qe = model.tok_emb(torch.tensor(qs[i], device=dev))
            ae = model.tok_emb(torch.tensor(ans[i], device=dev))
            pad = T - n_patch - len(qs[i]) - len(ans[i])
            parts = [vis[i], qe, ae]
            if pad > 0:
                parts.append(torch.zeros(pad, model.tok_emb.weight.shape[1], device=dev, dtype=vis.dtype))
            embs.append(torch.cat(parts, 0))
            #: 答案从「最后一个问题 token 的下一位」开始预测（与 train_align 同样的错位）
            labs.append([-100] * (n_patch + len(qs[i]) - 1) + ans[i] + [-100] * max(0, pad + 1))
        emb = torch.stack(embs, 0)
        lab = torch.tensor(labs, device=dev)
        logits = model(torch.zeros(emb.shape[:2], dtype=torch.long, device=dev), inputs_embeds=emb)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), lab.view(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
        opt.step()
        step += 1
        acc.append(float(loss))
        if step % a.log_every == 0:
            print(f"step {step:5d}  loss {sum(acc)/len(acc):.4f}  {time.time()-t0:.0f}s", flush=True)
            acc = []
    sd = {"projector": proj.state_dict(), "arch": arch, "in_dim": enc.config.vision_config.hidden_size,
          "n_patch": n_patch}
    torch.save(sd, a.out)
    print(f"投影层已存 {a.out} · {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
