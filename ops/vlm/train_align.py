# -*- coding: utf-8 -*-
"""视觉对齐冒烟：冻结 1.5B 主干 + 冻结 SigLIP，只训投影层（2026-11-11）

数据用 CC-OCR 的 TSV（图片以 base64 内嵌，字段 question/answer），任务形态是
「看图把文字读出来」—— 正好是文档视觉的第一步。

跑法：
  python ops/vlm/train_align.py --ckpt /root/autodl-tmp/ckpt_31b_v2/latest.pt \
      --tsv '/root/autodl-tmp/vlm_data/raw/ccocr/multi_scene_ocr/*/*.tsv' \
      --n-samples 2000 --steps 300 --batch 4 --lr 1e-3
"""
from __future__ import annotations

import argparse
import base64
import glob
import io
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/repo")
from modelscope import snapshot_download                      # noqa: E402
from research.pretrain500 import GPT500                        # noqa: E402
from ops.vlm.projector import VisionProjector                  # noqa: E402

STRIP = ("module.", "_orig_mod.")


def strip(k):
    changed = True
    while changed:
        changed = False
        for p in STRIP:
            if k.startswith(p):
                k = k[len(p):]
                changed = True
    return k


def load_backbone(path, device, dtype):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    arch, vocab, sd = ck["arch"], ck["vocab"], ck["model"]
    sd = {strip(k): v for k, v in sd.items()}
    m = GPT500(vocab=vocab, modern=arch.get("modern", True), tie=True, **arch)
    m.load_state_dict(sd, strict=True)
    m.eval()
    for p in m.parameters():
        p.requires_grad = False
    m.to(device=device, dtype=dtype)
    return m, arch, vocab


def read_ccocr(tsv_glob, n, tokenizer):
    """返回 [(PIL.Image, text_ids)]。TSV 字段：index/image(base64)/question/answer/..."""
    files = sorted(glob.glob(tsv_glob, recursive=True))
    out = []
    for f in files:
        with open(f, encoding="utf-8", errors="ignore") as fh:
            head = fh.readline().rstrip("\n").split("\t")
            try:
                i_img = head.index('"image"')
                i_ans = head.index('"answer"')
            except ValueError:
                continue
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) <= max(i_img, i_ans):
                    continue
                try:
                    raw = base64.b64decode(parts[i_img].strip('"'))
                    from PIL import Image
                    img = Image.open(io.BytesIO(raw)).convert("RGB")
                except Exception:
                    continue
                ans = parts[i_ans].strip('"')
                if not ans:
                    continue
                out.append((img, tokenizer.encode(ans).ids))
                if len(out) >= n:
                    return out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/root/autodl-tmp/ckpt_31b_v2/latest.pt")
    ap.add_argument("--tsv", default="/root/autodl-tmp/vlm_data/raw/ccocr/multi_scene_ocr/*/*.tsv")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--n-samples", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-text", type=int, default=192)
    ap.add_argument("--prompt", default="读取图中文字：")
    ap.add_argument("--siglip", default="google/siglip-so400m-patch14-384")
    ap.add_argument("--out", default="/root/autodl-tmp/vlm_data/projector_smoke.pt")
    ap.add_argument("--init-proj", default="", help="从已有 projector 权重继续（100%% 主干续训用）")
    a = ap.parse_args()

    from tokenizers import Tokenizer
    from transformers import AutoImageProcessor, SiglipModel
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    tok = Tokenizer.from_file(a.tok)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32

    t0 = time.time()
    model, arch, vocab = load_backbone(a.ckpt, dev, dtype)
    print(f"主干载入 {time.time()-t0:.0f}s · {arch['n_layer']} 层 · vocab {vocab}", flush=True)

    enc = SiglipModel.from_pretrained(a.siglip, torch_dtype=dtype).to(dev).eval()
    for p in enc.parameters():
        p.requires_grad = False
    proc = AutoImageProcessor.from_pretrained(a.siglip)
    proj = VisionProjector(in_dim=enc.config.vision_config.hidden_size,
                           hidden=4096, out_dim=arch["d"], depth=2).to(dev).to(dtype)
    if a.init_proj:
        sd = torch.load(a.init_proj, map_location=dev, weights_only=False)
        if isinstance(sd, dict) and "projector" in sd:
            sd = sd["projector"]
        proj.load_state_dict(sd)
        print(f'投影层从 {a.init_proj} 继续', flush=True)
    opt = torch.optim.AdamW(proj.parameters(), lr=a.lr, betas=(0.9, 0.95))

    t0 = time.time()
    data = read_ccocr(a.tsv, a.n_samples, tok)
    print(f"样本 {len(data)} 条 · 读取 {time.time()-t0:.0f}s", flush=True)
    if not data:
        print("没有数据，检查 --tsv")
        return 1

    pid = tok.encode(a.prompt).ids
    print(f"提示词 {len(pid)} token: {a.prompt!r}", flush=True)
    import random
    rnd = random.Random(0)
    n_patch = (enc.config.vision_config.image_size // enc.config.vision_config.patch_size) ** 2
    print(f"每图 {n_patch} patch · 投影 {enc.config.vision_config.hidden_size}→{arch['d']}", flush=True)

    step = 0
    t0 = time.time()
    while step < a.steps:
        batch = [rnd.choice(data) for _ in range(a.batch)]
        imgs = [b[0] for b in batch]
        pix = proc(images=imgs, return_tensors="pt")["pixel_values"].to(dev, dtype=dtype)
        with torch.no_grad():
            patches = enc.vision_model(pixel_values=pix).last_hidden_state
        vis = proj(patches)                                   # [B, N, d]
        ids = [b[1][: a.max_text] for b in batch]
        T = n_patch + len(pid) + max(len(x) for x in ids)
        emb, labs = [], []
        for i, seq in enumerate(ids):
            txt = model.tok_emb(torch.tensor(pid + seq, device=dev))
            pad = T - n_patch - len(pid) - len(seq)
            parts = [vis[i], txt]
            if pad > 0:
                parts.append(torch.zeros(pad, model.tok_emb.weight.shape[1],
                                         device=dev, dtype=vis.dtype))
            emb.append(torch.cat(parts, 0))
            #: ⚠️ 标签要错开一位：位置 j 的标签是「j-1 位置的预测目标」。
            #: 2026-11-12 踩过：按 1:1 对齐会让模型学成「复制输入 token」，
            #: loss 降到 0.08 但生成退化成重复。正确答案从位置 P-1 开始标。
            labs.append([-100] * (n_patch + len(pid) - 1) + seq + [-100] * max(0, pad + 1))
        emb = torch.stack(emb, 0)
        lab = torch.tensor(labs, device=dev)
        logits = model(torch.zeros(emb.shape[:2], dtype=torch.long, device=dev),
                       inputs_embeds=emb)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(),
                               lab.view(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        if step % 10 == 0 or step == 1:
            print(f"step {step:4d}  loss {loss.item():.4f}  "
                  f"{time.time()-t0:.0f}s", flush=True)

    torch.save({"projector": proj.state_dict(), "arch": arch,
                "in_dim": enc.config.vision_config.hidden_size,
                "n_patch": n_patch}, a.out)
    print(f"投影层已存 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
