# -*- coding: utf-8 -*-
"""用冒烟训出来的投影层做推理：给 3 张 CC-OCR 图，看能不能把文字读出来。

对比基线：同一张图不喂图像（只用提示词）会输出什么。
"""
from __future__ import annotations

import argparse
import base64
import glob
import io
import os
import sys

import torch

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500                     # noqa: E402
from ops.vlm.projector import VisionProjector               # noqa: E402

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/root/autodl-tmp/backup002b/ckpt_stable_step200200.pt")
    ap.add_argument("--proj", default="/root/autodl-tmp/vlm_data/projector_smoke.pt")
    ap.add_argument("--tsv", default="/root/autodl-tmp/vlm_data/raw/ccocr/multi_scene_ocr/*/*.tsv")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=40)
    ap.add_argument("--prompt", default="读取图中文字：")
    a = ap.parse_args()
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    from tokenizers import Tokenizer
    from transformers import AutoImageProcessor, SiglipModel
    from PIL import Image

    dev = "cuda"
    tok = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False, mmap=True)
    arch, vocab = ck["arch"], ck["vocab"]
    sd = {strip(k): v for k, v in ck["model"].items()}
    model = GPT500(vocab=vocab, modern=True, tie=True, **arch)
    model.load_state_dict(sd, strict=True)
    model.eval().to(dev, dtype=torch.bfloat16)

    enc = SiglipModel.from_pretrained("google/siglip-so400m-patch14-384",
                                      torch_dtype=torch.bfloat16).to(dev).eval()
    proc = AutoImageProcessor.from_pretrained("google/siglip-so400m-patch14-384")
    st = torch.load(a.proj, map_location="cpu")
    proj = VisionProjector(in_dim=st["in_dim"], hidden=4096,
                           out_dim=arch["d"], depth=2).to(dev).to(torch.bfloat16)
    proj.load_state_dict(st["projector"])
    proj.eval()

    samples = []
    for f in sorted(glob.glob(a.tsv, recursive=True)):
        with open(f, encoding="utf-8", errors="ignore") as fh:
            head = fh.readline().rstrip("\n").split("\t")
            i_img, i_ans = head.index('"image"'), head.index('"answer"')
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) > max(i_img, i_ans) and p[i_ans].strip('"'):
                    img = Image.open(io.BytesIO(base64.b64decode(p[i_img].strip('"')))).convert("RGB")
                    samples.append((img, p[i_ans].strip('"')))
                    break
        if len(samples) >= a.n:
            break

    pid = tok.encode(a.prompt).ids

    @torch.no_grad()
    def gen(use_image):
        curves = []
        for img, gt in samples:
            parts = []
            if use_image:
                pix = proc(images=[img], return_tensors="pt")["pixel_values"].to(dev, torch.bfloat16)
                patches = enc.vision_model(pixel_values=pix).last_hidden_state
                parts.append(proj(patches)[0])
            parts.append(model.tok_emb(torch.tensor(pid, device=dev)))
            emb = torch.cat(parts, 0).unsqueeze(0)
            logits, past = model(torch.zeros(emb.shape[:2], dtype=torch.long, device=dev),
                                 inputs_embeds=emb, use_cache=True)
            out = []
            for _ in range(a.max_new):
                t = int(torch.argmax(logits[0, -1]).item())
                out.append(t)
                if t == 1:
                    break
                logits, past = model(torch.tensor([[t]], device=dev), past, True)
            curves.append((tok.decode(out), gt))
        return curves

    for tag, use_image in (("❌ 不喂图", False), ("✅ 喂图", True)):
        print(f"\n== {tag} ==")
        for i, (txt, gt) in enumerate(gen(use_image), 1):
            print(f"  [{i}] 模型: {txt[:80]!r}")
            print(f"      真值: {gt[:80]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
