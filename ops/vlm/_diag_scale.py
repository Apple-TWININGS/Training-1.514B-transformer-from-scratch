# -*- coding: utf-8 -*-
"""诊断：投影向量与词嵌入的尺度/范数是否可比（退化输出常见于此）。"""
import base64
import glob
import io
import os
import sys

import torch

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500            # noqa: E402
from ops.vlm.projector import VisionProjector      # noqa: E402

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
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from transformers import AutoImageProcessor, SiglipModel
    from PIL import Image

    dev = "cuda"
    dt = torch.bfloat16
    ck = torch.load("/root/autodl-tmp/backup002b/ckpt_stable_step200200.pt",
                    map_location="cpu", weights_only=False, mmap=True)
    arch = ck["arch"]
    m = GPT500(vocab=ck["vocab"], modern=True, tie=True, **arch)
    m.load_state_dict({strip(k): v for k, v in ck["model"].items()}, strict=True)
    m.eval().to(dev, dtype=dt)
    e = m.tok_emb.weight.detach().float()
    print(f"词嵌入: std {e.std():.4f}  mean|.| {e.abs().mean():.4f}  "
          f"平均行范数 {e.norm(dim=1).mean():.3f}")

    enc = SiglipModel.from_pretrained("google/siglip-so400m-patch14-384",
                                      torch_dtype=dt).to(dev).eval()
    proc = AutoImageProcessor.from_pretrained("google/siglip-so400m-patch14-384")
    st = torch.load("/root/autodl-tmp/vlm_data/projector_smoke.pt", map_location="cpu")
    proj = VisionProjector(in_dim=st["in_dim"], hidden=4096, out_dim=arch["d"],
                           depth=2).to(dev).to(dt)
    proj.load_state_dict(st["projector"])
    proj.eval()

    f = sorted(glob.glob("/root/autodl-tmp/vlm_data/raw/ccocr/doc_parsing/doc/*.tsv"))[0]
    with open(f, encoding="utf-8", errors="ignore") as fh:
        head = fh.readline().rstrip("\n").split("\t")
        i_img = head.index('"image"')
        line = fh.readline().rstrip("\n").split("\t")
    img = Image.open(io.BytesIO(base64.b64decode(line[i_img].strip('"')))).convert("RGB")

    with torch.no_grad():
        pix = proc(images=[img], return_tensors="pt")["pixel_values"].to(dev, dt)
        patches = enc.vision_model(pixel_values=pix).last_hidden_state
        print(f"编码器输出: std {patches.float().std():.4f}  "
              f"行范数均值 {patches.float().norm(dim=-1).mean():.3f}")
        vis = proj(patches)
        v = vis[0].float()
        print(f"投影输出  : std {v.std():.4f}  mean|.| {v.abs().mean():.4f}  "
              f"行范数均值 {v.norm(dim=-1).mean():.3f}")
        ratio = e.norm(dim=1).mean() / (v.norm(dim=-1).mean() + 1e-9)
        print(f"→ 尺度比（词嵌入/投影）= {ratio:.3f}（偏离 1 太多就要归一化）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
