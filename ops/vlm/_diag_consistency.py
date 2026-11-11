# -*- coding: utf-8 -*-
"""训练/推理一致性诊断：同一张图，训练式前向 vs 生成式解码。

输出：
  · 训练口径的 loss（应接近训练日志里的 0.05）
  · 在答案位置上的 argmax 预测（前 8 个，和真值比）
  · 无 cache 的逐 token 生成（排除 KV cache 的问题）
"""
import base64
import glob
import io
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500            # noqa: E402
from ops.vlm.projector import VisionProjector      # noqa: E402

STRIP = ("module.", "_orig_mod.")
PROMPT = "读取图中文字："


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
    from tokenizers import Tokenizer
    from transformers import AutoImageProcessor, SiglipModel
    from PIL import Image

    dev, dt = "cuda", torch.bfloat16
    tok = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ck = torch.load("/root/autodl-tmp/backup002b/ckpt_stable_step200200.pt",
                    map_location="cpu", weights_only=False, mmap=True)
    arch = ck["arch"]
    model = GPT500(vocab=ck["vocab"], modern=True, tie=True, **arch)
    model.load_state_dict({strip(k): v for k, v in ck["model"].items()}, strict=True)
    model.eval().to(dev, dtype=dt)

    enc = SiglipModel.from_pretrained("google/siglip-so400m-patch14-384",
                                      torch_dtype=dt).to(dev).eval()
    proc = AutoImageProcessor.from_pretrained("google/siglip-so400m-patch14-384")
    st = torch.load("/root/autodl-tmp/vlm_data/projector_smoke.pt", map_location="cpu")
    proj = VisionProjector(in_dim=st["in_dim"], hidden=4096, out_dim=arch["d"], depth=2)
    proj.load_state_dict(st["projector"])
    proj.to(dev, dt).eval()

    pid = tok.encode(PROMPT).ids
    samples = []
    for f in sorted(glob.glob("/root/autodl-tmp/vlm_data/raw/ccocr/multi_scene_ocr/*/*.tsv")):
        with open(f, encoding="utf-8", errors="ignore") as fh:
            head = fh.readline().rstrip("\n").split("\t")
            i_img, i_ans = head.index('"image"'), head.index('"answer"')
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) > max(i_img, i_ans) and p[i_ans].strip('"'):
                    img = Image.open(io.BytesIO(base64.b64decode(p[i_img].strip('"')))).convert("RGB")
                    samples.append((img, p[i_ans].strip('"')))
                    break
        if len(samples) >= 2:
            break

    for k, (img, ans) in enumerate(samples, 1):
        ids = tok.encode(ans).ids[:120]
        with torch.no_grad():
            pix = proc(images=[img], return_tensors="pt")["pixel_values"].to(dev, dt)
            patches = enc.vision_model(pixel_values=pix).last_hidden_state
            vis = proj(patches)[0]                              # [N, d]
            txt = model.tok_emb(torch.tensor(pid + ids, device=dev))
            emb = torch.cat([vis.unsqueeze(0), txt.unsqueeze(0)
                             if txt.dim() == 3 else txt], 0) if False else \
                torch.cat([vis, txt], 0).unsqueeze(0)
            logits = model(torch.zeros(emb.shape[:2], dtype=torch.long, device=dev),
                           inputs_embeds=emb)
            lab = torch.tensor([[-100] * (vis.shape[0] + len(pid) - 1) + ids + [-100]], device=dev)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(),
                                   lab.view(-1), ignore_index=-100)
            start = vis.shape[0] + len(pid) - 1   #: 该位置预测答案第 0 个 token
            preds = [int(torch.argmax(logits[0, start + i]).item()) for i in range(8)]
        print(f"\n[{k}] 训练口径 loss {loss.item():.4f}")
        print(f"    预测前 8: {[tok.decode([t]) for t in preds]}")
        print(f"    真值前 8: {[tok.decode([t]) for t in ids[:8]]}")
        print(f"    真值文本: {ans[:60]!r}")

        #: 无 cache 的贪心（每步重算整段）
        cur = list(pid)
        out = []
        with torch.no_grad():
            for _ in range(12):
                t_ids = model.tok_emb(torch.tensor(cur, device=dev))
                e = torch.cat([vis, t_ids], 0).unsqueeze(0)
                lg = model(torch.zeros(e.shape[:2], dtype=torch.long, device=dev),
                           inputs_embeds=e)
                nt = int(torch.argmax(lg[0, -1]).item())
                out.append(nt)
                cur.append(nt)
        print(f"    无cache生成: {tok.decode(out)!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
