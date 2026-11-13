# -*- coding: utf-8 -*-
"""视觉冒烟：SigLIP + 投影器 + 图文对齐（ALLaVA 版）（2026-11-13）

COCO 那份 parquet 只有 image/objects、没有 caption，所以改用 ALLaVA：
  json: /root/autodl-tmp/vlm/allava/ALLaVA-Caption-LAION-4V.json（含 conversations）
  zip : /root/autodl-tmp/vlm/allava/images_0.zip（images/<id>.jpeg）
验证的唯一假设：**投影器输出尺度必须与词嵌入对齐**（旧坑 1800× 失衡）。
"""
from __future__ import annotations

import io
import json
import os
import time
import zipfile

import numpy as np
import torch
import torch.nn as nn

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
ROOT = "/root/autodl-tmp"
SIGLIP = f"{ROOT}/models/siglip-base-patch16-224"
ALLAVA_JSON = f"{ROOT}/vlm/allava/ALLaVA-Caption-LAION-4V.json"
ALLAVA_ZIP = f"{ROOT}/vlm/allava/images_0.zip"
CKPT500 = f"{ROOT}/ckpt_arms500/M500L_S16.pt"
OUT = f"{ROOT}/vlm_smoke/siglip_projector.pt"
N_PAIRS = 128


def load_allava(n=N_PAIRS):
    from PIL import Image
    pairs = []
    zf = zipfile.ZipFile(ALLAVA_ZIP)
    names = set(zf.namelist())
    with io.open(ALLAVA_JSON, encoding="utf-8") as f:
        head = f.read(20_000_000)
    dec = json.JSONDecoder()
    idx = head.index("[") + 1
    while len(pairs) < n:
        while idx < len(head) and head[idx] in " \n\r\t,":
            idx += 1
        if idx >= len(head):
            break
        try:
            obj, idx = dec.raw_decode(head, idx)
        except ValueError:
            break
        img_path = obj.get("image", "")
        base = os.path.basename(img_path)
        cand = f"images/{base}"
        if cand not in names:
            continue
        cap = ""
        for turn in obj.get("conversations", []):
            if turn.get("from") == "gpt":
                cap = turn.get("value", "")
                break
        if not cap:
            continue
        try:
            img = Image.open(io.BytesIO(zf.read(cand))).convert("RGB")
        except Exception:
            continue
        pairs.append((img, cap))
    zf.close()
    return pairs


def get_siglip():
    from transformers import AutoModel
    return AutoModel.from_pretrained(SIGLIP).vision_model.eval()


def emb_stats():
    ck = torch.load(CKPT500, map_location="cpu", weights_only=False, mmap=True)
    m = ck["model"]
    key = next(k for k in m if k.endswith("tok_emb.weight"))
    w = m[key].float()
    norms = w.norm(dim=1)
    mu, sd = float(norms.mean()), float(norms.std())
    del ck
    return w, mu, sd


def main():
    t0 = time.time()
    from transformers import AutoImageProcessor
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(f"{ROOT}/tokenizer65k/tokenizer.json")
    print("载入 SigLIP …", flush=True)
    vision = get_siglip().cuda()
    proc = AutoImageProcessor.from_pretrained(SIGLIP)
    d_vis = vision.config.hidden_size

    emb, mu, sd = emb_stats()
    d_model = emb.shape[1]
    print(f"词嵌入 {tuple(emb.shape)} · 行范数 {mu:.3f} ± {sd:.3f}", flush=True)
    emb = emb.cuda()

    proj = nn.Sequential(nn.Linear(d_vis, d_model), nn.GELU(), nn.Linear(d_model, d_model)).cuda()
    with torch.no_grad():
        probe = torch.randn(64, d_vis, device="cuda")
        raw = proj(probe).norm(dim=1).mean().item()
        proj[2].weight.mul_(mu / max(raw, 1e-6))
        proj[2].bias.zero_()
        fixed = proj(probe).norm(dim=1).mean().item()
    print(f"投影器输出范数 {raw:.1f} → {fixed:.3f}（目标 {mu:.3f}，比值 {fixed/mu:.2f}×）", flush=True)

    print("读 ALLaVA 图文对 …", flush=True)
    pairs = load_allava()
    print(f"取到 {len(pairs)} 对 · 首条 caption: {pairs[0][1][:70] if pairs else '无'}", flush=True)
    if not pairs:
        raise SystemExit("没取到图文对")

    opt = torch.optim.AdamW(proj.parameters(), lr=1e-3)
    bs, losses = 8, []
    for step in range(100):
        batch = [pairs[(step * bs + i) % len(pairs)] for i in range(bs)]
        pix = proc(images=[b[0] for b in batch], return_tensors="pt")["pixel_values"].cuda()
        with torch.no_grad():
            feats = vision(pixel_values=pix).pooler_output
        vis = proj(feats).unsqueeze(1)
        ids_list = [tok.encode(b[1]).ids[:32] or [1] for b in batch]
        maxlen = max(len(s) for s in ids_list)
        ids = torch.zeros((bs, maxlen), dtype=torch.long, device="cuda")
        for i, s in enumerate(ids_list):
            ids[i, :len(s)] = torch.tensor(s, device="cuda")
        txt = emb[ids]
        x = torch.cat([vis, txt[:, :-1]], dim=1)
        y = torch.cat([torch.full((bs, 1), -100, device="cuda"), ids[:, :-1]], dim=1)
        logits = x @ emb.t()
        loss = nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)).float(),
                                           y.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss))
        if step % 10 == 0:
            print(f"  step {step:3d} · loss {losses[-1]:.3f} · |W2| {proj[2].weight.norm():.2f}"
                  f" · {(time.time()-t0)/60:.1f} min", flush=True)

    head, tail = float(np.mean(losses[:10])), float(np.mean(losses[-10:]))
    with torch.no_grad():
        pn = proj(torch.randn(64, d_vis, device="cuda")).norm(dim=1).mean().item()
    print("\n=== 冒烟结果 ===")
    print(f"  loss {head:.3f} → {tail:.3f}（{(tail-head)/head:+.1%}）")
    print(f"  投影器输出范数 {pn:.3f}（词嵌入 {mu:.3f}，比值 {pn/mu:.2f}×）")
    ok = tail < head * 0.95 and 0.5 < pn / mu < 2.0
    print("  判定：" + ("✅ 尺度对齐、loss 在降，视觉路线可行" if ok else "⚠️ 需检查"))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    torch.save({"proj": proj.state_dict(), "d_vis": d_vis, "d_model": d_model,
                "emb_norm": mu, "losses": losses}, OUT)
    print(f"  已存 {OUT}")


if __name__ == "__main__":
    main()
