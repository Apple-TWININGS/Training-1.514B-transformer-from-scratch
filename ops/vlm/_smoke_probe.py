# -*- coding: utf-8 -*-
"""视觉冒烟 v2：用「首词预测」当探针，同时对照「尺度对齐 vs 不对齐」（2026-11-13）

v1 的教训：只训投影器、把整条 caption 的 LM loss 当指标，等于要求一个冻住的 LM
凭一个向量学会续写——它学不会，所以 loss 恒在 10.27，那不是投影器的问题。

v2 用**线性探针**：投影器输出与词嵌入做点积 → 预测 caption 的第一个 token。
这条路径只依赖「视觉特征 → 嵌入空间」的映射，能在 100 步内看出有没有信号。
并且同时跑两组：
  · 对齐组：初始化后把输出范数缩到词嵌入量级（≈0.87）
  · 不对齐组：保留原始范数（≈几千）
预期：对齐组 loss 显著下降；不对齐组几乎不动。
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
OUT = f"{ROOT}/vlm_smoke/probe_result.json"
N = 160
STEPS = 120


def load_pairs(n=N):
    from PIL import Image
    zf = zipfile.ZipFile(ALLAVA_ZIP)
    names = set(zf.namelist())
    head = io.open(ALLAVA_JSON, encoding="utf-8").read(20_000_000)
    dec = json.JSONDecoder()
    idx = head.index("[") + 1
    pairs = []
    while len(pairs) < n:
        while idx < len(head) and head[idx] in " \n\r\t,":
            idx += 1
        if idx >= len(head):
            break
        try:
            obj, idx = dec.raw_decode(head, idx)
        except ValueError:
            break
        cand = f"images/{os.path.basename(obj.get('image', ''))}"
        if cand not in names:
            continue
        cap = next((t["value"] for t in obj.get("conversations", [])
                    if t.get("from") == "gpt" and t.get("value")), "")
        if not cap:
            continue
        try:
            img = Image.open(io.BytesIO(zf.read(cand))).convert("RGB")
        except Exception:
            continue
        pairs.append((img, cap))
    zf.close()
    return pairs


def emb_and_norm():
    ck = torch.load(CKPT500, map_location="cpu", weights_only=False, mmap=True)
    m = ck["model"]
    w = m[next(k for k in m if k.endswith("tok_emb.weight"))].float()
    del ck
    return w, float(w.norm(dim=1).mean())


def run_group(vision, proc, emb, mu, tok, pairs, align: bool, tag: str):
    d_vis = vision.config.hidden_size
    d_model = emb.shape[1]
    proj = nn.Sequential(nn.Linear(d_vis, d_model), nn.GELU(), nn.Linear(d_model, d_model)).cuda()
    with torch.no_grad():
        probe = torch.randn(64, d_vis, device="cuda")
        raw = proj(probe).norm(dim=1).mean().item()
        if align:
            proj[2].weight.mul_(mu / max(raw, 1e-6))
            proj[2].bias.zero_()
        start_norm = proj(probe).norm(dim=1).mean().item()

    #: 预计算视觉特征 + 目标首 token（省时间）
    feats, targets = [], []
    with torch.no_grad():
        for img, cap in pairs:
            pix = proc(images=img, return_tensors="pt")["pixel_values"].cuda()
            feats.append(vision(pixel_values=pix).pooler_output[0].cpu())
            ids = tok.encode(cap).ids
            targets.append(ids[0] if ids else 1)
    feats = torch.stack(feats).cuda()
    targets = torch.tensor(targets, device="cuda")

    opt = torch.optim.AdamW(proj.parameters(), lr=3e-3)
    bs = 16
    losses = []
    for step in range(STEPS):
        sl = slice((step * bs) % len(feats), ((step * bs) % len(feats)) + bs)
        if sl.stop > len(feats):
            sl = slice(0, bs)
        v = proj(feats[sl])
        logits = v @ emb.t()
        loss = nn.functional.cross_entropy(logits, targets[sl])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss))
    head, tail = float(np.mean(losses[:10])), float(np.mean(losses[-10:]))
    with torch.no_grad():
        end_norm = proj(torch.randn(64, d_vis, device="cuda")).norm(dim=1).mean().item()
    print(f"  [{tag}] 起始范数 {start_norm:.2f}（{start_norm/mu:.1f}× 词嵌入）"
          f" · loss {head:.2f} → {tail:.2f}（{(tail-head)/max(head,1e-9):+.0%}）"
          f" · 末范数 {end_norm:.2f}", flush=True)
    return {"tag": tag, "start_norm": start_norm, "ratio": start_norm / mu,
            "head": head, "tail": tail, "end_norm": end_norm,
            "losses": losses}


def main():
    from transformers import AutoImageProcessor, AutoModel
    from tokenizers import Tokenizer

    t0 = time.time()
    tok = Tokenizer.from_file(f"{ROOT}/tokenizer65k/tokenizer.json")
    vision = AutoModel.from_pretrained(SIGLIP).vision_model.eval().cuda()
    proc = AutoImageProcessor.from_pretrained(SIGLIP)
    emb_cpu, mu = emb_and_norm()
    emb = emb_cpu.cuda()
    print(f"词嵌入 {tuple(emb.shape)} · 行范数 {mu:.4f}", flush=True)

    pairs = load_pairs()
    print(f"图文对 {len(pairs)} · 首条: {pairs[0][1][:60]}", flush=True)

    print("\n=== 两组对照（首词预测，冻结视觉塔与词嵌入）===", flush=True)
    res = [run_group(vision, proc, emb, mu, tok, pairs, True, "对齐"),
           run_group(vision, proc, emb, mu, tok, pairs, False, "不对齐")]

    print("\n=== 结论 ===")
    a, b = res
    print(f"  对齐组：范数 {a['ratio']:.2f}× → loss {a['head']:.2f} → {a['tail']:.2f}")
    print(f"  不对齐组：范数 {b['ratio']:.1f}× → loss {b['head']:.2f} → {b['tail']:.2f}")
    ok = a["tail"] < a["head"] * 0.8 and a["tail"] < b["tail"]
    print("  判定：" + ("✅ 尺度对齐是必要条件，视觉→文本映射可学" if ok else "⚠️ 需再查"))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"pairs": len(pairs), "runs": res, "emb_norm": mu,
               "minutes": (time.time() - t0) / 60},
              io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"  已存 {OUT} · 用时 {(time.time()-t0)/60:.1f} 分钟")


if __name__ == "__main__":
    main()
