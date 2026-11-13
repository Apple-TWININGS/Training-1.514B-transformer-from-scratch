# -*- coding: utf-8 -*-
"""视觉探针 v3：2,000 对图文，80/20 留出，对照尺度对齐（2026-11-13）

v2 的问题：160 对、无留出，120 步就 loss→0（纯记忆）。
v3 改：
  · 取 2,000 对 ALLaVA（真实长 caption）
  · **80/20 划分**，训练集拟合、留出集判断是否真在学
  · 两组对照：投影器输出范数「对齐词嵌入(≈0.87)」vs「不对齐(放大约 8×)」
  · 指标：留出集 top-1 首词准确率 + 留出 CE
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
OUT = f"{ROOT}/vlm_smoke/probe_v3.json"
N = 2000
STEPS = 400
BS = 32


def load_pairs(n=N):
    from PIL import Image
    zf = zipfile.ZipFile(ALLAVA_ZIP)
    names = set(zf.namelist())
    head = io.open(ALLAVA_JSON, encoding="utf-8").read(120_000_000)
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


def main():
    from transformers import AutoImageProcessor, AutoModel
    from tokenizers import Tokenizer

    t0 = time.time()
    tok = Tokenizer.from_file(f"{ROOT}/tokenizer65k/tokenizer.json")
    vision = AutoModel.from_pretrained(SIGLIP).vision_model.eval().cuda()
    proc = AutoImageProcessor.from_pretrained(SIGLIP)

    ck = torch.load(CKPT500, map_location="cpu", weights_only=False, mmap=True)
    m = ck["model"]
    emb_cpu = m[next(k for k in m if k.endswith("tok_emb.weight"))].float()
    del ck
    mu = float(emb_cpu.norm(dim=1).mean())
    emb = emb_cpu.cuda()
    print(f"词嵌入 {tuple(emb.shape)} · 行范数 {mu:.4f}", flush=True)

    pairs = load_pairs()
    print(f"图文对 {len(pairs)} · 用时 {(time.time()-t0)/60:.1f} min", flush=True)

    #: 预编码（视觉特征 + 首词 id），再切分
    feats, labels = [], []
    with torch.no_grad():
        for k, (img, cap) in enumerate(pairs):
            pix = proc(images=img, return_tensors="pt")["pixel_values"].cuda()
            feats.append(vision(pixel_values=pix).pooler_output[0].cpu())
            ids = tok.encode(cap).ids
            labels.append(ids[0] if ids else 1)
            if (k + 1) % 400 == 0:
                print(f"  编码 {k+1}/{len(pairs)} · {(time.time()-t0)/60:.1f} min", flush=True)
    feats = torch.stack(feats).cuda()
    labels = torch.tensor(labels, device="cuda")

    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(feats), generator=g)
    n_tr = int(len(feats) * 0.8)
    tr, te = perm[:n_tr], perm[n_tr:]
    print(f"训练 {len(tr)} · 留出 {len(te)}", flush=True)

    def make_proj(d_vis, align):
        p = nn.Sequential(nn.Linear(d_vis, emb.shape[1]), nn.GELU(),
                          nn.Linear(emb.shape[1], emb.shape[1])).cuda()
        with torch.no_grad():
            probe = torch.randn(64, d_vis, device="cuda")
            raw = p(probe).norm(dim=1).mean().item()
            if align:
                p[2].weight.mul_(mu / max(raw, 1e-6))
                p[2].bias.zero_()
            start = p(probe).norm(dim=1).mean().item()
        return p, raw, start

    d_vis = vision.config.hidden_size
    results = []
    for align, tag in ((True, "对齐"), (False, "不对齐")):
        proj, raw, start = make_proj(d_vis, align)
        opt = torch.optim.AdamW(proj.parameters(), lr=1e-3)
        curve = []
        for step in range(STEPS):
            idx = tr[torch.randint(0, len(tr), (BS,), device="cuda")]
            logits = proj(feats[idx]) @ emb.t()
            loss = nn.functional.cross_entropy(logits, labels[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            curve.append(float(loss.detach()))
        with torch.no_grad():
            tr_logits = proj(feats[tr]) @ emb.t()
            te_logits = proj(feats[te]) @ emb.t()
            tr_loss = float(nn.functional.cross_entropy(tr_logits, labels[tr]))
            te_loss = float(nn.functional.cross_entropy(te_logits, labels[te]))
            tr_acc = float((tr_logits.argmax(1) == labels[tr]).float().mean())
            te_acc = float((te_logits.argmax(1) == labels[te]).float().mean())
            end_norm = proj(torch.randn(64, d_vis, device="cuda")).norm(dim=1).mean().item()
        r = {"tag": tag, "start_norm": start, "raw_norm": raw, "ratio": start / mu,
             "train_loss": tr_loss, "heldout_loss": te_loss,
             "train_acc": tr_acc, "heldout_acc": te_acc, "end_norm": end_norm,
             "curve_head": float(np.mean(curve[:20])), "curve_tail": float(np.mean(curve[-20:]))}
        results.append(r)
        print(f"  [{tag}] 范数 {start:.2f}（{start/mu:.2f}×）· 训练 loss {tr_loss:.2f} / "
              f"留出 {te_loss:.2f} · 首词准确率 训练 {tr_acc:.1%} / 留出 {te_acc:.1%}",
              flush=True)

    print("\n=== v3 结论 ===")
    a = results[0]
    print(f"  对齐组留出首词准确率 {a['heldout_acc']:.1%}（随机基线 {1/len(emb):.2%}）")
    print(f"  不对齐组留出准确率 {results[1]['heldout_acc']:.1%}")
    ok = a["heldout_acc"] > 0.05 and a["heldout_acc"] > results[1]["heldout_acc"]
    print("  判定：" + ("✅ 视觉→文本映射真实可学，且尺度对齐有效" if ok else "⚠️ 仍看不出信号"))
    json.dump({"n_pairs": len(pairs), "n_train": len(tr), "n_heldout": len(te),
               "emb_norm": mu, "runs": results, "minutes": (time.time() - t0) / 60},
              io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"  已存 {OUT} · 总用时 {(time.time()-t0)/60:.1f} 分钟")


if __name__ == "__main__":
    main()
