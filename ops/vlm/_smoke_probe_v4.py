# -*- coding: utf-8 -*-
"""视觉探针 v4：图文检索（对比学习）——比"预测首词"有意义（2026-11-13 18:25）

v3 的教训：首词几乎总是 "The"，模型只要输出靠近 "The" 的向量就能 98.5%，
那个指标与图像无关，测不出视觉信号。

v4 换成 **图文检索**：
  训练：投影器输出 v 与「该 caption 的词嵌入均值」e 做 InfoNCE（batch 内互为负例）
  评估：留出集上 retrieval@1（64 候选里挑对的），随机基线 1.6%
  对照：尺度对齐 vs 不对齐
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
import torch.nn.functional as F

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
ROOT = "/root/autodl-tmp"
SIGLIP = f"{ROOT}/models/siglip-base-patch16-224"
ALLAVA_JSON = f"{ROOT}/vlm/allava/ALLaVA-Caption-LAION-4V.json"
ALLAVA_ZIP = f"{ROOT}/vlm/allava/images_0.zip"
CKPT500 = f"{ROOT}/ckpt_arms500/M500L_S16.pt"
OUT = f"{ROOT}/vlm_smoke/probe_v4.json"
N = 2000
STEPS = 300
BS = 64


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
    print(f"词嵌入 {tuple(emb.shape)} · 范数 {mu:.4f}", flush=True)

    pairs = load_pairs()
    print(f"图文对 {len(pairs)}", flush=True)

    feats, caps = [], []
    with torch.no_grad():
        for img, cap in pairs:
            pix = proc(images=img, return_tensors="pt")["pixel_values"].cuda()
            feats.append(vision(pixel_values=pix).pooler_output[0].cpu())
            ids = tok.encode(cap).ids[:96]
            if not ids:
                ids = [1]
            caps.append(torch.tensor(ids, device="cuda"))
            if len(feats) % 400 == 0:
                print(f"  编码 {len(feats)}/{len(pairs)}", flush=True)
    feats = torch.stack(feats).cuda()
    #: caption 表示：token 嵌入均值（冻结）
    with torch.no_grad():
        cap_vec = torch.stack([emb[i].mean(0) for i in caps])
        cap_vec = F.normalize(cap_vec, dim=-1)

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

    @torch.no_grad()
    def retrieval(proj, idxs, cand_pool, k=64):
        hits, total = 0, 0
        for s in range(0, len(idxs), k):
            chunk = idxs[s:s + k]
            if len(chunk) < 8:
                break
            v = F.normalize(proj(feats[chunk]), dim=-1)
            sims = v @ cap_vec[cand_pool].t()           # [n, K]
            target = torch.arange(len(chunk), device="cuda")
            #: 候选池 = 本 chunk 对应的 caption（按位置对齐）
            pos = torch.searchsorted(cand_pool, chunk)
            hits += int((sims.argmax(1) == pos).sum())
            total += len(chunk)
        return hits / max(1, total)

    d_vis = vision.config.hidden_size
    results = []
    for align, tag in ((True, "对齐"), (False, "不对齐")):
        proj, raw, start = make_proj(d_vis, align)
        opt = torch.optim.AdamW(proj.parameters(), lr=1e-3)
        for step in range(STEPS):
            idx = tr[torch.randint(0, len(tr), (BS,), device="cuda")]
            v = F.normalize(proj(feats[idx]), dim=-1)
            logits = v @ cap_vec[torch.sort(idx).values].t() / 0.07
            loss = F.cross_entropy(logits, torch.arange(len(idx), device="cuda"))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        #: 留出集检索（64 候选内）
        acc = retrieval(proj, te, torch.sort(te).values)
        r = {"tag": tag, "start_norm": start, "ratio": start / mu,
             "heldout_retrieval@1": acc}
        results.append(r)
        print(f"  [{tag}] 初始范数 {start:.2f}（{start/mu:.2f}×）· 留出 retrieval@1 {acc:.1%}",
              flush=True)

    base = 1 / 64
    a = results[0]
    print("\n=== v4 结论 ===")
    print(f"  随机基线 {base:.1%} · 对齐组 {a['heldout_retrieval@1']:.1%} · "
          f"不对齐组 {results[1]['heldout_retrieval@1']:.1%}")
    ok = a["heldout_retrieval@1"] > 0.15
    print("  判定：" + ("✅ 视觉特征确实能对齐到文本空间（远超随机）"
                      if ok else "⚠️ 信号不足，需改视觉塔/数据"))
    json.dump({"n": len(feats), "n_train": len(tr), "n_heldout": len(te),
               "emb_norm": mu, "runs": results, "minutes": (time.time() - t0) / 60},
              io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"  已存 {OUT} · {(time.time()-t0)/60:.1f} 分钟")


if __name__ == "__main__":
    main()
