# -*- coding: utf-8 -*-
"""多模态序列组装 + 训练目标（2026-11-11）

序列形状（对齐 LLaVA 的做法，但更简单）：

    [图像 token × N] [文本 token ...]
      labels:   -100 … -100            （只对文本算 loss）

不做图文交错（那需要 image-text-image 语料，我们没有），
第一版只支持「一张图 + 一段文字」，够做对齐和指令两个阶段。
"""
from __future__ import annotations

import torch

IGNORE = -100


def build_batch(projector, encoder_patches, text_ids, tok, max_len: int = 2048):
    """把一批 (图像 patch, 文本 id) 拼成模型输入。

    参数
      encoder_patches : list[Tensor[N, hidden]]  每张图的 patch 向量（已由编码器取出）
      text_ids        : list[list[int]]          每条样本的文本 id（含 EOS）
    返回 dict：inputs_embeds [B,T,out_dim] · labels [B,T] · n_image
    """
    proj = [projector(p.unsqueeze(0)).squeeze(0) for p in encoder_patches]   # [N, out]
    n_img = proj[0].shape[0]
    outs, labs = [], []
    for img, ids in zip(proj, text_ids):
        ids = ids[: max_len - n_img]
        t = torch.tensor(ids, dtype=torch.long)
        pad = max_len - n_img - len(ids)
        txt_emb = None
        outs.append(img)
        labs.append(torch.full((n_img,), IGNORE, dtype=torch.long))
        outs.append(None)                       # 占位：文本 embedding 由模型内部查表
        labs.append(t)
        if pad > 0:
            outs.append(None)                   # 占位：padding（用 0 id）
            labs.append(torch.full((pad,), IGNORE, dtype=torch.long))
    return {"projected": proj, "labels": labs, "n_image": n_img, "max_len": max_len,
            "out_dim": proj[0].shape[-1]}


def labels_from(ids_list, n_image: int, total_len: int, pad_id: int = 0):
    """给「图像前缀 + 文本 + padding」生成 labels（图像/padding 位置为 IGNORE）。"""
    out = []
    for ids in ids_list:
        lab = [IGNORE] * n_image + list(ids) + [IGNORE] * max(0, total_len - n_image - len(ids))
        out.append(lab[:total_len])
    return torch.tensor(out, dtype=torch.long)


def assemble_embeds(projector_out, tok_emb, ids_list, n_image: int, total_len: int):
    """拼出 inputs_embeds：[B, n_image + len(ids) + pad, dim]。"""
    dim = projector_out[0].shape[-1]
    rows = []
    for img, ids in zip(projector_out, ids_list):
        txt = tok_emb(torch.tensor(ids, dtype=torch.long, device=img.device))
        pad = total_len - n_image - len(ids)
        parts = [img, txt]
        if pad > 0:
            parts.append(torch.zeros(pad, dim, device=img.device, dtype=img.dtype))
        rows.append(torch.cat(parts, dim=0))
    return torch.stack(rows, dim=0)
