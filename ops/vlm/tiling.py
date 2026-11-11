# -*- coding: utf-8 -*-
"""文档切块（tiling）：让一页 A4 的视觉 token 从 729 涨到 2,916（2026-11-12）

背景：SigLIP-so400m-patch14-384 对整页文档只给 729 token，一页密密麻麻的合同/报表
会被糊成像素块。文献里的标准做法是**切块**：把页面切成 2×2，每块单独过编码器。

   一页 800×1000  →  切成 4 块 400×500（各缩放到 384×384）→ 4 × 729 = 2,916 token
   我们的 max_seq = 4096，加上问题文本完全装得下。

配比配置见 `ops/vlm/mix.json` 的 `tiling` 段。
"""
from __future__ import annotations

import json
import os

TILING = {
    "document": {"tiles": 4, "size": 384},
    "chart": {"tiles": 1, "size": 384},
    "default": {"tiles": 1, "size": 384},
}


def load_tiling(mix_path=None):
    if not mix_path or not os.path.isfile(mix_path):
        return TILING
    try:
        m = json.load(open(mix_path, encoding="utf-8"))
        t = {k: v for k, v in m.get("tiling", {}).items() if not k.startswith("_")}
        return t or TILING
    except Exception:
        return TILING


def split_image(img, tiles: int = 4, size: int = 384):
    """把一张图切成 tiles 块（1/2/4），每块缩放到 size×size。返回 PIL 列表。"""
    from PIL import Image
    w, h = img.size
    out = []
    if tiles <= 1:
        im = img.copy()
        im.thumbnail((size, size))
        return [im]
    cols, rows = (2, 1) if tiles == 2 else (2, 2)
    for r in range(rows):
        for c in range(cols):
            box = (c * w // cols, r * h // rows, (c + 1) * w // cols, (r + 1) * h // rows)
            piece = img.crop(box)
            piece = piece.resize((size, size), Image.BICUBIC)
            out.append(piece)
    return out


def tiling_for(category: str, mix_path=None):
    t = load_tiling(mix_path)
    return t.get(category, t.get("default", {"tiles": 1, "size": 384}))
