# -*- coding: utf-8 -*-
"""视觉侧组件：投影层 + LoRA 注入（2026-11-11）

方案（用户 2026-11-11 拍板）：
  ① 冻结 SigLIP-400M 视觉编码器
  ② 训一个 2 层 MLP 投影（patch 向量 → 2304 维）
  ③ 两阶段：先对齐（只训投影），再指令（投影 + LoRA）
  ④ 主干不动 —— 保护已训好的文本能力

⚠️ 这是 **适配器多模态（late fusion）**，不是「原生多模态」。
   文本基座是我们从零训的；视觉编码器是开源冻结的，必须在文档里写明出处。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class VisionProjector(nn.Module):
    """2 层 MLP：patch 向量 → 语言模型 embedding 空间。"""

    def __init__(self, in_dim: int = 1152, hidden: int = 4096, out_dim: int = 2304,
                 depth: int = 2, dropout: float = 0.0, emb_std: float = 0.046):
        super().__init__()
        assert depth >= 1
        layers = []
        d = in_dim
        for i in range(depth - 1):
            layers += [nn.Linear(d, hidden), nn.GELU()]
            if dropout:
                layers.append(nn.Dropout(dropout))
            d = hidden
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)
        #: ⚠️ 关键：把投影输出归一化到「词嵌入的尺度」。
        #: 2026-11-12 实测：不做这一步时投影行范数 ~4039，而词嵌入只有 2.2，
        #: 差 1800 倍 —— 模型把图像当噪声，输出退化成 "::::" 或重复字。
        self.norm = nn.LayerNorm(out_dim)
        self.scale = nn.Parameter(torch.tensor(float(emb_std)))
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """[B, N, in_dim] → [B, N, out_dim]（已归一化到词嵌入尺度）"""
        return self.norm(self.net(patches)) * self.scale


class LoRALinear(nn.Module):
    """冻结原权重，只学一个低秩增量：y = Wx + scale · (x Aᵀ Bᵀ)。"""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / r
        self.A = nn.Parameter(torch.zeros(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)          #: B 初始为 0 → 起始等价于原模型

    def forward(self, x):
        out = self.base(x)
        if x.dtype != self.A.dtype:
            x = x.to(self.A.dtype)
        delta = (x @ self.A.to(x.dtype).T) @ self.B.to(x.dtype).T
        return out + self.scale * delta.to(out.dtype)


def inject_lora(model: nn.Module, r: int = 8, alpha: float = 16.0,
                targets=("wq", "wk", "wv", "wo", "w1", "w2", "w3")) -> int:
    """按属性名把 nn.Linear 换成 LoRALinear，返回替换个数。

    只动 `blocks.*` 里的注意力/MLP 线性层；embedding、head、norm 一律不碰。
    """
    n = 0
    for block in getattr(model, "blocks", []):
        for name in targets:
            mod = getattr(block, name, None)
            if mod is None:
                continue
            if isinstance(mod, LoRALinear):
                continue
            if isinstance(mod, nn.Linear):
                setattr(block, name, LoRALinear(mod, r=r, alpha=alpha))
                n += 1
            elif hasattr(mod, "linear") and isinstance(mod.linear, nn.Linear):
                #: 有些实现把线性层包在子模块里（如 attn.wq = nn.Sequential(...)）
                mod.linear = LoRALinear(mod.linear, r=r, alpha=alpha)
                n += 1
    return n


def count_trainable(model: nn.Module) -> tuple[int, int]:
    tot = sum(p.numel() for p in model.parameters())
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return tr, tot
