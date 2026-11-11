# -*- coding: utf-8 -*-
"""SigLIP 视觉编码器封装（冻结，2026-11-11）

只做三件事：加载 → 前向取 patch 向量 → 强制冻结。
**不在仓库里塞权重**：首次使用时由 transformers 下载（约 1.6 GB）。
"""
from __future__ import annotations

import torch
import torch.nn as nn

DEFAULT_ID = "google/siglip-so400m-patch14-384"


class SigLIPEncoder(nn.Module):
    def __init__(self, model_id: str = DEFAULT_ID, device: str = "cuda",
                 dtype: torch.dtype = torch.float32, image_size: int = 384):
        super().__init__()
        try:
            from transformers import AutoModel, AutoProcessor
        except ImportError as e:                    # noqa: BLE001
            raise RuntimeError("需要 transformers：pip install transformers") from e
        self.model_id = model_id
        self.image_size = image_size
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id, torch_dtype=dtype)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.dtype = dtype
        self.device = device
        self.model.to(device)
        self.hidden = int(self.model.config.vision_config.hidden_size)

    @property
    def n_patches(self) -> int:
        cfg = self.model.config.vision_config
        return (cfg.image_size // cfg.patch_size) ** 2

    @torch.no_grad()
    def encode_pixels(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """[B, 3, H, W] → [B, N, hidden]（冻结编码器，无梯度）。"""
        pixel_values = pixel_values.to(device=self.device, dtype=self.dtype)
        out = self.model.vision_model(pixel_values=pixel_values)
        return out.last_hidden_state

    def preprocess(self, images):
        """PIL 图列表 → pixel_values。"""
        return self.processor(images=images, return_tensors="pt")["pixel_values"]


class DummyEncoder(nn.Module):
    """离线测试用：返回可复现的假 patch 向量，形状与真编码器一致。"""

    def __init__(self, hidden: int = 1152, n_patches: int = 256):
        super().__init__()
        self.hidden = hidden
        self._n = n_patches

    @property
    def n_patches(self) -> int:
        return self._n

    def encode_pixels(self, pixel_values: torch.Tensor) -> torch.Tensor:
        b = pixel_values.shape[0]
        g = torch.Generator().manual_seed(0)
        return torch.randn(b, self._n, self.hidden, generator=g)
