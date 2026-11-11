# -*- coding: utf-8 -*-
"""视觉侧的自测（本地 CPU，小维度，不需要真模型）。

覆盖：投影层形状 / LoRA 注入与"初始等价" / labels 掩码 / embedding 组装。
"""
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ops.vlm.data import assemble_embeds, labels_from              # noqa: E402
from ops.vlm.projector import (LoRALinear, VisionProjector,       # noqa: E402
                               count_trainable, inject_lora)

IGNORE = -100


class TinyBlock(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.wq = nn.Linear(d, d)
        self.w1 = nn.Linear(d, d * 2)
        self.w2 = nn.Linear(d * 2, d)

    def forward(self, x):
        return self.w2(self.w1(self.wq(x)))


class TinyModel(nn.Module):
    def __init__(self, d=32, n=2):
        super().__init__()
        self.blocks = nn.ModuleList([TinyBlock(d) for _ in range(n)])

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x


def test_projector_shape():
    p = VisionProjector(in_dim=16, hidden=64, out_dim=24, depth=2)
    y = p(torch.randn(3, 10, 16))
    assert y.shape == (3, 10, 24), y.shape


def test_lora_injection_count_and_identity():
    torch.manual_seed(0)
    m = TinyModel(d=32, n=3)
    x = torch.randn(2, 32)
    base_out = m(x).clone()
    n = inject_lora(m, r=4, targets=("wq", "w1"))
    assert n == 6, n
    after = m(x)
    #: 注入后 B=0 → 增量恒为 0，输出必须与原模型逐元素相同
    assert torch.allclose(base_out, after, atol=1e-6)
    tr, tot = count_trainable(m)
    assert tr < tot, (tr, tot)


def test_lora_forward_matches_formula():
    lin = nn.Linear(8, 4)
    lora = LoRALinear(lin, r=2, alpha=4.0)
    with torch.no_grad():
        lora.A.normal_()
        lora.B.normal_()
    x = torch.randn(3, 8)
    expect = lin(x) + (4.0 / 2) * (x @ lora.A.T) @ lora.B.T
    assert torch.allclose(lora(x), expect, atol=1e-5)


def test_labels_mask_images_and_padding():
    lab = labels_from([[5, 6, 7]], n_image=4, total_len=9, pad_id=0)
    assert lab.shape == (1, 9)
    assert (lab[0, :4] == IGNORE).all()
    assert lab[0, 4:7].tolist() == [5, 6, 7]
    assert (lab[0, 7:] == IGNORE).all()


def test_assemble_embeds_shape():
    proj = VisionProjector(in_dim=8, hidden=16, out_dim=12, depth=2)
    patches = [torch.randn(5, 8), torch.randn(5, 8)]
    with torch.no_grad():
        projected = [proj(p.unsqueeze(0)).squeeze(0) for p in patches]
    emb = nn.Embedding(100, 12)
    out = assemble_embeds(projected, emb, [[1, 2, 3], [4, 5]], n_image=5, total_len=10)
    assert out.shape == (2, 10, 12), out.shape


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  ok  {name}")
            except AssertionError as e:
                fails += 1
                print(f"  FAIL {name}: {e}")
    print("全部通过" if not fails else f"{fails} 个失败")
    sys.exit(1 if fails else 0)
