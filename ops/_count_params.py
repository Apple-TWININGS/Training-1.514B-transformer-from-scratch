import argparse
import sys

sys.path.insert(0, "/root/autodl-tmp/rf")

import torch

from models.gpt import GPT   # noqa: E402

for layers in (20, 22, 24, 26):
    m = GPT(vocab_size=65536, d=2048, layers=layers, heads=16, kv_heads=4,
            mlp_ratio=2.75, tie=True, block_size=4096)
    n = sum(p.numel() for p in m.parameters())
    print(f"layers={layers:>2d}  params={n/1e9:.3f}B")
