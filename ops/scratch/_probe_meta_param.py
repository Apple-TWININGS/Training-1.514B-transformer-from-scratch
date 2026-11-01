"""能不能在 meta device 上实例化 1B，数参数而不吃 4GB 内存。"""
import sys
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402
from research.pretrain500 import GPT500  # noqa: E402

ARCH = dict(d=1536, n_layer=32, n_head=12, n_kv=2, hidden=5120, max_seq=2048,
            modern=True, tie=True)

with torch.device("meta"):
    m = GPT500(65536, **ARCH)
n = sum(p.numel() for p in m.parameters())
print("params:", f"{n:,}", "torch", torch.__version__)
