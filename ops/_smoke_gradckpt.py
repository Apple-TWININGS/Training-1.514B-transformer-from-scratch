import sys

sys.path.insert(0, "/root/autodl-tmp/rf")
import torch

from research.pretrain500 import GPT500

for ckpt in (False, True):
    m = GPT500(vocab=512, d=64, n_layer=4, n_head=4, n_kv=2, hidden=176,
               max_seq=64, modern=True, tie=True)
    m.grad_ckpt = ckpt
    m.train()
    x = torch.randint(0, 512, (2, 32))
    y = torch.randint(0, 512, (2, 32))
    logits = m(x)
    loss = torch.nn.functional.cross_entropy(logits.view(-1, 512), y.reshape(-1))
    loss.backward()
    g = sum(float(p.grad.abs().sum()) for p in m.parameters() if p.grad is not None)
    print(f"grad_ckpt={ckpt}: loss {loss.item():.4f} · 梯度绝对值之和 {g:.3f} · 有限 {torch.isfinite(loss).item()}")
