"""实测 Muon vs MuonBatched 的单步耗时与数值一致性（1B 配置）。

判据
----
① 速度：批量版应该显著快于逐参数版
② 数值：更新方向应高度一致（NS 本身是 bf16 近似，用相对误差衡量，不求逐位相同）
"""
from __future__ import annotations

import json
import pathlib
import sys

import torch

REPO = pathlib.Path(r"/root/autodl-tmp/evrepo")
sys.path.insert(0, str(REPO))
sys.path.insert(0, "/root/autodl-tmp")
from research.pretrain500 import GPT500, Muon  # noqa: E402
from _muon_batched import MuonBatched, bench  # noqa: E402

ARCH = dict(d=1536, n_layer=32, n_head=12, n_kv=2, hidden=5120, max_seq=2048,
            modern=True, tie=True)


def main():
    dev = "cuda"
    torch.manual_seed(0)
    m = GPT500(65536, **ARCH).to(dev)
    params = [p for p in m.parameters() if p.dim() >= 2]
    print(f"2D 参数 {len(params)} 个 · {sum(p.numel() for p in params)/1e9:.3f}B")

    #: 造一份假梯度
    g = torch.Generator(device=dev).manual_seed(1)
    for p in params:
        p.grad = torch.randn(p.shape, device=dev, generator=g)

    mu_a = Muon(params, lr=0.02)
    mu_b = MuonBatched(params, lr=0.02, chunk=16)

    #: 用同一份权重快照做数值对比
    snap = [p.detach().clone() for p in params]
    grads = [p.grad.detach().clone() for p in params]

    mu_a.step()
    torch.cuda.synchronize()
    delta_a = [p.detach() - s for p, s in zip(params, snap)]

    for p, s, gr in zip(params, snap, grads):
        p.data.copy_(s)
        p.grad = gr.clone()
    mu_b.step()
    torch.cuda.synchronize()
    delta_b = [p.detach() - s for p, s in zip(params, snap)]

    num = sum(float((x - y).abs().sum()) for x, y in zip(delta_a, delta_b))
    den = sum(float(x.abs().sum()) for x in delta_a) + 1e-12
    rel = num / den
    print(f"更新量相对误差 {rel*100:.3f}%（bf16 NS 的预期量级）")

    for p, s, gr in zip(params, snap, grads):
        p.data.copy_(s)
        p.grad = gr.clone()
    t_a = bench(lambda: mu_a.step())
    for p, s, gr in zip(params, snap, grads):
        p.data.copy_(s)
        p.grad = gr.clone()
    t_b = bench(lambda: mu_b.step())

    print(f"\n逐参数 Muon     : {t_a:7.1f} ms")
    print(f"批量 MuonBatched: {t_b:7.1f} ms   （chunk=16）")
    print(f"加速比          : {t_a/max(t_b,1e-9):.2f}×")

    #: 不同 chunk 的影响
    rows = [{"chunk": None, "ms": round(t_a, 1)}]
    for ch in (4, 8, 16, 32):
        mu_c = MuonBatched(params, lr=0.02, chunk=ch)
        for p, s, gr in zip(params, snap, grads):
            p.data.copy_(s)
            p.grad = gr.clone()
        t = bench(lambda: mu_c.step(), iters=8, warmup=2)
        rows.append({"chunk": ch, "ms": round(t, 1)})
        print(f"  chunk={ch:3d}: {t:7.1f} ms")

    out = {"params": len(params),
           "params_b": round(sum(p.numel() for p in params) / 1e9, 3),
           "rel_err_pct": round(rel * 100, 4),
           "per_param_ms": round(t_a, 1), "batched_ms": round(t_b, 1),
           "speedup": round(t_a / max(t_b, 1e-9), 2), "chunks": rows}
    p = pathlib.Path("/root/eval/muon_bench.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写出 {p}")


if __name__ == "__main__":
    main()
