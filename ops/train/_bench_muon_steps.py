"""Newton-Schulz 步数与耗时的关系（决定要不要把 5 步降到 3 步）。"""
from __future__ import annotations

import json
import pathlib
import sys

import torch

sys.path.insert(0, "/root/autodl-tmp")
sys.path.insert(0, "/root/autodl-tmp/evrepo")
from research.pretrain500 import GPT500  # noqa: E402
from _muon_batched import MuonBatched, bench  # noqa: E402

ARCH = dict(d=1536, n_layer=32, n_head=12, n_kv=2, hidden=5120, max_seq=2048,
            modern=True, tie=True)


def main():
    m = GPT500(65536, **ARCH).cuda()
    ps = [p for p in m.parameters() if p.dim() >= 2]
    g = torch.Generator(device="cuda").manual_seed(1)
    for p in ps:
        p.grad = torch.randn(p.shape, device="cuda", generator=g)
    snap = [p.detach().clone() for p in ps]
    grads = [p.grad.detach().clone() for p in ps]

    #: 5 步作为参考，比较 3/4 步的更新方向偏差
    def run(steps):
        for p, s, gr in zip(ps, snap, grads):
            p.data.copy_(s)
            p.grad = gr.clone()
        mu = MuonBatched(ps, lr=0.02, ns_steps=steps, chunk=16)
        mu.step()
        torch.cuda.synchronize()
        return [p.detach() - s for p, s in zip(ps, snap)]

    ref = run(5)
    rows = []
    for steps in (5, 4, 3, 2):
        d = run(steps)
        num = sum(float((x - y).abs().sum()) for x, y in zip(d, ref))
        den = sum(float(x.abs().sum()) for x in ref) + 1e-12
        for p, s, gr in zip(ps, snap, grads):
            p.data.copy_(s)
            p.grad = gr.clone()
        mu = MuonBatched(ps, lr=0.02, ns_steps=steps, chunk=16)
        t = bench(lambda: mu.step(), iters=8, warmup=2)
        rel = num / den * 100
        rows.append({"ns_steps": steps, "ms": round(t, 1), "rel_vs_5_pct": round(rel, 3)})
        print(f"  ns_steps={steps}: {t:7.1f} ms · 更新方向相对 5 步偏差 {rel:6.3f}%")

    out = pathlib.Path("/root/eval/muon_ns_steps.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写出 {out}")
    print("\n判据：若 3 步的偏差 <1% 且省下 ~40% 时间，就值得做质量 A/B（同预算训两臂比 loss）")


if __name__ == "__main__":
    main()
