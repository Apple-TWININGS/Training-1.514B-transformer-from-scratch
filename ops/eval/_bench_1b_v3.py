"""再测两组：用梯度检查点把显存换出来，看能不能把 micro-batch 抬到 16/32。

背景：batch8 峰值已 68.9 GB（80 GB 卡的 86%），batch16 直接 OOM。梯度检查点
把激活重算一遍，省下的显存用来装更大的 batch —— 通常在大 vocab 深度模型上
是「+30% 计算换 2× batch」，净收益取决于 GEMM 有多大。这里一次量清楚。
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/autodl-tmp/evrepo")
from research.pretrain500 import GPT500  # noqa: E402

VOCAB = 65536
CFG = dict(d=1536, n_layer=32, n_head=12, n_kv=2, hidden=5120, max_seq=2048,
           modern=True, tie=True)
SEQ = 2048
TARGET = 20_600_000_000
OUT = pathlib.Path("/root/eval/bench_1b_v3.json")


def say(m):
    print(m, flush=True)


def bench(name, batch, use_compile, ckpt, iters=4, warmup=2):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(0)
    model = GPT500(VOCAB, **CFG).cuda()
    if ckpt:
        #: 非重入式检查点：对每个 Block 包一层，反向时重算前向
        from torch.utils.checkpoint import checkpoint
        blocks = model.blocks

        class _Wrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x, *a):
                return checkpoint(self.m, x, *a, use_reentrant=False)

        model.blocks = torch.nn.ModuleList([_Wrap(b) for b in blocks])
    if use_compile:
        model = torch.compile(model, mode="max-autotune", fullgraph=False)
    from research.pretrain500 import Muon  # type: ignore
    mu = Muon([p for p in (model.parameters() if not use_compile else model._orig_mod.parameters())
               if p.dim() >= 2], lr=0.02)
    ad = torch.optim.AdamW([p for p in (model.parameters() if not use_compile else model._orig_mod.parameters())
                            if p.dim() < 2], lr=3e-4)
    x = torch.randint(0, VOCAB, (batch, SEQ), device="cuda")
    y = torch.randint(0, VOCAB, (batch, SEQ), device="cuda")

    def step():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        loss.backward()
        mu.step(); mu.zero_grad(set_to_none=True)
        ad.step(); ad.zero_grad(set_to_none=True)

    ts = []
    try:
        for i in range(warmup + iters):
            torch.cuda.synchronize()
            t0 = time.time()
            step()
            torch.cuda.synchronize()
            dt = time.time() - t0
            if i >= warmup:
                ts.append(dt)
    except torch.cuda.OutOfMemoryError:
        say(f"  {name:38s} ❌ OOM")
        del model
        torch.cuda.empty_cache()
        return None
    peak = torch.cuda.max_memory_allocated() / 1e9
    dt = sum(ts) / len(ts)
    tps = batch * SEQ / dt
    hours = TARGET / tps / 3600
    row = {"name": name, "batch": batch, "compile": use_compile, "ckpt": ckpt,
           "tok_per_s": round(tps, 1), "ms_per_step": round(dt * 1000, 1),
           "peak_gb": round(peak, 1), "hours_one_gpu": round(hours, 1),
           "mfu": round(tps * 6 * 1.031906816e9 / 312e12, 3)}
    say(f"  {name:38s} {tps:9,.0f} tok/s · {dt*1000:7.0f} ms · {peak:5.1f} GB · "
        f"MFU {row['mfu']*100:4.1f}% · 20.6B {hours:5.1f}h")
    del model, x, y
    torch.cuda.empty_cache()
    return row


def main():
    rows = []
    rows.append(bench("⑦ 编译 + 检查点 + batch16", 16, True, True))
    rows.append(bench("⑧ 编译 + 检查点 + batch32", 32, True, True))
    rows.append(bench("⑨ 检查点(不编译) + batch16", 16, False, True))
    rows = [r for r in rows if r]
    if rows:
        best = max(rows, key=lambda r: r["tok_per_s"])
        say("─" * 78)
        say(f"最佳 {best['name']} → {best['tok_per_s']:,.0f} tok/s · MFU {best['mfu']*100:.1f}% · "
            f"20.6B {best['hours_one_gpu']}h = {best['hours_one_gpu']/24:.1f} 天")
    OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"写出 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
