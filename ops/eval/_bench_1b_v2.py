"""1B 训练循环吞吐：逐项消融，量出每一处能省多少（跑在 019 的 A800）。

为什么这样测
------------
上一轮只测了「现状」= 13,809 tok/s / MFU 27%。要判断该改哪里，必须**一项一项**加，
否则不知道收益从哪来。四个变量：
    ① 交叉熵要不要 `.float()`
       现状 `logits.view(-1,V).float()` 会把 1.07e9 个元素的 bf16 升成 fp32：
       多 4.3 GB 中间量，CE 内部再一份 log_softmax。bf16 直接算 CE 通常够用。
    ② 要不要 torch.compile
    ③ micro-batch 多大（8 → 16 → 24），显存 80 GB 的上限在哪
    ④ Muon 那一步占多少（只测 fwd+bwd 做对照）

输出：每个变体的 tok/s、ms/step、峰值显存、以及折算的 20.6B token 工期。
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
OUT = pathlib.Path("/root/eval/bench_1b_v2.json")


def say(m):
    print(m, flush=True)


def build():
    torch.manual_seed(0)
    m = GPT500(VOCAB, **CFG).cuda()
    return m


def make_opts(model):
    from research.pretrain500 import Muon  # type: ignore
    mu = Muon([p for p in model.parameters() if p.dim() >= 2], lr=0.02)
    ad = torch.optim.AdamW([p for p in model.parameters() if p.dim() < 2], lr=3e-4)
    return mu, ad


def bench(name, batch, ce_float, use_compile, skip_opt=False, iters=5, warmup=3):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = build()
    if use_compile:
        model = torch.compile(model, mode="max-autotune", fullgraph=False)
    mu = ad = None
    if not skip_opt:
        mu, ad = make_opts(model)
    x = torch.randint(0, VOCAB, (batch, SEQ), device="cuda")
    y = torch.randint(0, VOCAB, (batch, SEQ), device="cuda")

    def step():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            flat = logits.view(-1, logits.size(-1))
            if ce_float:
                loss = F.cross_entropy(flat.float(), y.view(-1))
            else:
                loss = F.cross_entropy(flat, y.view(-1))
        loss.backward()
        if skip_opt:
            for p in model.parameters():
                p.grad = None
        else:
            mu.step(); mu.zero_grad(set_to_none=True)
            ad.step(); ad.zero_grad(set_to_none=True)
        return float(loss)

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
        say(f"  {name:34s} ❌ OOM")
        del model
        return None
    peak = torch.cuda.max_memory_allocated() / 1e9
    dt = sum(ts) / len(ts)
    tps = batch * SEQ / dt
    hours = TARGET / tps / 3600
    row = {"name": name, "batch": batch, "ce_float": ce_float,
           "compile": use_compile, "skip_opt": skip_opt,
           "tok_per_s": round(tps, 1), "ms_per_step": round(dt * 1000, 1),
           "peak_gb": round(peak, 1), "hours_one_gpu": round(hours, 1),
           "mfu": round(tps * 6 * 1.031906816e9 / 312e12, 3)}
    say(f"  {name:34s} {tps:9,.0f} tok/s · {dt*1000:7.0f} ms · "
        f"{peak:5.1f} GB · MFU {row['mfu']*100:4.1f}% · 20.6B {hours:5.1f}h")
    del model, x, y
    torch.cuda.empty_cache()
    return row


def main():
    say(f"torch {torch.__version__} · {torch.cuda.get_device_name(0)}")
    say(f"flash 可用 {torch.backends.cuda.flash_sdp_enabled()} · "
        f"mem_efficient {torch.backends.cuda.mem_efficient_sdp_enabled()} · "
        f"math {torch.backends.cuda.math_sdp_enabled()}")
    rows = []
    rows.append(bench("① 现状 .float CE + batch8", 8, True, False))
    rows.append(bench("② bf16 CE + batch8", 8, False, False))
    rows.append(bench("③ bf16 CE + compile + batch8", 8, False, True))
    rows.append(bench("④ bf16 CE + compile + batch16", 16, False, True))
    rows.append(bench("⑤ bf16 CE + batch16（不编译）", 16, False, False))
    rows.append(bench("⑥ 只 fwd+bwd（无优化器）batch16", 16, False, False, skip_opt=True))
    rows = [r for r in rows if r]
    if rows:
        best = max(rows, key=lambda r: r["tok_per_s"])
        say("─" * 78)
        say(f"最佳：{best['name']} → {best['tok_per_s']:,.0f} tok/s · "
            f"20.6B 需 {best['hours_one_gpu']}h = {best['hours_one_gpu']/24:.1f} 天 · "
            f"MFU {best['mfu']*100:.1f}%")
        base = rows[0]["tok_per_s"]
        say(f"相对现状加速：{best['tok_per_s']/base:.2f}×")
    OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"写出 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
