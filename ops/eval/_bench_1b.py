"""1B 开训前的地基测量（跑在 019 的 A800 上）。

回答三个开训前必须知道、现在还不知道的问题：
① d1536 / L32 / heads12 / kv2 / FFN5120 / tied / 65k 词表，**真实参数到底是多少**
   （之前 1,031,906,816 是手算的，必须在真代码路径上核一遍）
② 一个 80 GB 卡上，batch 8 × seq 2048 单步 **能吃多快、峰值显存多少**
③ 按实测吞吐，20.6B token（D≈20N 一轮）**要跑多久**

优化器用仓库里真正的 Muon+AdamW（不是纸上 AdamW），否则单步时间会低估。
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import torch

sys.path.insert(0, "/root/autodl-tmp/evrepo")
from research.pretrain500 import GPT500  # noqa: E402

VOCAB = 65536
CFG = dict(d=1536, n_layer=32, n_head=12, n_kv=2, hidden=5120, max_seq=2048,
           modern=True, tie=True)
BATCH, SEQ = 8, 2048
WARMUP, ITERS = 3, 8
TARGET_TOKENS = 20_600_000_000


def n_params(m):
    total = sum(p.numel() for p in m.parameters())
    emb = m.tok_emb.weight.numel()
    #: tied 时 head 与 tok_emb 共享同一张量，不能重复算
    return total, total - emb


def main():
    assert torch.cuda.is_available()
    dev = torch.device("cuda")
    torch.manual_seed(0)
    prop = torch.cuda.get_device_properties(0)
    print(f"GPU {prop.name} · {prop.total_memory/1e9:.1f} GB · torch {torch.__version__}",
          flush=True)

    t0 = time.time()
    model = GPT500(VOCAB, **CFG).to(dev)
    total, nonemb = n_params(model)
    print(f"构建 {time.time()-t0:.1f}s · 参数 {total:,}（非嵌入 {nonemb:,}）", flush=True)

    #: 走 bf16 autocast（训练就是 bf16），权重保持 fp32 主副本
    x = torch.randint(0, VOCAB, (BATCH, SEQ), device=dev)
    y = torch.randint(0, VOCAB, (BATCH, SEQ), device=dev)

    try:
        from research.pretrain500 import Muon  # type: ignore
        opt_muon = Muon([p for p in model.parameters() if p.dim() >= 2], lr=0.02)
        opt_adam = torch.optim.AdamW([p for p in model.parameters() if p.dim() < 2], lr=3e-4)
        stack = "Muon(matrix) + AdamW(rest)"
    except Exception as e:  # noqa: BLE001
        print(f"Muon 不可用（{type(e).__name__}: {e}）→ 退回 AdamW", flush=True)
        opt_muon = None
        opt_adam = torch.optim.AdamW(model.parameters(), lr=3e-4)
        stack = "AdamW(all)"

    def step():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            #: GPT500.forward(idx) 只吃输入、返回 logits（不吃 targets）
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)).float(), y.view(-1))
        loss.backward()
        if opt_muon is not None:
            opt_muon.step(); opt_muon.zero_grad(set_to_none=True)
        opt_adam.step(); opt_adam.zero_grad(set_to_none=True)
        return float(loss)

    tps_list = []
    loss = None
    for i in range(WARMUP + ITERS):
        torch.cuda.synchronize()
        ts = time.time()
        loss = step()
        torch.cuda.synchronize()
        dt = time.time() - ts
        if i >= WARMUP:
            tps = BATCH * SEQ / dt
            tps_list.append(tps)
            print(f"  iter {i-WARMUP+1}/{ITERS}: {dt*1000:7.0f} ms · {tps:8,.0f} tok/s · "
                  f"loss {loss:.4f} · 显存峰值 {torch.cuda.max_memory_allocated()/1e9:.1f} GB",
                  flush=True)

    tps = sum(tps_list) / len(tps_list)
    peak = torch.cuda.max_memory_allocated() / 1e9
    hours = TARGET_TOKENS / tps / 3600
    out = {
        "arch": {"vocab": VOCAB, **CFG},
        "params_total": total, "params_non_embedding": nonemb,
        "batch": BATCH, "seq": SEQ, "optimizer_stack": stack,
        "tok_per_s": tps, "ms_per_step": BATCH * SEQ / tps * 1000,
        "peak_gb": peak,
        "target_tokens": TARGET_TOKENS, "hours_one_gpu": hours,
        "gpu": prop.name, "torch": torch.__version__,
    }
    print("─" * 70, flush=True)
    print(f"吞吐 {tps:,.0f} tok/s · 单步 {out['ms_per_step']:.0f} ms · 峰值 {peak:.1f} GB",
          flush=True)
    print(f"20.6B token 单卡 A800：{hours:.1f} 小时 = {hours/24:.1f} 天；"
          f"两卡数据并行 ≈ {hours/2:.1f} 小时", flush=True)
    p = pathlib.Path("/root/eval/bench_1b.json")
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"写出 {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
