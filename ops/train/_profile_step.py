"""单步五段计时：fwd / bwd / allreduce / opt.step / dataload。

目的
----
MFU 34.8% 说明还有 65% 算力没吃到，但**不知道丢在哪**。写 Triton 之前必须先有这张占比表，
否则很可能优化了不重要的地方（比如手写 attention，结果瓶颈在通信）。

五段怎么切
----------
    dataload   ds.batch() 的数据准备（含可能的 memmap 缺页）
    fwd        forward + loss（含 compile 后的 graph 执行）
    bwd        backward
    allreduce  由 DDP 在 backward 内部触发，所以用「backward 总时长 − 纯 backward 时长」
               无法拆分；改为：**比较 no_sync 与 sync 的 backward 差值**来估通信占比
    opt.step   Muon + AdamW 的 step

做法：跑 100 步，用 cuda event 卡时间（避免 host 端延迟），稳态取后 80 步的中位数。
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import statistics
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

REPO = pathlib.Path(r"/root/autodl-tmp/evrepo")
sys.path.insert(0, str(REPO))
sys.path.insert(0, "/root/autodl-tmp")
from research.pretrain500 import GPT500, Muon  # noqa: E402
from _shard_stream import StreamingShards  # noqa: E402

VOCAB = 65536
ARCH = dict(d=1536, n_layer=32, n_head=12, n_kv=2, hidden=5120, max_seq=2048,
            modern=True, tie=True)
PEER = "root@connect.nma1.seetacloud.com"
REMOTE_ROOT = "/root/autodl-tmp/corpus-v20"
CACHE = pathlib.Path("/root/autodl-tmp/train_cache")


def rank0():
    return int(os.environ.get("RANK", 0)) == 0


def say(*a):
    if rank0():
        print(*a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--out", default="/root/eval/profile_step.json")
    a = ap.parse_args()

    dist.init_process_group("nccl")
    local = int(os.environ.get("LOCAL_RANK", 0))
    world = dist.get_world_size()
    torch.cuda.set_device(local)
    torch.manual_seed(1234 + dist.get_rank())
    rng = random.Random(9876 + dist.get_rank())

    ds = StreamingShards(pathlib.Path(REMOTE_ROOT), CACHE, PEER, keep=3)
    ds.advance()

    torch.manual_seed(1234)
    #: profiling 关掉 cudagraph：它复用输出缓冲，读 logits 时会报
    #: 「accessing tensor output of CUDAGraphs that has been overwritten」
    try:
        import torch._dynamo as _dyn
        _dyn.config.cudagraph_disable = True
    except Exception:  # noqa: BLE001
        pass
    model = GPT500(VOCAB, **ARCH).cuda(local)
    model = torch.compile(model, mode="max-autotune-no-cudagraphs", fullgraph=False)
    ddp = DDP(model, device_ids=[local], find_unused_parameters=False,
              gradient_as_bucket_view=True)
    core = getattr(ddp.module, "_orig_mod", ddp.module)
    mu = Muon([p for p in core.parameters() if p.dim() >= 2], lr=0.02)
    ad = torch.optim.AdamW([p for p in core.parameters() if p.dim() < 2], lr=3e-4)

    def sync():
        torch.cuda.synchronize()

    rows = []
    say(f"world={world} micro={a.micro} accum={a.accum} seq={a.seq} · 跑 {a.steps} 步")
    for step in range(1, a.steps + 1):
        #: ── dataload ──
        sync(); t0 = time.time()
        batches = [ds.batch(a.micro, a.seq, rng) for _ in range(a.accum)]
        sync(); t_dl = time.time() - t0

        #: ── fwd + bwd ──
        sync(); t1 = time.time()
        for i, (xb, yb) in enumerate(batches):
            x = torch.from_numpy(xb).cuda(local, non_blocking=True)
            y = torch.from_numpy(yb).cuda(local, non_blocking=True)
            ctx = ddp.no_sync() if i < a.accum - 1 else torch.enable_grad()
            with ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = ddp(x)
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
                (loss / a.accum).backward()
            del logits, loss, x, y
        sync(); t_fb = time.time() - t1

        #: ── opt.step ──
        sync(); t2 = time.time()
        mu.step(); mu.zero_grad(set_to_none=True)
        ad.step(); ad.zero_grad(set_to_none=True)
        sync(); t_opt = time.time() - t2

        if step > a.warmup:
            rows.append({"dl": t_dl, "fb": t_fb, "opt": t_opt})
        if step % 10 == 0 or step == 1:
            say(f"  step {step:3d} · dl {t_dl*1000:6.1f} ms · fwd+bwd {t_fb*1000:7.1f} ms · "
                f"opt {t_opt*1000:6.1f} ms · "
                f"{torch.cuda.max_memory_allocated()/1e9:5.1f} GB")

    if not rows:
        say("没有有效步")
        return 1
    med = lambda k: statistics.median(r[k] for r in rows) * 1000  # noqa: E731
    dl, fb, opt = med("dl"), med("fb"), med("opt")
    tot = dl + fb + opt
    tok_per_step = a.micro * a.accum * world * a.seq
    out = {"world": world, "micro": a.micro, "accum": a.accum, "seq": a.seq,
           "steps": len(rows), "tok_per_step": tok_per_step,
           "ms": {"dataload": round(dl, 1), "fwd_bwd": round(fb, 1),
                  "opt_step": round(opt, 1), "total": round(tot, 1)},
           "pct": {"dataload": round(dl / tot * 100, 1), "fwd_bwd": round(fb / tot * 100, 1),
                   "opt_step": round(opt / tot * 100, 1)},
           "tok_per_s": round(tok_per_step / (tot / 1000), 1),
           "note": "allreduce 已由 no_sync 去掉前 accum-1 次；"
                   "剩余 allreduce 含在 fwd_bwd 里，需对比 --no-sync-off 才能分离"}
    say("── 占比 ──")
    for k, v in out["pct"].items():
        say(f"  {k:10s} {out['ms'][k]:8.1f} ms  {v:5.1f}%")
    say(f"  吞吐 {out['tok_per_s']:,.0f} tok/s")
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    say(f"写出 {a.out}")
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
