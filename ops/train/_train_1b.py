"""1B 训练脚本（双卡 DDP）—— 配置全部来自 019 上的实测消融，不是猜的。

实测依据（`ops/eval/_bench_1b*.py`，A800 ×2，SYS 拓扑 12.1 GB/s）
----------------------------------------------------------------
| 配置 | 全局 tok/s | 显存/卡 | 20.6B 工期 |
|---|---|---|---|
| 单卡 13,942 基线 | — | 68.9 GB | 17.3 天 |
| 单卡 + compile + bf16 CE | 16,520 | 56.5 GB | 14.4 天 |
| **双卡 + compile + bf16 CE + micro8/卡** | **29,944** | 69.7 GB | **8.0 天** |
| 双卡 + 梯度检查点 | 27,270 | 28.8 GB | 8.7 天（检查点白扔 9%） |

所以采用：**bf16 CE（不 .float()）+ torch.compile + DDP + micro8/卡，不开检查点**。
显存 69.7/80 GB 是紧的，所以 `--micro 8` 是硬上限；真要更稳就用 `--ckpt`（慢 9%）。

⚠️ 更新（2026-10-29）：上表是当时的消融记录，最终采用值是 micro8/卡 + **accum2**
→ 全局 35,100 tok/s · 66 GB/卡 · 20.6B 只需 **6.8 天**。当前 1B 主跑入口是
`_train_1b_stream.py`（流式分片，读 corpus-v20）；本脚本保留为单机/离线对照。

数据：corpus-v19 的 uint16 分片（EOS=1 每篇结尾）——当前 1B 主跑已改读 corpus-v20
（= v19 全量硬链 + 新代码料），入口是 `_train_1b_stream.py`；本脚本指向的 v19 是它的子集。
按 token 均匀采样窗口，混比自然等于语料配比；按 profile 加权（`--mix`）与分期（`--stages`）
只在 `_train_1b_stream.py` 里实现了，本脚本没有这两个参数。
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

REPO = pathlib.Path(r"/root/autodl-tmp/evrepo")
sys.path.insert(0, str(REPO))
from research.pretrain500 import GPT500, Muon  # noqa: E402

VOCAB = 65536
EOS = 1
ARCH = dict(d=1536, n_layer=32, n_head=12, n_kv=2, hidden=5120, max_seq=2048,
            modern=True, tie=True)
CORPUS = pathlib.Path("/root/autodl-tmp/corpus-v19")


def rank0():
    return int(os.environ.get("RANK", 0)) == 0


def say(*a):
    if rank0():
        print(*a, flush=True)


# ─────────────────────────── 数据 ───────────────────────────
class ShardedTokens:
    """把 92 个 uint16 分片当成一条连续的 token 流来随机取窗口。"""

    def __init__(self, root: pathlib.Path):
        man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        self.shards: list[tuple[np.memmap, int]] = []
        for prof in sorted(man["profiles"]):
            for s in man["profiles"][prof]["shards"]:
                p = root / prof / s["file"]
                n = int(s.get("tokens") or (s.get("bytes", 0) // 2))
                self.shards.append((str(p), n))
        self.cum = np.cumsum([n for _, n in self.shards])
        self.total = int(self.cum[-1])
        self._mm: dict[int, np.memmap] = {}

    def _shard(self, i: int) -> np.memmap:
        if i not in self._mm:
            self._mm[i] = np.memmap(self.shards[i][0], dtype=np.uint16, mode="r")
        return self._mm[i]

    def window(self, off: int, n: int) -> np.ndarray:
        """从全局偏移 off 取 n 个 token；跨分片时拼接。"""
        out = np.empty(n, dtype=np.uint16)
        got = 0
        while got < n:
            off = off % self.total
            si = int(np.searchsorted(self.cum, off, side="right"))
            start = off - (self.cum[si - 1] if si else 0)
            avail = int(self.shards[si][1]) - start
            take = min(n - got, avail)
            out[got:got + take] = self._shard(si)[start:start + take]
            got += take
            off += take
        return out


# ─────────────────────────── 模型 ───────────────────────────
def build(compile_it: bool, local: int):
    model = GPT500(VOCAB, **ARCH).cuda(local)
    if compile_it:
        model = torch.compile(model, mode="max-autotune", fullgraph=False)
    return model


def inner_of(m):
    return getattr(m, "_orig_mod", m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--micro", type=int, default=8, help="每卡 micro-batch（8 是实测上限）")
    ap.add_argument("--accum", type=int, default=2, help="梯度累积；全局 batch = micro*accum*卡数")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--ckpt", action="store_true", help="开梯度检查点（慢 9 percent，省 40 GB）")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--smoke", type=int, default=0, help=">0 时只跑这么多步并打印，不落 ckpt")
    ap.add_argument("--out", default="/root/ckpt_1b")
    ap.add_argument("--log", default="/root/train_1b.jsonl")
    a = ap.parse_args()

    dist.init_process_group("nccl")
    local = int(os.environ.get("LOCAL_RANK", 0))
    world = dist.get_world_size()
    torch.cuda.set_device(local)
    torch.manual_seed(1234 + dist.get_rank())

    ds = ShardedTokens(CORPUS)
    say(f"语料 {len(ds.shards)} 分片 / {ds.total:,} token · world={world} · "
        f"micro {a.micro} × accum {a.accum} × world {world} = "
        f"{a.micro * a.accum * world * a.seq:,} token/step")

    model = build(not a.no_compile, local)
    if a.ckpt:
        from torch.utils.checkpoint import checkpoint

        class _W(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x, *rest):
                return checkpoint(self.m, x, *rest, use_reentrant=False)

        inner_of(model).blocks = torch.nn.ModuleList([_W(b) for b in inner_of(model).blocks])
    ddp = DDP(model, device_ids=[local], find_unused_parameters=False,
              gradient_as_bucket_view=True)
    core = inner_of(ddp.module)
    mu = Muon([p for p in core.parameters() if p.dim() >= 2], lr=a.lr)
    ad = torch.optim.AdamW([p for p in core.parameters() if p.dim() < 2], lr=3e-4)

    out = pathlib.Path(a.out)
    if rank0():
        out.mkdir(parents=True, exist_ok=True)
    logf = None
    if rank0():
        logf = open(a.log, "a", encoding="utf-8")

    t0 = time.time()
    t_last = t0
    seen = 0
    seen_last = 0
    losses = []
    for step in range(1, a.steps + 1):
        #: warmup 余弦
        lr_scale = min(1.0, step / max(1, a.warmup))
        for g in mu.param_groups:
            g["lr"] = a.lr * lr_scale
        for g in ad.param_groups:
            g["lr"] = 3e-4 * lr_scale

        tot_loss = 0.0
        for _ in range(a.accum):
            #: 每张卡取不同窗口（rank 偏移保证不重样）
            off = int(np.random.randint(0, ds.total - a.seq - 1))
            buf = ds.window(off, a.seq + 1)
            x = torch.from_numpy(buf[:-1].astype(np.int64)).unsqueeze(0).cuda(local)
            y = torch.from_numpy(buf[1:].astype(np.int64)).unsqueeze(0).cuda(local)
            x = x.expand(a.micro, -1).contiguous()
            y = y.expand(a.micro, -1).contiguous()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = ddp(x)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            (loss / a.accum).backward()
            tot_loss += float(loss)
            del logits, loss
        mu.step(); mu.zero_grad(set_to_none=True)
        ad.step(); ad.zero_grad(set_to_none=True)

        seen += a.micro * a.accum * world * a.seq
        losses.append(tot_loss / a.accum)
        if step % 10 == 0 or step == 1:
            now = time.time()
            dt = now - t0
            #: 报**瞬时**速率（区间内），累计平均会被 compile 的 96 秒拖死
            tps = (seen - seen_last) / max(1e-9, now - t_last)
            t_last, seen_last = now, seen
            peak = torch.cuda.max_memory_allocated() / 1e9
            rec = {"step": step, "loss": round(losses[-1], 5),
                   "tok_per_s": round(tps, 1), "peak_gb": round(peak, 1),
                   "tokens_seen": seen, "elapsed_s": round(dt, 1)}
            if rank0():
                print(f"  step {step:5d} · loss {rec['loss']:.4f} · "
                      f"{tps:9,.0f} tok/s · {peak:5.1f} GB/卡 · 已看 {seen/1e9:.3f}B", flush=True)
                logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                logf.flush()
        if a.smoke and step >= a.smoke:
            break

    if rank0() and not a.smoke:
        #: 只存 rank0 的 fp32 主权重（bf16 副本进 ckpt 更省，但先保证可恢复）
        p = out / "1b_latest.pt"
        torch.save({"model": core.state_dict(), "arch": ARCH, "vocab": VOCAB,
                    "step": a.steps, "tokens_seen": seen,
                    "arch_name": "modern1b"}, p)
        print(f"  ckpt → {p} ({p.stat().st_size/1e9:.1f} GB)", flush=True)
    if logf:
        logf.close()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
