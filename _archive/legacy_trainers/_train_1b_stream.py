"""1B 训练（双卡 DDP）+ **流式分片**：语料留在 002，019 只缓存 2–3 片。

为什么必须这样
--------------
019 数据盘固定 80 GB、**不能扩容**（控制台显示「数据盘可扩容 0 GB」），
而 corpus-v20 是 62 GB，装不下；002 那台的宿主 8 张 A800 全被占（空闲 0/8），
开不出卡。两条路都堵死，所以只能在 019 训、语料留 002 上流式取。

可行性来自带宽账
----------------
训练 35,100 tok/s × 2 B = **70 KB/s**；一片 900 MB 够跑 3.5 小时；
002→019 rsync 一片 14 秒。本地常驻 3 片（~3 GB）就完全够，IO 不会成为瓶颈。

配置全部来自 019 上的实测消融（ops/eval/_bench_1b*.py）：
    bf16 CE（不 .float()）+ torch.compile + DDP + micro8/卡 + accum2
    → 全局 35,100 tok/s · 66 GB/卡 · 20.6B 需 6.8 天
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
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
from _shard_stream_weight import WeightMixin  # noqa: E402
from _stage_schedule import parse_plan  # noqa: E402

VOCAB = 65536
ARCH = dict(d=2048, n_layer=24, n_head=16, n_kv=2, hidden=6912, max_seq=2048,
            modern=True, tie=True)
PEER = "root@connect.nma1.seetacloud.com"
REMOTE_ROOT = "/root/autodl-tmp/corpus-v20"
CACHE = pathlib.Path("/root/autodl-tmp/train_cache")


def rank0():
    return int(os.environ.get("RANK", 0)) == 0


def say(*a):
    if rank0():
        print(*a, flush=True)


#: `--config` 只做一件事：把 YAML 里 `train:` 段的键**当作默认值**塞进 parser。
#: 命令行显式给的参数依旧优先，所以既有命令一个字都不用改。未知键直接退出——
#: 键名写错却静默不生效，正是「注释/配置和实际跑的东西对不上」的来源。
def _load_config(ap):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default="")
    cfg_path = pre.parse_known_args()[0].config
    if not cfg_path:
        return
    try:
        import yaml
    except ImportError:  # 019 的镜像里没装 PyYAML 时给出可执行的提示
        raise SystemExit("--config 需要 PyYAML：pip install pyyaml") from None
    raw = yaml.safe_load(pathlib.Path(cfg_path).read_text(encoding="utf-8")) or {}
    table = dict(raw.get("train") or {})
    for k, v in list(table.items()):
        if isinstance(v, (dict, list)):
            table[k] = json.dumps(v, ensure_ascii=False)
    dests = {act.dest for act in ap._actions}
    unknown = sorted(k for k in table if k not in dests)
    if unknown:
        raise SystemExit(f"{cfg_path}: train: 段里这些键没有对应的参数：{unknown}")
    ap.set_defaults(**table)
    print(f"配置 {cfg_path}：train 段 {len(table)} 个键作为默认值（命令行仍优先）",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--keep", type=int, default=3, help="本地常驻分片数")
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--out", default="/root/ckpt_1b")
    ap.add_argument("--log", default="/root/train_1b_stream.jsonl")
    #: 分期训练（学 MiniCPM5 的 Base→Mid→Decay）：零额外算力，只改 LR 与配比
    ap.add_argument("--stages", default="", help="base=0.75,mid=0.18,decay=0.07")
    ap.add_argument("--mix", default="", help="JSON：{阶段: {profile正则: 乘数}}")
    ap.add_argument("--mid-lr", type=float, default=0.2, help="mid 阶段 LR 系数")
    ap.add_argument("--decay-lr", type=float, default=0.2, help="decay 起点 LR 系数")
    #: 关掉 no_sync（用于 A/B 对比通信占比；默认开启）
    ap.add_argument("--no-sync-off", action="store_true")
    #: 主跑的超参记录在仓库根目录 config-1_5b.yaml；这里只把它的 train: 段当默认值
    ap.add_argument("--config", default="", help="YAML：train: 段作为默认值，命令行仍优先")
    _load_config(ap)
    a = ap.parse_args()

    dist.init_process_group("nccl")
    local = int(os.environ.get("LOCAL_RANK", 0))
    world = dist.get_world_size()
    torch.cuda.set_device(local)
    torch.manual_seed(1234 + dist.get_rank())
    rng = random.Random(9876 + dist.get_rank())

    #: 只有 rank0 管预取（避免两张卡抢同一份 rsync），其它 rank 等文件出现
    ds = StreamingShards(pathlib.Path(REMOTE_ROOT), CACHE, PEER, keep=a.keep)
    ds.__class__ = type("WeightedShards", (WeightMixin, ds.__class__), {})
    ds._init_weights()
    plan = parse_plan(a.stages, a.mix, a.mid_lr, a.decay_lr) if a.stages.strip() else None
    if plan:
        say('分期计划：' + ' → '.join(
            f'{st.name} {st.frac*100:.0f}% (lr×{st.lr_factor:g}'
            f'{',退火到0' if st.decay_to_zero else ''})' for st in plan.stages))
    tok_per_step = a.micro * a.accum * world * a.seq
    say(f"world={world} · micro {a.micro} × accum {a.accum} = {tok_per_step:,} tok/步 · "
        f"语料 {ds.total:,} token（{ds.total/tok_per_step:,.0f} 步/轮）")

    torch.manual_seed(1234)
    model = GPT500(VOCAB, **ARCH).cuda(local)
    model = torch.compile(model, mode="max-autotune", fullgraph=False)
    ddp = DDP(model, device_ids=[local], find_unused_parameters=False,
              gradient_as_bucket_view=True)
    core = getattr(ddp.module, "_orig_mod", ddp.module)
    mu = Muon([p for p in core.parameters() if p.dim() >= 2], lr=a.lr)
    #: 2026-10-30 实测（051 单卡 A800）：fused AdamW + allow_tf32 + bf16 是 18.9k tok/s 的前提；
#: 不开这三样的 fp32 版本只有 2.0k tok/s（差 10 倍）。fused 在不支持的平台上抛异常，兜底关掉。
torch.backends.cuda.matmul.allow_tf32 = True
try:
    ad = torch.optim.AdamW([p for p in core.parameters() if p.dim() < 2], lr=3e-4, fused=True)
except (RuntimeError, TypeError):
    ad = torch.optim.AdamW([p for p in core.parameters() if p.dim() < 2], lr=3e-4)

    out = pathlib.Path(a.out)
    if rank0():
        out.mkdir(parents=True, exist_ok=True)
    logf = open(a.log, "a", encoding="utf-8") if rank0() else None

    #: 当前分片已用步数
    cur_idx = ds.advance()
    used = 0
    cap = max(1, ds.cur_n // tok_per_step)
    t0 = time.time()
    seen = 0
    loss_val = float("nan")
    cur_stage = None
    for step in range(1, a.steps + 1):
        #: 分期：阶段内进度 → LR 系数；阶段切换 → 换配比 + 存分界 checkpoint
        if plan:
            st, inner, sidx = plan.locate(step, a.steps)
            if cur_stage is not st:
                cur_stage = st
                summary = ds.set_weights(st.mix, seed=sidx)
                say(f'══ 进入 {st.name} 阶段（step {step}）· LR×{plan.lr_scale(st, 0.0):g}'
                    f'{' · 配比 ' + str(ds.weight_summary()[:4]) if st.mix else ''}')
                if rank0() and step > 1:
                    b = out / f'stage_{sidx}_{st.name}.pt'
                    torch.save({'model': core.state_dict(), 'arch': ARCH,
                                'vocab': VOCAB, 'step': step, 'tokens_seen': seen}, b)
                    say(f'   分界 ckpt → {b}')
            lr_scale = min(1.0, step / max(1, a.warmup)) * plan.lr_scale(st, inner)
        else:
            lr_scale = min(1.0, step / max(1, a.warmup))
        for g in mu.param_groups:
            g["lr"] = a.lr * lr_scale
        for g in ad.param_groups:
            g["lr"] = 3e-4 * lr_scale

        tot = 0.0
        for _mi in range(a.accum):
            xb, yb = ds.batch(a.micro, a.seq, rng)
            x = torch.from_numpy(xb).cuda(local, non_blocking=True)
            y = torch.from_numpy(yb).cuda(local, non_blocking=True)
            #: 前 accum-1 个 micro-batch 不做 all-reduce（SYS 链路 12.1 GB/s，同步很贵）
            _ctx = (ddp.no_sync() if (_mi < a.accum - 1 and not a.no_sync_off)
                    else torch.enable_grad())
            with _ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = ddp(x)
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
                (loss / a.accum).backward()
            tot += float(loss.detach())
            del logits, loss, x, y
        mu.step(); mu.zero_grad(set_to_none=True)
        ad.step(); ad.zero_grad(set_to_none=True)

        seen += tok_per_step
        used += 1
        loss_val = tot / a.accum
        if used >= cap:
            cur_idx = ds.advance()       #: 切下一片（预取应该已经在后台完成）
            used = 0
            cap = max(1, ds.cur_n // tok_per_step)
            say(f"  → 切到分片 #{cur_idx}（{ds.cur_n/1e9:.2f}B token）")
        if step % 10 == 0 or step == 1:
            el = time.time() - t0
            tps = seen / max(el, 1e-9)
            say(f"  step {step:6d} · loss {loss_val:.4f} · {tps:9,.0f} tok/s · "
                f"{torch.cuda.max_memory_allocated()/1e9:5.1f} GB/卡 · 已看 {seen/1e6:.1f}M")
            if logf:
                logf.write(json.dumps({"step": step, "loss": round(loss_val, 5),
                                       "tok_per_s": round(tps, 1), "tokens": seen,
                                       "shard": cur_idx}, ensure_ascii=False) + "\n")
                logf.flush()
        if a.smoke and step >= a.smoke:
            break

    if rank0() and not a.smoke:
        p = out / "1b_stream_latest.pt"
        torch.save({"model": core.state_dict(), "arch": ARCH, "vocab": VOCAB,
                    "step": a.steps, "tokens_seen": seen}, p)
        say(f"ckpt → {p} ({p.stat().st_size/1e9:.1f} GB)")
    if logf:
        logf.close()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
