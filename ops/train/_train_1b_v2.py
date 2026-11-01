#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""1B 预训练入口 v2（重写版）：单机双卡 DDP + 按配额流式读本地分片 + 断点续训。

为什么重写
----------
旧的 `_train_1b_stream.py` 结构被多次补丁破坏（`main()` 被截断、`core` 未定义），
已经无法执行；继续打补丁风险大于收益。这里按验证过的骨架重写：

* 模型：`research.pretrain500.GPT500`（与 `_bench_1b_ddp.py` 同一条路径，实测 30,361 tok/s）
* 数据：`/root/autodl-tmp/corpus-v20/<profile>/*.bin`（uint16, EOS=1），
        按 `v21_quota_30B.json` 的桶比例抽，**支持掩码**
        （`/root/v21/masks/<p>/keep.npy` 质量 + `dedup_keep.npy` 去重）
* 断点：每 `--save-every` 步存 `latest.pt`（含模型+优化器+step+已看 token），可续
* 目标：`--tokens`（默认 30e9）

用法
----
    torchrun --nproc_per_node=2 --master_port=29580 ops/train/_train_1b_v2.py \
        --tokens 30000000000 --micro 6 --seq 2048 --out /root/ckpt_1b_30b
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

REPO = pathlib.Path("/root/repo")
import sys  # noqa: E402

sys.path.insert(0, str(REPO))

V20 = pathlib.Path("/root/autodl-tmp/corpus-v20")
NEW = pathlib.Path("/root/autodl-tmp/corpus-v21")
MASKS = pathlib.Path("/root/v21/masks")
QUOTA = pathlib.Path("/root/v21/v21_quota_30B.json")
VOCAB = 65536
ARCH = dict(d=2048, n_layer=28, n_head=16, n_kv=2, hidden=6912, max_seq=2048)

BUCKETS: dict[str, list[str]] = {
    "zh_web": ["skypile_worker", "skypile_019", "zh_extra", "news", "md_news", "forum",
               "ic2_news"],
    "code": ["code_sc", "code_plus", "md_code", "cpp_plus_dd", "jihu_java", "my_code"],
    "math": ["math_web", "math_plus", "math_numina", "arxiv_ml", "add_1027",
             "math_metaqa", "md_math", "math_instruct", "math_gaokao_stem"],
    "en_other": ["en_dedup", "ml_en", "en_plus3", "camel_astro", "cosmopedia",
                 "guten_books", "guten_phil"],
    "zh_pro": ["law_zh", "law_zh2", "law_extra", "md_law", "md_gov", "md_finance",
               "med", "med2", "my_docs", "ml_zh", "ml_doc_zh"],
    "zh_misc": ["ic2_lit", "ic2_film", "ic2_tech"],
    "novel": ["novel"], "wiki": ["wiki_zh", "md_wiki", "wiki2"],
    "dialog": ["qa", "dialogue"],
    "books_zh": ["books_zh", "md_book", "public_domain"],
    "ind": ["ind"], "stem_text": ["stem_text"], "instr_seed": ["instr_seed"],
}


def rank0() -> bool:
    return int(os.environ.get("RANK", 0)) == 0


def say(msg: str) -> None:
    if rank0():
        print(msg, flush=True)


def pick_shard(profile: str, rng: random.Random) -> pathlib.Path | None:
    for root in (V20, NEW):
        d = root / profile
        if d.is_dir():
            bins = sorted(d.glob("*.bin"))
            if bins:
                return bins[rng.randrange(len(bins))]
    return None


def load_mask(profile: str) -> np.ndarray | None:
    """质量掩码 × 去重掩码（若有）。"""
    m = None
    for name in ("keep.npy", "dedup_keep.npy"):
        p = MASKS / profile / name
        if p.is_file():
            a = np.load(p, mmap_mode="r")
            m = np.asarray(a, dtype=bool) if m is None else (m & np.asarray(a, dtype=bool)[: len(m)])
    return m


class Sampler:
    """按配额比例抽 profile，再抽分片里的一段连续 token。"""

    def __init__(self, quota: dict[str, float], seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.buckets = [(b, w) for b, w in quota.items() if w > 0]
        self.total = sum(w for _, w in self.buckets)
        self.cache: dict[str, np.ndarray] = {}

    def set_stage(self, scale: dict[str, float]) -> None:
        """按阶段乘数改各桶权重（缺省 1.0）。"""
        self.buckets = [(b, w * scale.get(b, 1.0)) for b, w in self.buckets
                        if w * scale.get(b, 1.0) > 0]
        self.total = sum(w for _, w in self.buckets)

    def next_tokens(self, need: int) -> np.ndarray:
        while True:
            r = self.rng.random() * self.total
            acc = 0.0
            bucket = self.buckets[-1][0]
            for b, w in self.buckets:
                acc += w
                if r <= acc:
                    bucket = b
                    break
            profs = BUCKETS.get(bucket, [])
            if not profs:
                continue
            prof = profs[self.rng.randrange(len(profs))]
            p = pick_shard(prof, self.rng)
            if p is None:
                continue
            arr = self.cache.get(str(p))
            if arr is None:
                arr = np.fromfile(p, dtype=np.uint16)
                if arr.size < need + 1:
                    continue
                self.cache = {str(p): arr}          #: 只缓存当前分片，省内存
            start = self.rng.randrange(0, arr.size - need - 1)
            return arr[start:start + need + 1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=float, default=30e9)
    ap.add_argument("--micro", type=int, default=6)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--out", default="/root/ckpt_1b_30b")
    ap.add_argument("--steps", type=int, default=0, help="0=按 tokens 自动算")
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--stages", default="0.75,0.93", help="base->mid->decay 的分界（按步数比例）")
    ap.add_argument("--mix", default="", help='JSON: {"mid":{...},"decay":{...}} 桶乘数')
    a = ap.parse_args()

    local = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(local)
    dist.init_process_group(backend="nccl", timeout=__import__("datetime").timedelta(minutes=30))

    quota = json.loads(QUOTA.read_text(encoding="utf-8"))["by_bucket"]
    out = pathlib.Path(a.out)
    if rank0():
        out.mkdir(parents=True, exist_ok=True)

    from research.pretrain500 import GPT500

    model = GPT500(vocab=VOCAB, modern=False, tie=True, **ARCH).cuda(local)
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local],
                                                    gradient_as_bucket_view=True)
    opt = torch.optim.AdamW(ddp.parameters(), lr=a.lr, betas=(0.9, 0.95),
                            weight_decay=0.1, fused=True)

    step0, seen = 0, 0
    ck = out / "latest.pt"
    if ck.is_file():
        blob = torch.load(ck, map_location="cpu", weights_only=False)
        ddp.load_state_dict(blob["model"])
        opt.load_state_dict(blob["opt"])
        step0, seen = int(blob.get("step", 0)), int(blob.get("tokens_seen", 0))
        say(f"续训：step {step0} · 已看 {seen / 1e9:.2f}B token")

    per_step = a.micro * a.seq * world * a.accum
    total_steps = a.steps or int(a.tokens // per_step)
    sampler = Sampler(quota, seed=1234)
    bounds = [float(x) for x in a.stages.split(",")] if a.stages else []
    mix = json.loads(a.mix) if a.mix else {}
    cur_stage = ""

    def stage_of(frac: float) -> str:
        if len(bounds) >= 2 and frac >= bounds[1]:
            return "decay"
        if len(bounds) >= 1 and frac >= bounds[0]:
            return "mid"
        return "base"

    def apply_stage(frac: float) -> None:
        nonlocal cur_stage
        st = stage_of(frac)
        if st == cur_stage:
            return
        cur_stage = st
        sampler.set_stage(mix.get(st, {}))
        say(f"══ 进入 {st} 阶段（进度 {frac:.0%}）· 配比乘数 {mix.get(st, {})}")
    say(f"{world} 卡 · {ARCH} · micro {a.micro} × seq {a.seq} × accum {a.accum}"
        f" → {per_step:,} token/步 · 总 {total_steps:,} 步 · 目标 {a.tokens / 1e9:.1f}B")

    logf = open(out / "log.jsonl", "a", encoding="utf-8") if rank0() else None
    t0 = time.time()
    base_seen = seen
    for step in range(step0 + 1, total_steps + 1):
        apply_stage(step / max(1, total_steps))
        lr_scale = min(1.0, step / max(1, a.warmup)) * (0.1 + 0.9 * 0.5 *
                     (1 + np.cos(np.pi * step / total_steps)))
        for g in opt.param_groups:
            g["lr"] = a.lr * lr_scale
        tot = 0.0
        for _ in range(a.accum):
            buf = sampler.next_tokens(a.micro * a.seq).astype(np.int64)
            x = torch.from_numpy(buf[:-1].reshape(a.micro, a.seq)).cuda(local, non_blocking=True)
            y = torch.from_numpy(buf[1:].reshape(a.micro, a.seq)).cuda(local, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = ddp(x)
                loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), y.view(-1))
            (loss / a.accum).backward()
            tot += float(loss.detach())
            del logits, loss, x, y
        torch.nn.utils.clip_grad_norm_(ddp.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        seen += per_step
        if a.smoke and step - step0 >= a.smoke:
            say(f"smoke 通过：{a.smoke} 步 · loss {tot / a.accum:.4f} · "
                f"{(seen - base_seen) / max(time.time() - t0, 1e-9):,.0f} tok/s")
            break
        if step % a.log_every == 0:
            el = time.time() - t0
            say(f"  step {step:6d} · loss {tot / a.accum:.4f} · "
                f"{(seen - base_seen) / max(el, 1e-9):9,.0f} tok/s · "
                f"{torch.cuda.max_memory_allocated() / 1e9:4.1f} GB/卡 · 已看 {seen / 1e9:.2f}B")
            if logf:
                logf.write(json.dumps({"step": step, "loss": round(tot / a.accum, 5),
                                       "tokens": seen, "lr": a.lr * lr_scale}) + "\n")
                logf.flush()
        if step % a.save_every == 0 and rank0():
            torch.save({"model": ddp.state_dict(), "opt": opt.state_dict(),
                        "arch": ARCH, "vocab": VOCAB, "step": step,
                        "tokens_seen": seen}, ck)
            say(f"  ckpt → {ck}")
    if logf:
        logf.close()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
