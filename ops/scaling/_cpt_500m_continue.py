#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""500M CPT 续训（0.8B token）：从 ``M500L_S16_CPT50M`` 继续（capability2 dense 臂）。

2026-12-31 方案：
  - 起点 = S16 + 能力向 50M token CPT（dense 臂，lr 3e-5；in-dist val 3.3745→2.6902，wiki 3.6583→3.4086）
  - 数据 = /root/autodl-tmp/moe500_mix_v3：能力向 80%（agent+code 16 / math 20 / 翻译英文 16 /
    故事+知识 16 / 安全行为 12）+ v3 replay 20%（old_wiki 5.5, old_core_code 2.5, new_zh_clean 5.5,
    new_zh_mnbvc_clean 2.5, misc_cn_edu 2.0, replay_en_clean 2.0）——权重合计 1e9，池约 2.5B。
  - 0.8B token = 97,656 步 × (bs 8 × seq 1024)；~5.9h @ 37.8k tok/s（单 A800）。
  - LR：从 0.25×3e-5 线性 warm 到 3e-5（200 步）→ 恒定 → 最后 10% 线性降到 1e-6。
  - 里程碑 0.2/0.4/0.6/0.8B：保存 model+meta（~2.04GB/个，全留不删），并记 wiki val & in-dist val。

用法（15553）：
  cd /root/repo && nohup /root/miniconda3/bin/python ops/scaling/_cpt_500m_continue.py \
      > /root/_cpt_500m_800m.log 2>&1 &
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import math
import os
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO = pathlib.Path(os.environ.get("REPO_ROOT", "/root/repo"))
sys.path.insert(0, str(REPO))
from research.pretrain500 import GPT500  # noqa: E402
from ops.train._v2_sampler import V2Sampler  # noqa: E402

_spec = importlib.util.spec_from_file_location("moe500", str(REPO / "ops/scaling/_moe_upcycle_500m.py"))
moe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(moe)


def build(path: str, device: torch.device):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    meta = blob.get("meta") or {}
    arch = meta.get("arch_cfg") or {}
    model = GPT500(vocab=int(arch.get("vocab", 65536)), d=int(arch["d"]),
                   n_layer=int(arch["layers"]), n_head=int(arch["heads"]),
                   n_kv=int(arch["kv_heads"]), hidden=int(arch["hidden"]),
                   max_seq=4096, modern=str(meta.get("arch", "legacy")).lower() == "modern",
                   tie=bool(arch.get("tie", False)))
    missing, unexpected = model.load_state_dict(blob["model"], strict=False)
    if missing or unexpected:
        raise SystemExit(f"state mismatch missing={missing[:3]} unexpected={unexpected[:3]}")
    return model.to(device), meta


def lr_at(step: int, steps: int, peak: float, warmup: int, warm_floor: float, decay_start: float,
          schedule: str = "const", lr_floor: float = 0.1):
    if schedule == "cosine":
        #: 与 50M dense 那轮（_moe_upcycle_500m.py）同款：linear warm 0→peak，然后 cosine → peak*lr_floor
        if step <= warmup:
            return peak * step / max(1, warmup)
        frac = (step - warmup) / max(1, steps - warmup)
        return peak * (lr_floor + (1.0 - lr_floor) * 0.5 * (1.0 + math.cos(math.pi * frac)))
    warm = min(1.0, warm_floor + (1.0 - warm_floor) * step / max(1, warmup))
    frac = step / max(1, steps)
    scale = 1.0
    if decay_start > 0 and frac >= decay_start:
        tail = (frac - decay_start) / max(1e-9, 1.0 - decay_start)
        end_frac = 1.0 / 30.0  # 3e-5 -> 1e-6
        scale = max(end_frac, 1.0 - tail * (1.0 - end_frac))
    return peak * warm * scale


@torch.no_grad()
def eval_val(model, val, device, autocast, bs: int = 8, seq: int = 1024):
    model.eval()
    stride = bs * seq
    tot = 0.0
    cnt = 0
    for s in range(0, len(val) - 1 - stride + 1, stride):
        x = torch.from_numpy(val[s:s + stride]).reshape(bs, seq).to(device)
        y = torch.from_numpy(val[s + 1:s + 1 + stride]).reshape(bs, seq).to(device)
        with autocast:
            logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1), reduction="sum")
        tot += float(loss)
        cnt += int(y.numel())
    model.train()
    return tot / max(1, cnt)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/root/autodl-tmp/moe500/M500L_S16_CPT50M.pt")
    ap.add_argument("--corp", default="/root/autodl-tmp/moe500_mix_v3")
    ap.add_argument("--val-file", default="/root/autodl-tmp/moe500_val_wiki_1m.bin")
    ap.add_argument("--val2-file", default="/root/autodl-tmp/moe500_val_indist_1m.bin")
    ap.add_argument("--val-tokens", type=int, default=1048576)
    ap.add_argument("--tokens", type=float, default=800e6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--warm-floor", type=float, default=0.25)
    ap.add_argument("--decay-start", type=float, default=0.9)
    ap.add_argument("--schedule", choices=["const", "cosine"], default="const",
                    help="const = warm→constant→last-10%% linear decay（旧行为）; cosine = 50M dense 同款余弦→lr_floor")
    ap.add_argument("--lr-floor", type=float, default=0.1, help="cosine 尾值 = lr*lr_floor")
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--save-dir", default="/root/autodl-tmp/moe_500m_toy/cpt_800m_ckpts")
    ap.add_argument("--out", default="/root/autodl-tmp/moe_500m_toy/cpt_800m_results.json")
    ap.add_argument("--milestones", default="0.2,0.4,0.6,0.8")
    ap.add_argument("--guard-at", type=float, default=0.0,
                    help="在某个里程碑（如 0.2）检查 val/val2 是否 <= 起点；不过就返回 3 停跑")
    ap.add_argument("--guard-tol", type=float, default=0.0)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autocast = (contextlib.nullcontext() if device.type == "cpu"
                else torch.autocast("cuda", dtype=torch.bfloat16))
    steps = int(a.tokens // (a.batch * a.seq))
    ms = sorted(float(x) for x in a.milestones.split(",") if x.strip())
    ms_steps = {}
    for m in ms:
        st = min(steps, int(round(m * 1e9 / (a.batch * a.seq))))
        ms_steps[st] = m
    if steps not in ms_steps:
        ms_steps[steps] = steps * a.batch * a.seq / 1e9

    print(f"[cpt500] device={device} steps={steps:,} tokens={steps*a.batch*a.seq/1e6:.0f}M lr={a.lr} "
          f"schedule={a.schedule} warmup={a.warmup} warm_floor={a.warm_floor} decay_start={a.decay_start} "
          f"lr_floor={a.lr_floor} milestones={ms}", flush=True)

    torch.manual_seed(a.seed)
    model, base_meta = build(a.ckpt, device)
    val = np.fromfile(a.val_file, dtype=np.uint16).astype(np.int64)
    val = val[-a.val_tokens:]
    val2 = np.fromfile(a.val2_file, dtype=np.uint16).astype(np.int64)
    val2 = val2[-a.val_tokens:]
    sampler = V2Sampler(a.corp, seed=a.seed)
    print(f"[cpt500] sampler: {len(sampler.profiles)} profiles @ {a.corp}: {[ (p, round(w/1e9*100,1)) for p,w in zip(sampler.profiles, sampler.weights) ]}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=a.weight_decay)
    out_dir = pathlib.Path(a.out).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    save_dir = pathlib.Path(a.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    result = {"cfg": {k: v for k, v in vars(a).items()}, "steps": steps,
              "tokens": steps * a.batch * a.seq, "start_ckpt": a.ckpt, "milestones": []}
    t0 = time.time()
    start_val = eval_val(model, val, device, autocast)
    start_val2 = eval_val(model, val2, device, autocast)
    result["start"] = {"val": start_val, "val2": start_val2}
    print(f"[cpt500] start val(wiki)={start_val:.4f} val2(in-dist)={start_val2:.4f}", flush=True)

    hist = []
    for s in range(1, steps + 1):
        lr = lr_at(s, steps, a.lr, a.warmup, a.warm_floor, a.decay_start, a.schedule, a.lr_floor)
        for g in opt.param_groups:
            g["lr"] = lr
        buf = sampler.next_tokens(a.batch * a.seq)
        x = torch.from_numpy(buf[:-1].astype(np.int64)).reshape(a.batch, a.seq).to(device)
        y = torch.from_numpy(buf[1:].astype(np.int64)).reshape(a.batch, a.seq).to(device)
        with autocast:
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if s % a.log_every == 0 or s == steps or s in ms_steps:
            el = time.time() - t0
            rec = {"step": s, "tokens": s * a.batch * a.seq, "loss": round(float(loss), 4),
                   "lr": round(lr, 8), "tok_s": round(s * a.batch * a.seq / max(el, 1e-9))}
            hist.append(rec)
            print(f"  [{s:>6}] loss {rec['loss']:.4f} lr {rec['lr']:.2e} {rec['tok_s']:,} tok/s", flush=True)
        if s in ms_steps:
            m = ms_steps[s]
            name = f"moe500_ctp_{int(round(m*1000))}M_step{s}.pt"
            ck = save_dir / name
            meta = dict(base_meta)
            meta["cpt_800m"] = {"from": a.ckpt, "milestone_B": m, "step": s,
                                "tokens_seen": s * a.batch * a.seq, "lr_peak": a.lr,
                                "mix": "capability 80% + replay 20% (moe500_mix_v3)"}
            torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "meta": meta, "step": s, "tokens_seen": s * a.batch * a.seq}, ck)
            v = eval_val(model, val, device, autocast)
            v2 = eval_val(model, val2, device, autocast)
            mrec = {"milestone_B": m, "step": s, "tokens": s * a.batch * a.seq, "ckpt": str(ck),
                    "val": v, "val2": v2, "tok_s": hist[-1]["tok_s"] if hist else None,
                    "wall_min": round((time.time() - t0) / 60, 1)}
            result["milestones"].append(mrec)
            print(f"[cpt500] MILESTONE {m:.1f}B: step {s} val(wiki)={v:.4f} val2(in-dist)={v2:.4f} "
                  f"saved {ck.name} ({ck.stat().st_size/1e9:.2f} GB) {mrec['wall_min']}min", flush=True)
            pathlib.Path(a.out).write_text(json.dumps({**result, "history": hist}, ensure_ascii=False, indent=1) + "\n",
                                           encoding="utf-8")
            if a.guard_at and abs(m - a.guard_at) <= 1e-9:
                ok = (v <= start_val + a.guard_tol) and (v2 <= start_val2 + a.guard_tol)
                mrec["guard_pass"] = bool(ok)
                print(f"[cpt500] GUARD {'PASS' if ok else 'FAIL'} @ {m:.1f}B: "
                      f"val {v:.4f} (start {start_val:.4f}) / val2 {v2:.4f} (start {start_val2:.4f})", flush=True)
                pathlib.Path(a.out).write_text(json.dumps({**result, "history": hist}, ensure_ascii=False, indent=1) + "\n",
                                               encoding="utf-8")
                if not ok:
                    print("[cpt500] GUARD_FAIL -> stop", flush=True)
                    return 3
    result["history"] = hist
    result["sec"] = round(time.time() - t0, 1)
    pathlib.Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[cpt500] DONE {steps} steps in {result['sec']/3600:.2f}h", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
