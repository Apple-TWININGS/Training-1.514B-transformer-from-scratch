#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从 A' 第一段（step 220,250）base checkpoint 造知识 CPT 的 init checkpoint。

为什么需要它
------------
`ops/train/_train_1b_v2_smoke.py` 的续训逻辑是：读 `--out/latest.pt`，把里面的
`step` / `tokens_seen` 当已训进度，`total_steps` 由 `--tokens // per_step` 算。
A' 的配方 `--tokens 43.6027392e9` 等于 `total_steps = 221,775`，
配合 base 的 **step=220,250** 才能得到 1,525 步（221,775 - 220,250）。
所以 init **必须保留 step=220,250**（`--zero-step` 是给另一套配方留的开关）。
Adam 状态重置为空（新阶段重新积累动量，也省 12GB）。

硬断言（verify-run 要求）
------------------------
`base.step == --expect-step`（默认 220,250），对不上直接 exit 3 并打印实际 step ——
防止把 200,750 这种中间态固化成 pilot / ③ 的 init，污染后续结论。
输出已存在且没给 `--force` 时 exit 2（**不再静默跳过**）。

用法
----
    python ops/train/_make_pilot_init.py \
        --base /root/autodl-tmp/ckpt_v7_full/latest.pt \
        --out  /root/autodl-tmp/ckpt_know_pilotA/latest.pt
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import torch

PER_STEP = 3 * 4096 * 2 * 8          # micro×seq×world×accum = 196,608


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-step", type=int, default=220250)
    ap.add_argument("--zero-step", action="store_true",
                    help="把 step/tokens_seen 归零（默认保留 base 的，A' 配方需要保留）")
    ap.add_argument("--force", action="store_true", help="覆盖已存在的 out")
    a = ap.parse_args()

    base = pathlib.Path(a.base)
    out = pathlib.Path(a.out)
    if not base.is_file():
        log(f"❌ base 不存在: {base}")
        return 3
    if out.exists() and not a.force:
        log(f"❌ {out} 已存在；要覆盖请加 --force（不静默跳过）")
        return 2

    log(f"读 base: {base} ({base.stat().st_size/1e9:.1f} GB)")
    ck = torch.load(base, map_location="cpu", weights_only=False, mmap=True)
    step, seen = int(ck.get("step", -1)), int(ck.get("tokens_seen", -1))
    log(f"base: keys={list(ck.keys())} step={step} tokens_seen={seen} ({seen/1e9:.6f}B)")

    #: ── 硬断言：只接受 A' 第一段 220,250 的产物 ────────────────────
    if step != a.expect_step:
        log(f"❌ base.step={step} != 期望 {a.expect_step}；拒绝用这个 ckpt 造 init")
        return 3
    if seen != step * PER_STEP:
        log(f"⚠️ tokens_seen={seen} != step×per_step={step*PER_STEP}；训练器会按 tokens 反推 step0")
    if not torch.is_tensor(next(iter(ck["model"].values()))):
        log("❌ ckpt['model'] 不像 state_dict")
        return 3

    opt = ck["opt"]
    n_pg = len(opt["param_groups"])
    n_state = len(opt.get("state") or {})
    fresh_opt = {"state": {}, "param_groups": opt["param_groups"]}
    log(f"优化器：重置为空（原 {n_state} 个 state 条目 / {n_pg} 个 param_group；param_group 原样保留）")

    new_step = 0 if a.zero_step else step
    new_seen = 0 if a.zero_step else seen
    init = {"model": ck["model"], "opt": fresh_opt, "arch": ck.get("arch"),
            "vocab": ck.get("vocab"), "model_name": ck.get("model_name"),
            "step": new_step, "tokens_seen": new_seen}

    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tmp = out.parent / (out.name + ".tmp")
    torch.save(init, tmp)
    tmp.replace(out)
    log(f"写出 {out} ({out.stat().st_size/1e9:.1f} GB) · {time.time()-t0:.0f}s")
    log(f"init: step={new_step} tokens_seen={new_seen} → 训练器 step0={new_seen // PER_STEP}"
        f"（期望 220,250）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
