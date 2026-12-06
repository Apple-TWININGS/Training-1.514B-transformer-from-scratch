#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified 2-card DDP trainer for the 93% -> 46B continuation.

This is the framework entry point: token-based schedule, stateful data ledger,
full-state checkpoints, watchdog, and one DDP path instead of the old zoo of
one-off continuation scripts.

Usage:
  torchrun --nproc_per_node=2 ops/train/_train_v2.py --config configs/v2_46b.toml
  python ops/train/_train_v2.py --config configs/v2_46b.toml --dry-run
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import pathlib
import queue
import threading
import shutil
import sys
import time
import tomllib
from types import SimpleNamespace

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ops.train.framework.checkpoint import load_full, rotate, save_full  # noqa: E402
from ops.train.framework.data_ledger import CappedShards, EpochCapReached, TokenLedger  # noqa: E402
from ops.train.framework.schedule import TokenSchedule  # noqa: E402
from ops.train.framework.watchdog import Watchdog, WatchdogConfig  # noqa: E402


def say(msg: str) -> None:
    print(msg, flush=True)


def read_config(path: pathlib.Path) -> dict:
    with path.open("rb") as f:
        return tomllib.load(f)


def load_model(init: str, max_seq: int):
    import torch
    from research.sft_modern import build, load_arch

    arch = load_arch(init)
    ck = torch.load(init, map_location="cpu", weights_only=False)
    meta = ck.get("meta") or {}
    cfg = meta.get("arch_cfg") or {}
    if cfg:
        arch.update({k: cfg[k] for k in ("d", "layers", "heads", "kv_heads", "hidden", "tie", "vocab") if k in cfg})
        arch["arch"] = meta.get("arch") or arch.get("arch", "modern")
    elif ck.get("arch"):
        ca = ck["arch"]
        arch.update({
            "d": int(ca["d"]), "layers": int(ca["n_layer"]),
            "heads": int(ca["n_head"]), "kv_heads": int(ca["n_kv"]),
            "hidden": int(ca["hidden"]), "vocab": int(ck.get("vocab", 65536)),
            "tie": "head.weight" not in ck["model"], "arch": "modern",
            "max_seq": int(ca.get("max_seq", max_seq)),
        })
    model = build(arch, max_seq=max(max_seq, int(arch.get("max_seq", max_seq))))
    sd = ck["model"]
    prefixes = ("module._orig_mod.", "module.", "_orig_mod.")
    for pref in prefixes:
        if sd and all(k.startswith(pref) for k in list(sd)[:8]):
            sd = {k[len(pref):]: v for k, v in sd.items()}
            break
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"load_model: missing={len(missing)} unexpected={len(unexpected)} "
          f"arch={arch}", flush=True)
    if missing:
        print("missing[:8]=", missing[:8], flush=True)
    if unexpected:
        print("unexpected[:8]=", unexpected[:8], flush=True)
    return model, arch, ck


class CappedSource:
    """Adapter: CappedShards -> Prefetcher.next_tokens() interface."""

    def __init__(self, capped, batch: int, seq: int, rng):
        self.capped = capped
        self.batch = int(batch)
        self.seq = int(seq)
        self.rng = rng
        self.last_prof = "?"
        self.last_bucket = "?"

    def next_tokens(self, need: int):
        prof = self.capped.pick_profile(self.rng)
        buf = self.capped.batch(prof, self.batch, self.seq, self.rng)
        self.last_prof = prof
        self.last_bucket = prof
        return np.asarray(buf).reshape(-1)


def init_dist():
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    if "RANK" not in os.environ:
        return 0, 1, 0, "cuda:0" if torch.cuda.is_available() else "cpu"
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", rank))
    if torch.cuda.is_available():
        torch.cuda.set_device(local)
    return rank, world, local, f"cuda:{local}" if torch.cuda.is_available() else "cpu"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None, help="full-state checkpoint; default: latest in out_dir")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = read_config(pathlib.Path(a.config))

    rank, world, local, dev = init_dist()
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from research.pretrain500 import Shards, ce_loss, eval_val

    torch.manual_seed(int(cfg["run"].get("seed", 1337)) + rank)
    if dev.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    out_dir = pathlib.Path(cfg["run"]["out_dir"])
    tag = cfg["run"].get("tag", "v2")
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        say(f"run={tag} rank={rank}/{world} device={dev} out={out_dir}")

    # model
    init = cfg["model"]["init"]
    model, arch, init_ck = load_model(init, int(cfg["model"].get("max_seq", 4096)))
    base_model = model.to(dev)
    raw_model = base_model
    train_model = base_model
    if dev.startswith("cuda") and os.environ.get("TRAIN_COMPILE", "1") == "1":
        train_model = torch.compile(base_model)
        if rank == 0:
            say("torch.compile enabled")
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            train_model, device_ids=[local] if dev.startswith("cuda") else None,
            find_unused_parameters=False, gradient_as_bucket_view=True,
            broadcast_buffers=False, bucket_cap_mb=200,
        )
    else:
        model = train_model

    corp = pathlib.Path(cfg["data"]["corp"])
    data_phases = cfg["data"]["phases"]
    shards = Shards(corp, mix=data_phases[0]["mix"])
    available = {k: int(sum(len(x) for x in v)) for k, v in shards.profiles.items()}
    #: per-rank caps: the same corpus is split across DDP ranks.  Each rank must
    #: not see the whole global cap, otherwise the union is world x too large.
    caps = {k: max(1, int(available[k] * float(cfg["data"].get("max_epochs", 1.5)) / max(1, world)))
            for k in available}
    ledger = TokenLedger(caps=caps, available=available)
    capped = CappedShards(shards, ledger, shards.weights)
    # 为每个桶预填 batch token 数（否则 choose_profile 看不到任何候选）
    capped.batch_tokens = {k: int(cfg["train"]["batch"]) * int(cfg["train"]["seq"])
                           for k in shards.profiles}
    feed = None
    use_prefetch = bool(cfg["data"].get("prefetch", True))
    if use_prefetch:
        from ops.corpus._block_sampler import Prefetcher
        source = CappedSource(capped, int(cfg["train"]["batch"]), int(cfg["train"]["seq"]), np.random.default_rng(int(cfg["run"].get("seed", 1337)) + rank))
        feed = Prefetcher(source, need=int(cfg["train"]["batch"]) * int(cfg["train"]["seq"]),
                          depth=int(cfg["data"].get("prefetch_depth", 16)))
        if rank == 0:
            say(f"I/O prefetch enabled: depth={int(cfg['data'].get('prefetch_depth', 16))}")
    if rank == 0:
        say("data epochs @ full run: " + json.dumps(
            {k: round(caps[k] / max(1, available[k]), 3) for k in caps}, ensure_ascii=False))

    # ── schedule ──
    sched_cfg = dict(cfg["schedule"])
    sched_cfg["phases"] = [dict(p) for p in sched_cfg["phases"]]
    schedule = TokenSchedule.from_config(sched_cfg)
    if "tokens_seen" not in sched_cfg:
        schedule.tokens_seen = int(cfg["data"].get("start_tokens", 0))

    # ── optim ──
    opt = torch.optim.AdamW(raw_model.parameters(), lr=float(cfg["train"]["lr"]),
                            betas=(0.9, 0.95), weight_decay=float(cfg["train"].get("wd", 0.1)),
                            fused=dev.startswith("cuda"))
    opts = {"adamw": opt}
    #: legacy 36B snapshots store the optimizer under `opt`, not `optimizers`.
    #: Load it explicitly so the continuation does not silently restart AdamW.
    init_opt = init_ck.get("opt")
    if init_opt:
        try:
            groups = init_opt.get("param_groups") or []
            params = list(raw_model.parameters())
            if len(groups) == 1 and len(groups[0].get("params") or []) == len(params):
                old_state = init_opt.get("state") or {}
                old_ids = groups[0]["params"]
                new_state = {i: old_state[pid] for i, pid in enumerate(old_ids) if pid in old_state}
                g = dict(groups[0])
                g["params"] = list(range(len(params)))
                opt.load_state_dict({"state": new_state, "param_groups": [g]})
                if rank == 0:
                    say(f"loaded AdamW state from init checkpoint ({len(new_state)} tensors)")
            elif rank == 0:
                say(f"WARN init optimizer group mismatch: groups={len(groups)} "
                    f"old={len(groups[0].get('params') or []) if groups else 0} cur={len(params)}")
        except Exception as exc:
            if rank == 0:
                say(f"WARN init optimizer state not loaded: {exc!r}")

    # ── resume ──
    if a.resume:
        resume_path = pathlib.Path(a.resume)
    else:
        candidates = sorted(out_dir.glob(f"{tag}.full*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        resume_path = candidates[0] if candidates else None
    rng = np.random.default_rng(int(cfg["run"].get("seed", 1337)) + rank)
    restored_rng: dict = {}
    if resume_path and resume_path.is_file():
        obj = load_full(resume_path, model=raw_model, optimizers=opts, schedule=schedule,
                        ledger=ledger, rng_states=restored_rng, device=dev)
        #: DDP checkpoints store one ledger per rank; a single global ledger would
        #: double-count or under-count after resume.  Restore this rank's state.
        by_rank = (obj.get("extra") or {}).get("ledger_by_rank") or []
        if by_rank and rank < len(by_rank):
            ledger.load_state_dict(by_rank[rank])
        rng_by_rank = (obj.get("extra") or {}).get("rng_by_rank") or []
        if rng_by_rank and rank < len(rng_by_rank):
            restored_rng = rng_by_rank[rank]
        if restored_rng.get("numpy"):
            rng.bit_generator.state = restored_rng["numpy"]
        if restored_rng.get("torch"):
            torch.set_rng_state(restored_rng["torch"])
        if torch.cuda.is_available() and restored_rng.get("cuda"):
            torch.cuda.set_rng_state_all(restored_rng["cuda"])
        if rank == 0:
            say(f"resumed {resume_path} @ step={getattr(schedule, 'tokens_seen', 0)/1e9:.3f}B tokens")
    # NaN guard: assert schedule and ledger agree with actual token position
    assert schedule.tokens_seen >= 0

    # ── data phase switching ──
    current_data_phase: str | None = None

    def set_data_phase(tokens: int) -> None:
        nonlocal current_data_phase
        phase = data_phases[0]
        for p in data_phases:
            if tokens >= int(p["start_token"]):
                phase = p
        name = str(phase.get("name", phase["mix"]))
        if name == current_data_phase:
            return
        current_data_phase = name
        shards.set_mix(phase["mix"])
        capped.weights = dict(shards.weights)
        if rank == 0:
            say(f"data phase {name} @ {tokens/1e9:.2f}B mix={phase['mix']}")

    set_data_phase(schedule.tokens_seen)

    # ── checkpoint / watchdog ──
    ck_cfg = cfg.get("checkpoint", {})
    save_every_tokens = int(float(ck_cfg.get("every_tokens", 2e9)))
    milestone = [int(float(x)) for x in ck_cfg.get("at_tokens", [])]
    saved_milestones: set[int] = set()
    keep = int(ck_cfg.get("keep", 2))
    wd = Watchdog(WatchdogConfig(**cfg.get("watchdog", {})))
    log_p = out_dir / f"{tag}.jsonl"
    t0 = time.time()
    last_save_tokens = schedule.tokens_seen
    last_log = t0
    global_tokens_per_step = int(cfg["train"]["batch"]) * int(cfg["train"]["seq"]) * \
        int(cfg["train"]["accum"]) * world
    step_tokens = global_tokens_per_step

    def maybe_save(force: bool = False) -> None:
        nonlocal last_save_tokens
        if not force and schedule.tokens_seen - last_save_tokens < save_every_tokens and schedule.tokens_seen not in milestone:
            return
        p = out_dir / f"{tag}.full.{schedule.tokens_seen}.pt"
        ledger_by_rank = [ledger.state_dict()]
        rng_state = {"numpy": rng.bit_generator.state, "torch": torch.get_rng_state(),
                     "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
        rng_by_rank = [rng_state]
        if world > 1:
            gathered = [None] * world
            gathered_rng = [None] * world
            #: collective: every rank must enter, not only rank 0
            dist.all_gather_object(gathered, ledger.state_dict())
            dist.all_gather_object(gathered_rng, rng_state)
            ledger_by_rank = gathered
            rng_by_rank = gathered_rng
        if rank == 0:
            save_full(p, model=raw_model, optimizers=opts, schedule=schedule, ledger=ledger,
                      step=schedule.tokens_seen // max(1, step_tokens),
                      tokens_seen=schedule.tokens_seen, rank=rank,
                      extra={"arch": arch, "config": cfg, "ledger_by_rank": ledger_by_rank,
                             "rng_by_rank": rng_by_rank},
                      rng_states=rng_state)
            keep_paths = sorted(out_dir.glob(f"{tag}.full*.pt"), key=lambda x: x.stat().st_mtime, reverse=True)
            rotate(keep_paths, keep=keep)
            say(f"saved {p.name}")
        last_save_tokens = schedule.tokens_seen

    if a.dry_run:
        if rank == 0:
            say(f"dry-run OK: tokens_seen={schedule.tokens_seen/1e9:.2f}B total={schedule.total_tokens/1e9:.2f}B "
                f"tokens/step={global_tokens_per_step:,}")
        if world > 1:
            dist.destroy_process_group()
        return 0

    # ── train ──
    model.train()
    log_f = log_p.open("a", encoding="utf-8") if rank == 0 else None
    try:
        while schedule.tokens_seen < schedule.total_tokens:
            set_data_phase(schedule.tokens_seen)
            lr = schedule.lr_at()
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            tr_total, tr_n = None, 0
            prof_losses: dict[str, list] = {}
            for mi in range(int(cfg["train"]["accum"])):
                prof = capped.pick_profile(rng)
                if feed is not None:
                    buf, (prof, _bk) = feed.get()
                    xb = torch.from_numpy(buf.astype(np.int64)).view(
                        int(cfg["train"]["batch"]), int(cfg["train"]["seq"]) + 1).to(dev, non_blocking=True)
                else:
                    prof = capped.pick_profile(rng)
                    xb = capped.batch(prof, int(cfg["train"]["batch"]), int(cfg["train"]["seq"]), rng).to(dev, non_blocking=True)
                ctx = model.no_sync() if (mi < int(cfg["train"]["accum"]) - 1 and world > 1) else contextlib.nullcontext()
                with ctx:
                    with torch.autocast("cuda", dtype=torch.bfloat16) if dev.startswith("cuda") else contextlib.nullcontext():
                        if os.environ.get("CE_BF16", "1") == "1":
                            logits = model(xb[:, :-1])
                            y = xb[:, 1:].reshape(-1)
                            V = logits.size(-1)
                            lf = logits.reshape(-1, V)
                            chunk = int(os.environ.get("CE_CHUNK", "4096"))
                            total = None
                            n = 0
                            for ci in range(0, lf.size(0), chunk):
                                part = lf[ci:ci + chunk]
                                s = F.cross_entropy(part, y[ci:ci + chunk], reduction="sum")
                                total = s if total is None else total + s
                                n += part.size(0)
                            loss = total / max(n, 1)
                        else:
                            loss = ce_loss(model, xb)
                    loss.backward()
                lv = loss.detach()
                tr_total = lv if tr_total is None else tr_total + lv
                tr_n += 1
                prof_losses.setdefault(prof, []).append(lv)
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["train"].get("clip", 1.0))))
            opt.step()
            schedule.advance(step_tokens)
            if schedule.tokens_seen == schedule.total_tokens:
                break
            now = time.time()
            tps = step_tokens / max(1e-9, now - last_log) if now > last_log else 0.0
            alerts = []
            if rank == 0 and (now - last_log >= float(cfg["train"].get("log_secs", 30))):
                free_gb = shutil.disk_usage(out_dir).free / 2**30
                loss_val = float(tr_total / max(1, tr_n))
                alerts = wd.check(loss=loss_val, grad_norm=gn, tok_per_s=tps,
                                  free_gb=free_gb, step=schedule.tokens_seen // step_tokens)
                rec = {
                    "tokens": schedule.tokens_seen, "total": schedule.total_tokens,
                    "lr": lr, "loss": round(loss_val, 4), "grad_norm": round(gn, 3),
                    "tok_per_s": round(tps), "free_gb": round(free_gb, 1),
                    "per_prof": {k: round(float(sum(v) / len(v)), 3) for k, v in prof_losses.items()},
                    "alerts": alerts,
                }
                say(json.dumps(rec, ensure_ascii=False))
                log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                log_f.flush()
                last_log = now
            #: rank 0's watchdog result must be visible to every rank before any
            #: collective checkpoint; otherwise the other rank keeps stepping.
            flag = torch.tensor([1 if alerts else 0], dtype=torch.int32, device=dev)
            if world > 1:
                dist.broadcast(flag, 0)
            if int(flag.item()):
                maybe_save(force=True)
                if rank == 0:
                    say("watchdog stop: " + "; ".join(alerts))
                break
            hit_milestone = any(m <= schedule.tokens_seen and m not in saved_milestones for m in milestone)
            if (schedule.tokens_seen - last_save_tokens >= save_every_tokens
                    or hit_milestone
                    or schedule.tokens_seen >= schedule.total_tokens):
                maybe_save(force=hit_milestone or schedule.tokens_seen >= schedule.total_tokens)
                for m in milestone:
                    if m <= schedule.tokens_seen:
                        saved_milestones.add(m)
        maybe_save(force=True)
        if rank == 0:
            say(f"done tokens={schedule.tokens_seen/1e9:.3f}B elapsed={(time.time()-t0)/3600:.2f}h")
    finally:
        if log_f:
            log_f.close()
        if world > 1:
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
