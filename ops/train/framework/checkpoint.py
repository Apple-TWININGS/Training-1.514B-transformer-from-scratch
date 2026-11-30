"""Full-state checkpointing: model + optimizer + schedule + data ledger.

The original trainer saved only bf16 weights.  That makes a crash-resume a
"hot restart": Muon/Adam moments are lost and the LR schedule has to be
reconstructed by hand.  This module stores everything needed for an exact
resume, atomically, and keeps a small manifest for humans/watchdogs.
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import time
from typing import Any, Iterable

import torch

FORMAT = "dsh-full-v2"


def _atomic_torch_save(obj: Any, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_full(
    path: str | pathlib.Path,
    *,
    model: torch.nn.Module,
    optimizers: dict[str, torch.optim.Optimizer],
    schedule: Any,
    ledger: Any,
    step: int,
    tokens_seen: int,
    rank: int = 0,
    extra: dict[str, Any] | None = None,
    rng_states: dict[str, Any] | None = None,
) -> pathlib.Path:
    """Save on rank 0 only; DDP ranks are assumed to hold identical params/opt state."""
    if rank != 0:
        return pathlib.Path(path)
    p = pathlib.Path(path)
    payload = {
        "format": FORMAT,
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizers": {k: v.state_dict() for k, v in optimizers.items()},
        "schedule": schedule.state_dict(),
        "ledger": ledger.state_dict() if hasattr(ledger, "state_dict") else ledger,
        "rng_states": rng_states or {},
        "extra": extra or {},
    }
    _atomic_torch_save(payload, p)
    manifest = p.with_name(p.name + ".manifest.json")
    manifest.write_text(json.dumps({
        "format": FORMAT,
        "path": str(p),
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "size_gb": round(p.stat().st_size / 2**30, 3),
        "mtime": p.stat().st_mtime,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    return p


def load_full_payload(path: str | pathlib.Path) -> dict[str, Any]:
    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(obj, dict) or obj.get("format") != FORMAT:
        raise ValueError(f"not a {FORMAT} checkpoint: {path}")
    return obj


def load_full(
    path: str | pathlib.Path,
    *,
    model: torch.nn.Module | None = None,
    optimizers: dict[str, torch.optim.Optimizer] | None = None,
    schedule: Any = None,
    ledger: Any = None,
    strict: bool = False,
    rng_states: dict[str, Any] | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    obj = load_full_payload(path)
    if model is not None:
        model.load_state_dict(obj["model"], strict=strict)
    if optimizers is not None:
        saved = obj.get("optimizers") or {}
        missing = [k for k in optimizers if k not in saved]
        if missing:
            raise KeyError(f"checkpoint missing optimizers: {missing}")
        for k, opt in optimizers.items():
            opt.load_state_dict(saved[k])
            if device is not None:
                for state in opt.state.values():
                    for sk, sv in list(state.items()):
                        if torch.is_tensor(sv):
                            state[sk] = sv.to(device)
    if rng_states is not None:
        rng_states.update(obj.get("rng_states") or {})
    if schedule is not None:
        state_cls = type(schedule)
        new = state_cls.from_state(obj["schedule"])
        schedule.__dict__.update(new.__dict__)
    if ledger is not None and hasattr(ledger, "load_state_dict"):
        ledger.load_state_dict(obj.get("ledger") or {})
    return obj


def rotate(paths: Iterable[str | pathlib.Path], keep: int = 2) -> list[pathlib.Path]:
    """Delete oldest files beyond `keep`; return survivors, newest first."""
    ps = [pathlib.Path(p) for p in paths if pathlib.Path(p).is_file()]
    ps.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for old in ps[keep:]:
        try:
            old.unlink()
            old.with_name(old.name + ".manifest.json").unlink(missing_ok=True)
        except OSError:
            pass
    return ps[:keep]


def copy_to_backup(path: str | pathlib.Path, backup_dir: str | pathlib.Path) -> pathlib.Path:
    """Copy a checkpoint to a cold-backup mount, using a tmp suffix first."""
    src = pathlib.Path(path)
    dst = pathlib.Path(backup_dir) / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    return dst
