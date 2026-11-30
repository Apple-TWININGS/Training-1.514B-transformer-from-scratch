"""Lightweight training watchdog: loss/nan/grad/throughput/disk checks."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import math


@dataclass
class WatchdogConfig:
    loss_nan: bool = True
    grad_norm_max: float = 50.0
    min_tok_per_s: float = 1000.0
    min_free_gb: float = 40.0
    loss_jump_factor: float = 2.0


@dataclass
class Watchdog:
    cfg: WatchdogConfig = field(default_factory=WatchdogConfig)
    last_loss: float | None = None
    alerts: list[str] = field(default_factory=list)

    def check(self, *, loss: float, grad_norm: float, tok_per_s: float,
              free_gb: float, step: int) -> list[str]:
        out = []
        if self.cfg.loss_nan and (not math.isfinite(loss) or loss < 0):
            out.append(f"step {step}: loss is {loss}")
        elif self.last_loss is not None and loss > self.last_loss * self.cfg.loss_jump_factor:
            out.append(f"step {step}: loss jump {self.last_loss:.4f} -> {loss:.4f}")
        if math.isfinite(grad_norm) and grad_norm > self.cfg.grad_norm_max:
            out.append(f"step {step}: grad_norm {grad_norm:.1f} > {self.cfg.grad_norm_max}")
        if tok_per_s < self.cfg.min_tok_per_s:
            out.append(f"step {step}: throughput {tok_per_s:.0f} tok/s < {self.cfg.min_tok_per_s:.0f}")
        if free_gb < self.cfg.min_free_gb:
            out.append(f"step {step}: free disk {free_gb:.1f}G < {self.cfg.min_free_gb:.1f}G")
        if math.isfinite(loss):
            self.last_loss = loss
        self.alerts.extend(out)
        return out

    @property
    def stop(self) -> bool:
        return bool(self.alerts)

    def snapshot(self) -> dict[str, Any]:
        return {"alerts": list(self.alerts), "last_loss": self.last_loss}
