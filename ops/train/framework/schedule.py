"""Token-based training schedule for continuation / decay.

The old trainer hard-coded a cosine over global steps.  For a 93% -> 46B
continuation we need something that can be resumed by *tokens consumed* and
whose decay phase can be extended without editing the training loop.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Phase:
    name: str
    start_token: int
    end_token: int
    lr_start: float
    lr_end: float

    def validate(self) -> None:
        if self.end_token <= self.start_token:
            raise ValueError(f"phase {self.name}: end_token must be > start_token")
        if self.lr_start < 0 or self.lr_end < 0:
            raise ValueError(f"phase {self.name}: lr must be non-negative")

    def lr_at(self, token: int) -> float:
        x = min(max(token, self.start_token), self.end_token)
        if self.end_token == self.start_token:
            return self.lr_end
        p = (x - self.start_token) / (self.end_token - self.start_token)
        return self.lr_start + (self.lr_end - self.lr_start) * p


@dataclass
class TokenSchedule:
    phases: list[Phase]
    total_tokens: int
    tokens_seen: int = 0
    min_lr: float = 0.0

    def __post_init__(self) -> None:
        if not self.phases:
            raise ValueError("schedule needs at least one phase")
        ordered = sorted(self.phases, key=lambda p: p.start_token)
        if ordered != self.phases:
            raise ValueError("phases must be sorted by start_token")
        for i, p in enumerate(self.phases):
            p.validate()
            if i == 0:
                if p.start_token != 0:
                    raise ValueError("first phase must start at token 0")
            elif p.start_token != self.phases[i - 1].end_token:
                raise ValueError(f"phase {p.name} does not start where {self.phases[i - 1].name} ends")
        if self.phases[-1].end_token != self.total_tokens:
            raise ValueError("last phase must end at total_tokens")
        if self.tokens_seen < 0 or self.tokens_seen > self.total_tokens:
            raise ValueError("tokens_seen outside [0, total_tokens]")

    def phase_at(self, token: int | None = None) -> Phase:
        t = self.tokens_seen if token is None else token
        for p in self.phases:
            if p.start_token <= t < p.end_token:
                return p
        return self.phases[-1]

    def lr_at(self, token: int | None = None) -> float:
        t = self.tokens_seen if token is None else token
        return max(self.min_lr, self.phase_at(t).lr_at(t))

    def advance(self, tokens: int) -> None:
        if tokens < 0:
            raise ValueError("cannot advance backwards")
        self.tokens_seen = min(self.total_tokens, self.tokens_seen + tokens)

    def done(self) -> bool:
        return self.tokens_seen >= self.total_tokens

    def state_dict(self) -> dict[str, Any]:
        return {
            "total_tokens": self.total_tokens,
            "tokens_seen": self.tokens_seen,
            "min_lr": self.min_lr,
            "phases": [
                {"name": p.name, "start_token": p.start_token, "end_token": p.end_token,
                 "lr_start": p.lr_start, "lr_end": p.lr_end}
                for p in self.phases
            ],
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "TokenSchedule":
        return cls(
            phases=[Phase(**p) for p in state["phases"]],
            total_tokens=int(state["total_tokens"]),
            tokens_seen=int(state["tokens_seen"]),
            min_lr=float(state.get("min_lr", 0.0)),
        )

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "TokenSchedule":
        return cls(
            phases=[Phase(**p) for p in cfg["phases"]],
            total_tokens=int(cfg["total_tokens"]),
            tokens_seen=int(cfg.get("tokens_seen", 0)),
            min_lr=float(cfg.get("min_lr", 0.0)),
        )

    def extend_decay(self, new_total_tokens: int, new_lr_end: float | None = None,
                     name: str = "decay-extended") -> None:
        """Lengthen the final decay phase; used when the token budget grows."""
        if new_total_tokens <= self.total_tokens:
            raise ValueError("new_total_tokens must be larger than current total")
        last = self.phases[-1]
        if last.name != name and not last.name.startswith("decay"):
            raise ValueError("only a decay phase can be extended")
        last.end_token = new_total_tokens
        if new_lr_end is not None:
            last.lr_end = max(new_lr_end, last.lr_start * 0)
        self.total_tokens = new_total_tokens
