"""Stateful data ledger + capped profile sampler.

The old `Shards.epochs_of()` only *printed* how many times each bucket would be
seen.  If a bucket ran out, the sampler silently cycled it again.  This module
makes the consumed-token ledger part of the checkpoint and enforces a hard cap.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np


class EpochCapReached(RuntimeError):
    pass


@dataclass
class TokenLedger:
    #: bucket -> maximum tokens that may be consumed in this run
    caps: dict[str, int]
    #: bucket -> tokens actually consumed (persisted in checkpoints)
    consumed: dict[str, int] = field(default_factory=dict)
    #: bucket -> total available tokens (for epoch diagnostics)
    available: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.caps = {str(k): int(v) for k, v in self.caps.items()}
        self.available = {str(k): int(v) for k, v in self.available.items()}
        for k in list(self.caps):
            self.consumed.setdefault(k, 0)
        for k, v in self.consumed.items():
            if v < 0:
                raise ValueError(f"negative consumed tokens for {k}")
            if k in self.caps and v > self.caps[k]:
                raise ValueError(f"consumed tokens for {k} exceed cap")

    def can_consume(self, bucket: str, tokens: int) -> bool:
        return self.consumed.get(bucket, 0) + int(tokens) <= self.caps.get(bucket, 0)

    def record(self, bucket: str, tokens: int) -> None:
        if not self.can_consume(bucket, tokens):
            raise EpochCapReached(f"{bucket}: {self.consumed.get(bucket, 0)} + {tokens} > cap {self.caps.get(bucket)}")
        self.consumed[bucket] = self.consumed.get(bucket, 0) + int(tokens)

    def epoch_fraction(self, bucket: str) -> float:
        avail = self.available.get(bucket, 0)
        return self.consumed.get(bucket, 0) / avail if avail else 0.0

    def remaining(self, bucket: str) -> int:
        return max(0, self.caps.get(bucket, 0) - self.consumed.get(bucket, 0))

    def state_dict(self) -> dict[str, Any]:
        return {"caps": dict(self.caps), "consumed": dict(self.consumed),
                "available": dict(self.available)}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.caps = {str(k): int(v) for k, v in (state.get("caps") or self.caps).items()}
        self.consumed = {str(k): int(v) for k, v in (state.get("consumed") or {}).items()}
        self.available = {str(k): int(v) for k, v in (state.get("available") or self.available).items()}
        for k in self.consumed:
            if k in self.caps and self.consumed[k] > self.caps[k]:
                raise ValueError(f"restored consumed tokens for {k} exceed cap")


def choose_profile(
    weights: Mapping[str, float],
    ledger: TokenLedger,
    batch_tokens_by_bucket: Mapping[str, int],
    rng: np.random.Generator,
) -> str:
    """Sample a bucket according to mix weights, excluding capped buckets."""
    names, probs = [], []
    for k, w in weights.items():
        if w <= 0:
            continue
        n = int(batch_tokens_by_bucket.get(k, 0))
        if n <= 0 or not ledger.can_consume(k, n):
            continue
        names.append(k)
        probs.append(float(w))
    if not names:
        raise EpochCapReached(f"all buckets capped: {dict(ledger.consumed)} / {dict(ledger.caps)}")
    p = np.asarray(probs, dtype=np.float64)
    p /= p.sum()
    return names[int(rng.choice(len(names), p=p))]


class CappedShards:
    """Thin wrapper around a `Shards`-like object that updates a ledger."""

    def __init__(self, shards: Any, ledger: TokenLedger, weights: Mapping[str, float]):
        self.shards = shards
        self.ledger = ledger
        self.weights = dict(weights)
        #: token count of one `batch()` call for each bucket (seq+1 window)
        self.batch_tokens: dict[str, int] = {}

    def note_batch_shape(self, bucket: str, batch: int, seq: int) -> None:
        self.batch_tokens[bucket] = int(batch) * int(seq)

    def pick_profile(self, rng: np.random.Generator) -> str:
        return choose_profile(self.weights, self.ledger, self.batch_tokens, rng)

    def batch(self, prof: str, batch: int, seq: int, rng: np.random.Generator):
        self.note_batch_shape(prof, batch, seq)
        out = self.shards.batch(prof, batch, seq, rng)
        self.ledger.record(prof, batch * seq)
        return out
