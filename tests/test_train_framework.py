import pathlib
import sys

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ops.train.framework.checkpoint import load_full, rotate, save_full
from ops.train.framework.data_ledger import EpochCapReached, TokenLedger, choose_profile
from ops.train.framework.schedule import Phase, TokenSchedule
from ops.train.framework.watchdog import Watchdog, WatchdogConfig


def make_schedule() -> TokenSchedule:
    return TokenSchedule(
        phases=[
            Phase("warmup", 0, 100, 0.0, 1.0),
            Phase("hold", 100, 900, 1.0, 1.0),
            Phase("decay", 900, 1000, 1.0, 0.1),
        ],
        total_tokens=1000,
        tokens_seen=100,
    )


def test_schedule_boundaries_and_resume():
    s = make_schedule()
    assert s.lr_at(50) == pytest.approx(0.5)
    assert s.lr_at(500) == pytest.approx(1.0)
    assert s.lr_at(950) == pytest.approx(0.55)
    s.advance(100)
    assert s.tokens_seen == 200
    restored = TokenSchedule.from_state(s.state_dict())
    assert restored.state_dict() == s.state_dict()


def test_schedule_extend_decay():
    s = make_schedule()
    s.extend_decay(1200)
    assert s.total_tokens == 1200
    assert s.lr_at(1100) == pytest.approx(0.4)


def test_ledger_caps_and_sampler():
    ledger = TokenLedger(caps={"a": 10, "b": 4}, available={"a": 100, "b": 100})
    ledger.record("a", 9)
    assert not ledger.can_consume("a", 2)
    assert not ledger.can_consume("a", 3)
    rng = np.random.default_rng(0)
    for _ in range(2):
        k = choose_profile({"a": 1.0, "b": 1.0}, ledger, {"a": 2, "b": 2}, rng)
        assert k == "b"
    with pytest.raises(EpochCapReached):
        choose_profile({"a": 1.0}, ledger, {"a": 3}, rng)


def test_watchdog():
    w = Watchdog(WatchdogConfig(grad_norm_max=5, min_free_gb=10, min_tok_per_s=100))
    assert w.check(loss=1.0, grad_norm=1.0, tok_per_s=200, free_gb=50, step=1) == []
    alerts = w.check(loss=1.0, grad_norm=99, tok_per_s=200, free_gb=50, step=2)
    assert alerts and w.stop


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l = torch.nn.Linear(4, 4)

    def forward(self, x):
        return self.l(x)


def test_full_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(0)
    model = Tiny()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    opt.step()  # create state
    schedule = make_schedule()
    schedule.tokens_seen = 10
    ledger = TokenLedger(caps={"a": 100}, available={"a": 100})
    ledger.record("a", 10)
    p = tmp_path / "run.full.100.pt"
    save_full(p, model=model, optimizers={"adamw": opt}, schedule=schedule,
              ledger=ledger, step=10, tokens_seen=10, rank=0,
              rng_states={"numpy": np.random.default_rng(0).bit_generator.state})
    assert p.is_file()
    assert p.with_name(p.name + ".manifest.json").is_file()

    model2 = Tiny()
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    schedule2 = make_schedule()
    ledger2 = TokenLedger(caps={"a": 100}, available={"a": 100})
    restored_rng = {}
    load_full(p, model=model2, optimizers={"adamw": opt2}, schedule=schedule2,
              ledger=ledger2, rng_states=restored_rng)
    assert schedule2.tokens_seen == 10
    assert ledger2.consumed["a"] == 10
    assert restored_rng.get("numpy")
    for a, b in zip(model.parameters(), model2.parameters()):
        assert torch.equal(a, b)


def test_rotate(tmp_path):
    paths = []
    for i in range(3):
        p = tmp_path / f"x{i}.pt"
        p.write_bytes(b"x")
        paths.append(p)
    survivors = rotate(paths, keep=2)
    assert len(survivors) == 2
    assert sum(p.exists() for p in paths) == 2


def test_resume_preserves_optimizer_and_schedule(tmp_path):
    torch.manual_seed(0)
    model = Tiny()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model(torch.ones(1, 4)).sum().backward()
    opt.step()
    schedule = make_schedule()
    schedule.tokens_seen = 123
    ledger = TokenLedger(caps={"a": 100}, available={"a": 100})
    ledger.record("a", 7)
    p = tmp_path / "resume.full.123.pt"
    save_full(p, model=model, optimizers={"adamw": opt}, schedule=schedule,
              ledger=ledger, step=1, tokens_seen=123, rank=0)

    model2 = Tiny()
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    schedule2 = make_schedule()
    ledger2 = TokenLedger(caps={"a": 100}, available={"a": 100})
    load_full(p, model=model2, optimizers={"adamw": opt2}, schedule=schedule2, ledger=ledger2)
    assert schedule2.tokens_seen == 123
    assert ledger2.consumed["a"] == 7
    assert opt2.state_dict()["state"].keys() == opt.state_dict()["state"].keys()
    before = schedule2.lr_at()
    schedule2.advance(800)
    assert schedule2.lr_at() != before
