# -*- coding: utf-8 -*-
"""`research/pretrain500.py` 存盘保护的不变量（原子写 + 快照轮转）。

事故形状（改之前就是这样）：`latest.pt` 是 1.0–1.2 GB 的单一文件，**原地覆盖**；
写一半被打断（掉线 / OOM / 盘满）就把唯一的最新权重写成废文件，只能退回几小时前的
`best.pt`。两条腿分别还要跑 78 h / 52 h，中间撞上一次就白跑。
"""
from __future__ import annotations

import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from research.pretrain500 import _atomic_save, _rotate_ckpt  # noqa: E402


def test_atomic_save_leaves_no_tmp(tmp_path: pathlib.Path):
    p = tmp_path / "M500.latest.pt"
    _atomic_save({"step": 1, "model": {"w": torch.zeros(2)}}, p)
    assert p.is_file() and not (tmp_path / "M500.latest.pt.tmp").exists()
    assert torch.load(p, weights_only=False)["step"] == 1


def test_interrupted_save_keeps_old_file(tmp_path: pathlib.Path, monkeypatch):
    """写一半炸掉 ⇒ **旧文件必须还在且完好**（这正是原地覆盖做不到的）。"""
    p = tmp_path / "M500.latest.pt"
    _atomic_save({"step": 100, "model": {"w": torch.zeros(2)}}, p)

    def boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr("research.pretrain500.torch.save", boom)
    with pytest.raises(OSError):
        _atomic_save({"step": 200}, p)
    monkeypatch.undo()
    assert torch.load(p, weights_only=False)["step"] == 100, "旧快照被破坏了"


def test_rotate_keeps_only_last_n(tmp_path: pathlib.Path):
    latest = tmp_path / "M500.latest.pt"
    for step in (500, 1000, 1500, 2000):
        _atomic_save({"step": step}, latest)
        _rotate_ckpt(tmp_path, "M500", latest, step, keep=2)
    names = sorted(p.name for p in tmp_path.glob("M500.step*.pt"))
    assert names == ["M500.step1500.pt", "M500.step2000.pt"], names


def test_rotate_zero_disables_snapshots(tmp_path: pathlib.Path):
    latest = tmp_path / "M500.latest.pt"
    _atomic_save({"step": 500}, latest)
    _rotate_ckpt(tmp_path, "M500", latest, 500, keep=0)
    assert not list(tmp_path.glob("M500.step*.pt"))
