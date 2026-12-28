# -*- coding: utf-8 -*-
"""CPU tests for the MoE router confusion counting helpers."""
from __future__ import annotations

import importlib.util
import pathlib

import torch


def _load():
    p = pathlib.Path(__file__).resolve().parents[1] / "ops/eval/_moe_router_confusion.py"
    spec = importlib.util.spec_from_file_location("mrc", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_topk_stats_basic():
    m = _load()
    probs = torch.tensor(
        [[0.60, 0.30, 0.05, 0.05], [0.10, 0.20, 0.60, 0.10]], dtype=torch.float32
    )
    st = m.topk_stats(probs, 2, norm_topk=True)
    assert st["ntok"] == 2
    assert st["top1"].tolist() == [1, 0, 1, 0]
    assert st["top2"].tolist() == [1, 2, 1, 0]
    # pairs: (0,1) once, (1,2) once
    assert m.pair_counts(st["pairs"], 4) == {"0+1": 1, "1+2": 1}
    # normalised gate weights: (0.6,0.3)->(2/3,1/3), (0.6,0.2)->(3/4,1/4)
    w = st["wsum"]
    assert abs(w[0] - 2 / 3) < 1e-5 and abs(w[1] - (1 / 3 + 1 / 4)) < 1e-5
    assert abs(w[2] - 3 / 4) < 1e-5
    # entropy is in [0, 1]
    assert 0.0 <= st["ent"] / 2 <= 1.0


def test_summarize_group_shares_and_lift():
    m = _load()
    E = 4
    acc = {
        "ntok": 0,
        "n_layers": 1,
        "top1": torch.zeros(E, dtype=torch.long),
        "top2": torch.zeros(E, dtype=torch.long),
        "wsum": torch.zeros(E, dtype=torch.float64),
        "pairs": torch.zeros(E * E, dtype=torch.long),
        "probsum": torch.zeros(E, dtype=torch.float64),
        "ent": 0.0,
        "layer_top1": [0],
        "layer_top1_share": [0.5],
    }
    for _ in range(2):
        probs = torch.tensor(
            [[0.60, 0.30, 0.05, 0.05], [0.10, 0.20, 0.60, 0.10]], dtype=torch.float32
        )
        st = m.topk_stats(probs, 2, norm_topk=True)
        acc["ntok"] += st["ntok"]
        acc["top1"] += st["top1"]
        acc["top2"] += st["top2"]
        acc["wsum"] += st["wsum"]
        acc["pairs"] += st["pairs"]
        acc["probsum"] += st["probsum"]
        acc["ent"] += st["ent"]
    res = m.summarize_group(acc, E, 2, 1)
    assert res["top1_share"] == {"0": 0.5, "1": 0.0, "2": 0.5, "3": 0.0}
    assert res["top2_share"] == {"0": 0.25, "1": 0.5, "2": 0.25, "3": 0.0}
    pairs = {p["pair"]: p for p in res["pairs"]}
    assert set(pairs) == {"0+1", "1+2"}
    # both pairs have share 0.5; lifts: 0+1 = 0.5/(0.25*0.5) = 4,
    # 1+2 = 0.5/(0.5*0.25) = 4
    assert abs(pairs["1+2"]["lift"] - 4.0) < 1e-6
    assert abs(pairs["0+1"]["lift"] - 4.0) < 1e-6
    assert abs(sum(p["share"] for p in res["pairs"]) - 1.0) < 1e-9
    # per example e1 gate sum = 1/3 + 1/4 = 7/12, total weight = 2 tokens => 0.2917
    assert abs(res["gate_weight_share"]["1"] - 0.2917) < 1e-3
    assert res["layer_top1"] == [0]


def test_row_text_variants():
    m = _load()
    assert m.row_text({"prompt": "Q:", "answer": "A"}) == "Q:A"
    assert m.row_text({"q": "问题", "answer": "答案"}) == "问：问题\n答：答案"
