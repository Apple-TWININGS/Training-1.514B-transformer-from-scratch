import pytest

torch = pytest.importorskip("torch")

from ops.train._train_moe_router_v23 import router_stats


def _make_logits(B=2, T=5, E=6, layers=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    # 2D flattened (B*T, E) for the first layer, 3D (B, T, E) for the second
    flat = torch.randn(B * T, E, generator=g)
    cube = torch.randn(B, T, E, generator=g)
    return (flat, cube)


def test_router_stats_shapes_and_conservation():
    B, T, E, layers = 2, 5, 6, 2
    logits = _make_logits(B, T, E)
    lengths = [5, 3]
    groups = ["general", "reasoning"]
    st = router_stats(logits, groups, lengths, E, top_k=2, norm_topk_prob=True)

    assert st["n_layers"] == layers
    assert st["n_tokens_valid"] == 5 + 3
    assert len(st["mean_prob"]) == E
    assert sum(st["mean_prob"]) == pytest.approx(1.0, abs=1e-3)
    assert sum(st["topk_share"]) == pytest.approx(1.0, abs=1e-3)
    assert sum(st["topk_weight_share"]) == pytest.approx(1.0, abs=1e-3)
    # top-2 selection share sums to 1 across experts
    assert all(0.0 <= x <= 1.0 for x in st["topk_share"])
    assert st["dead_experts_lt1pct"] >= 0
    # per-group selection shares also sum to 1
    for g in groups:
        gg = st["groups"][g]
        assert sum(gg["topk_share"]) == pytest.approx(1.0, abs=1e-3)
        assert sum(gg["mean_prob"]) == pytest.approx(1.0, abs=1e-3)
        assert gg["n_tokens"] in (5, 3)


def test_router_stats_masks_padding():
    B, T, E = 2, 6, 4
    # make padding positions extremely confident for expert 0; they must not count
    logits = torch.zeros(B, T, E)
    logits[:, :, 0] = 100.0
    lengths = [2, 6]
    groups = ["a", "b"]
    st = router_stats((logits,), groups, lengths, E, top_k=2, norm_topk_prob=True)
    assert st["n_tokens_valid"] == 8  # 2 + 6, not 12
    assert st["groups"]["a"]["n_tokens"] == 2
    assert st["groups"]["b"]["n_tokens"] == 6
