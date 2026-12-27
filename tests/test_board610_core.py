# -*- coding: utf-8 -*-
import collections
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ops" / "eval"))

from _board610_score import load_bench  # noqa: E402


def test_610_composition_and_core():
    bench = load_bench(ROOT)
    assert len(bench) == 610
    dims = collections.Counter(it.get("dim") for it in bench.values())
    assert dims["domain"] == 140
    assert dims["agent"] == 125
    assert dims["knowledge"] == 87
    assert dims["reasoning"] == 47
    assert sum(n for d, n in dims.items() if d != "domain") == 470
