# -*- coding: utf-8 -*-
import importlib.util
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_scorer():
    spec = importlib.util.spec_from_file_location("es", ROOT / "ops/eval/_eval_expert_suite.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _gold_answer(r):
    t = r["type"]
    if t in ("numeric", "mcq"):
        return str(r["answer"])
    if t in ("short", "translation", "open"):
        s = " ".join(g.split("|")[0] for g in (r.get("must_include") or []))
        if t == "open":
            lo = int(r.get("min_chars") or 0)
            if len(s) < lo:
                s = s + "补" * (lo - len(s))
        return s
    if t == "tool":
        args = {f"k{i}": g.split("|")[0] for i, g in enumerate(r.get("must_include") or [])}
        return json.dumps({"tool": r["answer"], "args": args}, ensure_ascii=False)
    raise AssertionError(t)


def test_v25_probes():
    files = sorted((ROOT / "docs/bench/expert_probes_v25").glob("*.jsonl"))
    files = [f for f in files if f.name != "all.jsonl"]
    assert len(files) == 6
    rows = []
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    assert len(rows) == 360
    assert len({r["id"] for r in rows}) == 360
    for probe in ("arith", "logic", "english", "codetool", "story", "safety"):
        assert sum(1 for r in rows if r["subject"] == probe) == 60
    m = _load_scorer()
    for r in rows:
        ok, got, note = m.score_item(r, _gold_answer(r))
        assert ok, (r["id"], r["type"], note)
