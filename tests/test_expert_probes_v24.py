# -*- coding: utf-8 -*-
import importlib.util
import json
import pathlib
import sys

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
        text = ""
        for grp in r.get("must_include") or []:
            text += grp.split("|")[0] + " "
        return text
    if t == "tool":
        args = {}
        for grp in r.get("must_include") or []:
            args[grp] = grp.split("|")[0]
        return json.dumps({"tool": r["answer"], "args": args}, ensure_ascii=False)
    raise AssertionError(t)


def test_probe_files_and_scorer():
    files = sorted((ROOT / "docs/bench/expert_probes_v24").glob("*.jsonl"))
    files = [f for f in files if f.name != "all.jsonl"]
    assert len(files) == 6
    rows = []
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids))
    assert len(rows) == 144
    m = _load_scorer()
    for r in rows:
        ans = _gold_answer(r)
        if r["type"] == "open":
            lo = int(r.get("min_chars") or 0)
            if len(ans) < lo:
                ans = ans + "补" * (lo - len(ans))
        ok, got, note = m.score_item(r, ans)
        assert ok, (r["id"], r["type"], ans, note)
