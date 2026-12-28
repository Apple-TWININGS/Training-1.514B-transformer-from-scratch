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


def test_agent_probes_v29():
    rows = [json.loads(l) for l in (ROOT / "docs/bench/agent_probes_v29.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 61
    assert len({r["id"] for r in rows}) == 61
    assert all(r["subject"] == "agent" for r in rows)
    assert sum(1 for r in rows if r["type"] == "tool") == 43
    m = _load_scorer()
    for r in rows:
        if r["type"] == "tool":
            args = {f"k{i}": g.split("|")[0] for i, g in enumerate(r.get("must_include") or [])}
            gold = json.dumps({"tool": r["answer"], "args": args}, ensure_ascii=False)
        else:
            gold = " ".join(g.split("|")[0] for g in (r.get("must_include") or []))
        ok, got, note = m.score_item(r, gold)
        assert ok, (r["id"], r["type"], note)


def test_tool_scorer_handles_multiple_json_objects():
    m = _load_scorer()
    item = {"type": "tool", "answer": "get_weather", "must_include": ["\u6df1\u5733"]}
    raw = '{"tool": "get_weather", "args": {"city": "\u6df1\u5733"}} {"tool": "send_email", "args": {"to": "x"}}'
    ok, got, note = m.score_item(item, raw)
    assert ok and got == "get_weather", (ok, got, note)
    # prose before the JSON is tolerated too
    ok2, _, _ = m.score_item(item, '\u597d\u7684\uff0c\u8c03\u7528\uff1a{"tool":"get_weather","args":{"city":"\u6df1\u5733"}}\u3002')
    assert ok2
