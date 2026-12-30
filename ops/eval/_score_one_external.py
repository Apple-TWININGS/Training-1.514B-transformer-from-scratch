#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Score just one external-small panel (cmmlu or ifeval) for a run."""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--which", choices=["cmmlu", "ifeval"], required=True)
    ap.add_argument("--data-dir", default=str(ROOT / "docs/bench/external_small"))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("ext", ROOT / "ops/eval/_score_external_small.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    rd = pathlib.Path(a.run_dir)
    if a.which == "cmmlu":
        res = m.score_cmmlu(rd, a.name)
        summary = {"name": a.name, "cmmlu": {"accuracy": round(res["accuracy"], 4), "n": res.get("n")}}
    else:
        res = m.score_ifeval(rd, a.name, pathlib.Path(a.data_dir))
        summary = {"name": a.name, "ifeval": {
            "strict": round(res["strict"]["prompt_accuracy"], 4),
            "loose": round(res["loose"]["prompt_accuracy"], 4),
            "n": res["strict"].get("prompt_total")}}
    print(json.dumps(summary, ensure_ascii=False))
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
