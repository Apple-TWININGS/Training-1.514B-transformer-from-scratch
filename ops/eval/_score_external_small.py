#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Score the official external subsets: CMMLU-150 (A-D) and IFEval-150.

The IFEval scorer is the unmodified Google Research evaluator copied under
ops/eval/external_ifeval_bbh/official_ifeval.  CMMLU uses the project's earlier
0-shot extraction (first A-D character in the response); no text is rewritten.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import pathlib
import re
import sys
import tempfile
import types

ROOT = pathlib.Path(__file__).resolve().parents[2]
IFEVAL_ROOT = ROOT / "ops" / "eval" / "external_ifeval_bbh"
OFFICIAL = IFEVAL_ROOT / "official_ifeval"
NLTK_LOCAL = ROOT / ".cache" / "external_ifeval_bbh" / "nltk_data"


def cmmlu_extract(text: str) -> str:
    return next((ch for ch in text.upper() if ch in "ABCD"), "")


def score_cmmlu(run_dir: pathlib.Path, name: str):
    rows = [json.loads(l) for l in (run_dir / f"{name}_cmmlu.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ok = 0; bysub = {}; option = {}
    out = []
    for r in rows:
        pred = cmmlu_extract(r.get("response", ""))
        good = pred == r["answer"]
        ok += int(good)
        bysub.setdefault(r["subject"], [0, 0]); bysub[r["subject"]][0] += int(good); bysub[r["subject"]][1] += 1
        option[pred] = option.get(pred, 0) + 1
        out.append({"id": r["id"], "subject": r["subject"], "gold": r["answer"], "pred": pred, "ok": good,
                    "response": r.get("response", "")})
    (run_dir / f"{name}_cmmlu_scored.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
    return {"n": len(rows), "correct": ok, "accuracy": ok / len(rows) if rows else 0.0,
            "by_subject": {k: {"correct": v[0], "n": v[1], "accuracy": v[0] / v[1]} for k, v in sorted(bysub.items())},
            "pred_distribution": dict(sorted(option.items()))}


def _setup_official():
    pkg = types.ModuleType("instruction_following_eval")
    pkg.__path__ = [str(OFFICIAL)]
    sys.modules["instruction_following_eval"] = pkg
    if str(IFEVAL_ROOT) not in sys.path:
        sys.path.insert(0, str(IFEVAL_ROOT))
    from instruction_following_eval import evaluation_lib  # noqa: E402
    return evaluation_lib


def score_ifeval(run_dir: pathlib.Path, name: str, data_dir: pathlib.Path,
                 ifeval_file: str = "ifeval_150.jsonl"):
    if NLTK_LOCAL.is_dir():
        os.environ.setdefault("NLTK_DATA", str(NLTK_LOCAL))
    evaluation_lib = _setup_official()
    rows = [json.loads(l) for l in (run_dir / f"{name}_ifeval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    inputs = evaluation_lib.read_prompt_list(str(data_dir / ifeval_file))
    # official reader expects prompt->response; write a temporary response file
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".jsonl", delete=False) as tf:
        for r in rows:
            tf.write(json.dumps({"prompt": r["prompt"], "response": r.get("response", "")}, ensure_ascii=False) + "\n")
        tmp = tf.name
    try:
        p2r = evaluation_lib.read_prompt_to_response_dict(tmp)
    finally:
        os.unlink(tmp)
    outputs = {}
    for mode, fn in [("strict", evaluation_lib.test_instruction_following_strict),
                     ("loose", evaluation_lib.test_instruction_following_loose)]:
        outputs[mode] = [fn(inp, p2r) for inp in inputs]

    def summarize(outs):
        pc = sum(1 for o in outs if o.follow_all_instructions)
        it = sum(len(o.instruction_id_list) for o in outs)
        ic = sum(sum(o.follow_instruction_list) for o in outs)
        by = {}
        for o in outs:
            for iid, ok in zip(o.instruction_id_list, o.follow_instruction_list):
                by.setdefault(iid, [0, 0]); by[iid][0] += int(ok); by[iid][1] += 1
        return {"prompt_total": len(outs), "prompt_correct": pc,
                "prompt_accuracy": pc / len(outs) if outs else 0.0,
                "instruction_total": it, "instruction_correct": ic,
                "instruction_accuracy": ic / it if it else 0.0,
                "by_type": {k: {"correct": v[0], "n": v[1], "accuracy": v[0] / v[1]} for k, v in sorted(by.items())}}

    strict, loose = summarize(outputs["strict"]), summarize(outputs["loose"])
    # per-item rows for paired comparisons
    per = []
    for inp, s, l in zip(inputs, outputs["strict"], outputs["loose"]):
        per.append({"key": inp.key, "strict": bool(s.follow_all_instructions), "loose": bool(l.follow_all_instructions),
                    "instructions": list(inp.instruction_id_list)})
    (run_dir / f"{name}_ifeval_scored.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in per) + "\n", encoding="utf-8")
    return {"n": len(inputs), "strict": strict, "loose": loose}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data-dir", default=str(ROOT / "docs/bench/external_small"))
    ap.add_argument("--ifeval-file", default="ifeval_150.jsonl")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run_dir = pathlib.Path(a.run_dir)
    data_dir = pathlib.Path(a.data_dir)
    res = {"name": a.name,
           "cmmlu": score_cmmlu(run_dir, a.name),
           "ifeval": score_ifeval(run_dir, a.name, data_dir, a.ifeval_file)}
    res["note"] = "CMMLU official test items, 0-shot; IFEval official prompts, official strict/loose."
    out = pathlib.Path(a.out) if a.out else run_dir / f"{a.name}_external_summary.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"name": a.name,
                      "cmmlu": round(res["cmmlu"]["accuracy"], 4),
                      "ifeval_strict": round(res["ifeval"]["strict"]["prompt_accuracy"], 4),
                      "ifeval_loose": round(res["ifeval"]["loose"]["prompt_accuracy"], 4)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
