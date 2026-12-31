#!/usr/bin/env python
"""Merge the three adaptive IFEval shards and run the official Google IFEval evaluator.

Official code: google-research/google-research/instruction_following_eval
(fetched 2026-12-21, directory commit e6890f85757dd84e27ca6df2dd30651dafad28e0).

Usage:
  python score_ifeval.py merge
  python score_ifeval.py evaluate
  python score_ifeval.py both
"""
from __future__ import annotations

import collections
import contextlib
import io
import json
import os
import re
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OFFICIAL = ROOT / "official_ifeval"
RESULTS = ROOT / "results"
NLTK_DATA = ROOT / "nltk_data"
os.environ["NLTK_DATA"] = str(NLTK_DATA)


def merge():
    inp = [json.loads(l) for l in (ROOT / "data/ifeval/input_data.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    order = [str(r["key"]) for r in inp]
    shard_files = [RESULTS / f"ifeval_v16_s{i}.jsonl" for i in range(3)]
    rows = []
    for p in shard_files:
        if not p.exists():
            raise SystemExit(f"missing shard output {p}")
        rows += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(rows) != 541:
        raise SystemExit(f"expected 541 rows, got {len(rows)}")
    ids = [str(r["id"]) for r in rows]
    if len(set(ids)) != 541 or set(ids) != set(order):
        raise SystemExit("id mismatch or duplicates across shards")
    by_id = {str(r["id"]): r for r in rows}
    merged = []
    for src in inp:
        r = by_id[str(src["key"])]
        if r["prompt"] != src["prompt"]:
            raise SystemExit(f"prompt mismatch for key {src['key']}")
        merged.append({
            "id": str(src["key"]),
            "key": src["key"],
            "prompt": src["prompt"],
            "response": r["response"],
            "instruction_id_list": src["instruction_id_list"],
            "kwargs": src["kwargs"],
            "max_new_budget": r.get("max_new_budget"),
            "n_prompt_tokens": r.get("n_prompt_tokens"),
            "n_new_tokens": r.get("n_new_tokens"),
            "finish_reason": r.get("finish_reason"),
            "elapsed_s": r.get("elapsed_s"),
        })
    (RESULTS / "ifeval_v16.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in merged) + "\n", encoding="utf-8")
    (RESULTS / "ifeval_v16_responses.jsonl").write_text(
        "\n".join(json.dumps({"prompt": r["prompt"], "response": r["response"]}, ensure_ascii=False) for r in merged) + "\n",
        encoding="utf-8",
    )
    summaries = []
    for i in range(3):
        p = RESULTS / f"ifeval_v16_s{i}_summary.json"
        if p.exists():
            summaries.append(json.loads(p.read_text(encoding="utf-8")))
    gen_summary = {
        "benchmark": "IFEval (Google Research instruction_following_eval, 541 prompts)",
        "model": "V16 ckpt_sft_233000_v16_cmmlu_official.pt",
        "decoding": "greedy, bf16, no chat template, raw prompt, EOS stop",
        "budget": {"default_max_new": 384, "cap_max_new": 1280, "rule": "adaptive from explicit length/frequency constraints; see gen_ifeval_adaptive.py"},
        "n": len(merged),
        "n_new_tokens": sum(int(r["n_new_tokens"] or 0) for r in merged),
        "finish_reason_counts": dict(collections.Counter(r["finish_reason"] for r in merged)),
        "budget_counts": dict(collections.Counter(r["max_new_budget"] for r in merged)),
        "empty_responses": sum(1 for r in merged if not r["response"].strip()),
        "shard_summaries": summaries,
        "wall_s_sum_of_shards": sum(float(s.get("wall_s_this_run", 0)) for s in summaries),
        "wall_s_max_shard": max((float(s.get("wall_s_this_run", 0)) for s in summaries), default=None),
    }
    (RESULTS / "ifeval_v16_generation_summary.json").write_text(json.dumps(gen_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"merged {len(merged)} rows; tokens={gen_summary['n_new_tokens']} finish={gen_summary['finish_reason_counts']} empty={gen_summary['empty_responses']}")


def _setup_official():
    # make `from instruction_following_eval import ...` resolve to the fetched official files
    pkg = types.ModuleType("instruction_following_eval")
    pkg.__path__ = [str(OFFICIAL)]
    sys.modules["instruction_following_eval"] = pkg
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from instruction_following_eval import evaluation_lib  # noqa: E402
    return evaluation_lib


def evaluate():
    evaluation_lib = _setup_official()
    inp_path = ROOT / "data/ifeval/input_data.jsonl"
    resp_path = RESULTS / "ifeval_v16_responses.jsonl"
    inputs = evaluation_lib.read_prompt_list(str(inp_path))
    p2r = evaluation_lib.read_prompt_to_response_dict(str(resp_path))
    if len(inputs) != 541 or len(p2r) != 541:
        raise SystemExit(f"bad counts: inputs={len(inputs)} responses={len(p2r)}")

    outputs = {}
    report_text = {}
    for name, func in [("strict", evaluation_lib.test_instruction_following_strict),
                       ("loose", evaluation_lib.test_instruction_following_loose)]:
        outs = [func(inp, p2r) for inp in inputs]
        outputs[name] = outs
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            evaluation_lib.print_report(outs)
        report_text[name] = buf.getvalue()
        out_file = RESULTS / f"ifeval_v16_official_{name}.jsonl"
        evaluation_lib.write_outputs(str(out_file), outs)
        print(f"=== official {name} report ===")
        print(report_text[name])

    def summarize(outs):
        prompt_ok = sum(1 for o in outs if o.follow_all_instructions)
        instr_total = sum(len(o.instruction_id_list) for o in outs)
        instr_ok = sum(sum(o.follow_instruction_list) for o in outs)
        tier0 = collections.defaultdict(lambda: [0, 0])
        tier1 = collections.defaultdict(lambda: [0, 0])
        for o in outs:
            for iid, ok in zip(o.instruction_id_list, o.follow_instruction_list):
                tier0[iid.split(":")[0]][0] += int(ok); tier0[iid.split(":")[0]][1] += 1
                tier1[iid][0] += int(ok); tier1[iid][1] += 1
        return {
            "prompt_total": len(outs),
            "prompt_correct": prompt_ok,
            "prompt_accuracy": prompt_ok / len(outs),
            "instruction_total": instr_total,
            "instruction_correct": instr_ok,
            "instruction_accuracy": instr_ok / instr_total,
            "tier0": {k: {"correct": v[0], "total": v[1], "accuracy": v[0] / v[1]} for k, v in sorted(tier0.items())},
            "tier1": {k: {"correct": v[0], "total": v[1], "accuracy": v[0] / v[1]} for k, v in sorted(tier1.items())},
        }

    summary = {"evaluator": "official google-research instruction_following_eval (unmodified)", "n": 541,
               "strict": summarize(outputs["strict"]), "loose": summarize(outputs["loose"])}
    # extra descriptive stats from per-item outputs
    for name in ("strict", "loose"):
        outs = outputs[name]
        by_n = collections.defaultdict(lambda: [0, 0])
        hist = collections.Counter()
        for o in outs:
            k = len(o.instruction_id_list)
            by_n[k][0] += int(o.follow_all_instructions); by_n[k][1] += 1
            hist[sum(o.follow_instruction_list)] += 1
        summary[name]["by_num_instructions"] = {str(k): {"correct": v[0], "total": v[1], "accuracy": v[0] / v[1]} for k, v in sorted(by_n.items())}
        summary[name]["constraints_satisfied_histogram"] = dict(sorted(hist.items()))
    strict_out = outputs["strict"]
    summary["joint"] = {
        "strict_only": sum(1 for s, l in zip(strict_out, outputs["loose"]) if s.follow_all_instructions and not l.follow_all_instructions),
        "loose_only": sum(1 for s, l in zip(strict_out, outputs["loose"]) if l.follow_all_instructions and not s.follow_all_instructions),
        "both": sum(1 for s, l in zip(strict_out, outputs["loose"]) if s.follow_all_instructions and l.follow_all_instructions),
        "neither": sum(1 for s, l in zip(strict_out, outputs["loose"]) if not s.follow_all_instructions and not l.follow_all_instructions),
    }
    (RESULTS / "ifeval_v16_official_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS / "ifeval_v16_official_report.txt").write_text("\n".join(report_text.values()), encoding="utf-8")
    print(f"SUMMARY strict={summary['strict']['prompt_correct']}/541={summary['strict']['prompt_accuracy']:.4%} "
          f"instruction={summary['strict']['instruction_correct']}/{summary['strict']['instruction_total']}={summary['strict']['instruction_accuracy']:.2%}; "
          f"loose={summary['loose']['prompt_correct']}/541={summary['loose']['prompt_accuracy']:.4%} "
          f"instruction={summary['loose']['instruction_correct']}/{summary['loose']['instruction_total']}={summary['loose']['instruction_accuracy']:.2%}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "both"
    if mode in ("merge", "both"):
        merge()
    if mode in ("evaluate", "both"):
        evaluate()
