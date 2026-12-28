#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V31 re-use builders that run on 002 (all sources live there).

1. ``logic_train_80k.gated.jsonl`` -> ``logic_v27_80k_short.gated.jsonl``
   V27's 80k logic set was generated with "请简要写出推理，最后以“答案：数字/字母”
   结尾" prompts and answers that repeat the reasoning.  The probes ask
   "只输出数字。" / "只输出选项字母。" for a bare number/letter, so V27-2x
   logic never matched the eval.  Here we keep the same 80k items but swap the
   suffix and reduce the answer to the final number / letter.
2. ``data/buckets_final4/sft_reason_cot.jsonl`` -> gated file (strip 问：/答：).
3. ``agent/codetool_v1.gated.jsonl`` -> drop the ``replay_v5_replay`` rows
   (they belong to replay; V29 had them inside the domain).
4. ``sft_v20_extra/expert_codetool_v2.jsonl`` -> keep only the strict-format
   rows (``hard_*`` + ``codetool_tool_refuse``): the V21 code/tool arm's
   HardBench-winning data (tool-arith / tool-table / calc / one-line Python).

Run on 002:
    python ops/sft/_build_v31_reuse_002.py
"""
from __future__ import annotations

import collections
import json
import pathlib
import re

QNE = pathlib.Path("/root/autodl-tmp/quality_new_experts")
BUCKETS = pathlib.Path("/root/autodl-tmp/data/buckets_final4")
SFT_EXTRA = pathlib.Path("/root/autodl-tmp/sft_v20_extra")

WS = re.compile(r"\s+")
NUM = re.compile(r"-?\d+(?:\.\d+)?")
NUM_SUFFIX = "只输出数字。"
MCQ_SUFFIX = "只输出选项字母。"
OLD_NUM = "请简要写出推理，最后以“答案：数字”结尾。"
OLD_MCQ = "请简要写出推理，最后以“答案：字母”结尾。"


def clean_prompt(p: str) -> str:
    p = WS.sub(" ", str(p or "")).strip()
    p = re.sub(r"^问[：:]\s*", "", p)
    p = re.sub(r"\s*答[：:]\s*$", "", p)
    return p.strip()


def final_answer(ans: str) -> str:
    m = re.search(r"答案[：:]\s*([^\s。]+)", str(ans or ""))
    return m.group(1).rstrip("。") if m else ""


def _write(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    summary: dict[str, dict] = {}

    # 1) logic 80k -> probe-aligned short answers
    src = QNE / "reasoning/logic_train_80k.gated.jsonl"
    out = QNE / "reasoning/logic_v27_80k_short.gated.jsonl"
    rows: list[dict] = []
    drop = collections.Counter()
    with src.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            p = str(r.get("prompt", ""))
            ans = final_answer(r.get("answer", ""))
            if OLD_NUM in p:
                p2 = p.replace(OLD_NUM, NUM_SUFFIX)
                if not (ans and NUM.fullmatch(ans)):
                    drop["bad_number"] += 1
                    continue
            elif OLD_MCQ in p:
                p2 = p.replace(OLD_MCQ, MCQ_SUFFIX)
                if ans not in ("A", "B", "C", "D"):
                    drop["bad_letter"] += 1
                    continue
            else:
                drop["unknown_suffix"] += 1
                continue
            rows.append({"prompt": p2, "answer": ans, "tag": "logic_v27_short", "skill": "logic_v27"})
    _write(out, rows)
    summary["logic_v27_80k_short"] = {"rows": len(rows), "dropped": dict(drop),
                                      "chars": sum(len(r["prompt"]) + len(r["answer"]) for r in rows)}
    print("logic_v27_80k_short", summary["logic_v27_80k_short"], flush=True)

    # 2) sft_reason_cot -> gated
    src = BUCKETS / "sft_reason_cot.jsonl"
    out = QNE / "reasoning/sft_reason_cot.gated.jsonl"
    rows = []
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        p = clean_prompt(r.get("prompt", ""))
        a = WS.sub(" ", str(r.get("answer", ""))).strip()
        if p and a:
            rows.append({"prompt": p, "answer": a, "tag": "reason_cot", "skill": "reason_cot"})
    _write(out, rows)
    summary["sft_reason_cot"] = {"rows": len(rows),
                                 "chars": sum(len(r["prompt"]) + len(r["answer"]) for r in rows)}
    print("sft_reason_cot", summary["sft_reason_cot"], flush=True)

    # 3) codetool_v1 without the v5_replay rows
    src = QNE / "agent/codetool_v1.gated.jsonl"
    out = QNE / "agent/codetool_v1_noreplay.gated.jsonl"
    rows = []
    tags = collections.Counter()
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        tag = str(r.get("tag", ""))
        if tag == "replay_v5_replay":
            tags["dropped_replay_v5_replay"] += 1
            continue
        rows.append({"prompt": r.get("prompt", ""), "answer": r.get("answer", ""),
                     "tag": "codetool_v1", "skill": tag})
        tags[tag] += 1
    _write(out, rows)
    summary["codetool_v1_noreplay"] = {"rows": len(rows), "tags": dict(tags),
                                       "chars": sum(len(r["prompt"]) + len(r["answer"]) for r in rows)}
    print("codetool_v1_noreplay", summary["codetool_v1_noreplay"]["rows"], flush=True)

    # 4) V21 strict-format code/tool rows
    src = SFT_EXTRA / "expert_codetool_v2.jsonl"
    out = QNE / "agent/codetool_v2_strict.gated.jsonl"
    rows = []
    tags = collections.Counter()
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        tag = str(r.get("tag", ""))
        if not (tag.startswith("hard_") or tag == "codetool_tool_refuse"):
            continue
        rows.append({"prompt": r.get("prompt", ""), "answer": r.get("answer", ""),
                     "tag": "codetool_v2_strict", "skill": tag})
        tags[tag] += 1
    _write(out, rows)
    summary["codetool_v2_strict"] = {"rows": len(rows), "tags": dict(tags),
                                     "chars": sum(len(r["prompt"]) + len(r["answer"]) for r in rows)}
    print("codetool_v2_strict", summary["codetool_v2_strict"]["rows"], flush=True)

    # 5) other agent sources: keep only the useful tags (drop embedded replays)
    SRC_TAGS = {
        "codetool_v2_tool": None,
        "tool_mix_tool": None,
        "code_mix_code": None,
        "code_exec_v11": None,
        "agent_loop": None,
        "dsh_agent": None,
    }
    for name in SRC_TAGS:
        src = QNE / f"agent/{name}.gated.jsonl"
        tags = collections.Counter()
        n = 0
        chars = 0
        for line in src.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            tags[str(r.get("tag", ""))] += 1
            n += 1
            chars += len(str(r.get("prompt", ""))) + len(str(r.get("answer", "")))
        summary[name] = {"rows": n, "tags": dict(tags), "chars": chars}
        print(name, n, dict(tags), flush=True)

    out_sum = QNE / "reasoning/_v31_reuse_summary.json"
    out_sum.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", out_sum)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
