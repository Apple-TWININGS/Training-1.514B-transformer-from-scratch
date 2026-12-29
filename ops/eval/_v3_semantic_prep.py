#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build final 610-v3 answer files for semantic judging + per-item rule-v5 status.

Outputs:
  .cache/new_expert_work/semantic/answers_v3/{arm}_610v3.jsonl   (suite,qid,dim,q,text)
  .cache/new_expert_work/semantic/rule_v3/{arm}.json             (rule ok per item + total)

The v3 board is 470 core (v3 285 + tool 125 + supp 60) + general140_v25 140.
V37/V31-V34 arms are assembled from their 610-v2 answer sheets + new65 + patch5.
V38 arms are read from their direct 610-v3 answer files, then patch5 overrides the
five re-screened v25 items (v38_soup_v28_replace was run after the patch).
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dist" / "judge_v5"))
from judge import judge_code, judge_item  # noqa: E402

spec = importlib.util.spec_from_file_location("bs", ROOT / "ops/eval/_board610_score.py")
bs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bs)
bench = bs.load_bench(ROOT, "v3")
v25_items = [json.loads(l) for l in (ROOT / "docs/bench/general140_v25.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
newids = {int(x["id"]) for x in v25_items if x.get("source") == "new_v25"}

V = ROOT / ".cache/new_expert_work/v33/general140_v25"
A = ROOT / ".cache/new_expert_work/semantic/answers"
OUT = ROOT / ".cache/new_expert_work/semantic/answers_v3"
RULE = ROOT / ".cache/new_expert_work/semantic/rule_v3"

EXPECTED = {
    "base_sft102": 333, "v31_knowledge": 325, "v31_fmt": 330,
    "v32_agent_code": 337, "v33_mt_dpo2": 322, "v28_english": 322,
    "v34_english_patch": 309, "v37_soup_all": 350, "v37_soup_core": 339,
    "v37_ties5": 337, "v38_soup_v32_20_v28": 350, "v38_soup_knowfmt": 345,
    "v38_ties6_v28": 340, "v38_soup_v28_replace": 351,
}

# assembled from v2 + new65 + patch5
ASSEMBLED = ["base_sft102", "v31_knowledge", "v31_fmt", "v32_agent_code",
             "v33_mt_dpo2", "v28_english", "v34_english_patch",
             "v37_soup_all", "v37_soup_core", "v37_ties5"]
# direct 610-v3 answer files (+ patch5 except v28_replace)
DIRECT = {
    "v38_soup_v32_20_v28": V / "v38_soup_v32_20_v28_610v3.jsonl",
    "v38_soup_knowfmt": V / "v38_soup_knowfmt_610v3.jsonl",
    "v38_ties6_v28": V / "v38_ties6_v28_610v3.jsonl",
    "v38_soup_v28_replace": ROOT / ".cache/v38_soup_v28_replace_610v3.jsonl",
}
PATCH_NEEDED = {"base_sft102", "v31_knowledge", "v31_fmt", "v32_agent_code", "v33_mt_dpo2",
                "v28_english", "v34_english_patch", "v37_soup_all",
                "v37_soup_core", "v37_ties5", "v38_soup_v32_20_v28",
                "v38_soup_knowfmt", "v38_ties6_v28"}


def load_jsonl(p: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def build_assembled(arm: str) -> dict:
    ans = {}
    for r in load_jsonl(A / f"{arm}_610v2.jsonl"):
        ans[(str(r["suite"]), int(r["qid"]))] = r
    newpath = V / ("base_sft102_mixed.jsonl" if arm == "base_sft102" else f"{arm}_new65.jsonl")
    for r in load_jsonl(newpath):
        # base_sft102_mixed.jsonl has all 140 v25 rows; keep the 75 retained items
        # from the v2 sheet and take only the 65 new items from this file.
        if arm == "base_sft102" and int(r["qid"]) not in newids:
            continue
        old = ans.get(("supp", int(r["qid"])), {})
        ans[("supp", int(r["qid"]))] = {
            "suite": "supp", "qid": int(r["qid"]), "dim": r.get("dim", old.get("dim", "")),
            "q": r.get("q", old.get("q", "")), "text": r["text"],
        }
    if arm in PATCH_NEEDED:
        p5 = V / "patch5" / ("base.jsonl" if arm == "base_sft102" else f"{arm}.jsonl")
        for r in load_jsonl(p5):
            old = ans.get(("supp", int(r["qid"])), {})
            ans[("supp", int(r["qid"]))] = {
                "suite": "supp", "qid": int(r["qid"]), "dim": r.get("dim", old.get("dim", "")),
                "q": r.get("q", old.get("q", "")), "text": r["text"],
            }
    return ans


def build_direct(arm: str) -> dict:
    ans = {}
    for r in load_jsonl(DIRECT[arm]):
        ans[(str(r["suite"]), int(r["qid"]))] = {
            "suite": str(r["suite"]), "qid": int(r["qid"]),
            "dim": r.get("dim", ""), "q": r.get("q", ""), "text": r["text"],
        }
    if arm in PATCH_NEEDED:
        for r in load_jsonl(V / "patch5" / f"{arm}.jsonl"):
            old = ans.get(("supp", int(r["qid"])), {})
            ans[("supp", int(r["qid"]))] = {
                "suite": "supp", "qid": int(r["qid"]), "dim": r.get("dim", old.get("dim", "")),
                "q": r.get("q", old.get("q", "")), "text": r["text"],
            }
    return ans


def rule_status(ans: dict) -> tuple[dict, int]:
    per = {}
    for key, it in bench.items():
        r = ans.get(key)
        if r is None:
            per[f"{key[0]}:{key[1]}"] = 0
            continue
        v = judge_code(it, r["text"]) if it.get("dim") == "code" else judge_item(it, r["text"])
        per[f"{key[0]}:{key[1]}"] = 1 if v.get("ok") else 0
    return per, sum(per.values())


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    RULE.mkdir(parents=True, exist_ok=True)
    summary = {}
    for arm in ASSEMBLED + list(DIRECT):
        ans = build_assembled(arm) if arm in ASSEMBLED else build_direct(arm)
        rows = [ans[k] for k in sorted(bench, key=lambda x: (x[0], x[1])) if k in ans]
        missing = [k for k in bench if k not in ans]
        out = OUT / f"{arm}_610v3.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({k: r.get(k, "") for k in ("suite", "qid", "dim", "q", "text")},
                                   ensure_ascii=False) + "\n")
        per, total = rule_status(ans)
        (RULE / f"{arm}.json").write_text(json.dumps({"name": arm, "n": len(bench), "rule": total,
                                                      "expected": EXPECTED.get(arm), "items": per},
                                                     ensure_ascii=False, indent=1), encoding="utf-8")
        summary[arm] = {"rows": len(rows), "missing": len(missing), "rule": total,
                        "expected": EXPECTED.get(arm), "ok": total == EXPECTED.get(arm) and not missing}
        print(f"{arm:26s} rows={len(rows):3d} missing={len(missing):2d} rule={total:3d} "
              f"expected={EXPECTED.get(arm)} {'OK' if summary[arm]['ok'] else 'CHECK'}", flush=True)
    (ROOT / ".cache/new_expert_work/semantic/rule_v3_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("written", len(summary), "arms to", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
