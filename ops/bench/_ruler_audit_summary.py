#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Summarise the 2027-01-02 610-v3 ruler audit.

Reads .cache/ruler_audit_20270102/v5_v3.json and strict_v3.json, computes:
  * v5 / judge_v5_strict totals per arm + Wilson 95% CI
  * clear echo false negatives (manual classification, keys listed below)
  * exact McNemar for key pairs
  * v3 vs v3en on the six replaced items for base and v28_replace
Writes docs/bench/610-v3-ruler-audit-20270102.json.
"""
from __future__ import annotations

import collections
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dist/judge_v5"))
sys.path.insert(0, str(ROOT / "ops/eval"))
from judge import judge_code, judge_item  # noqa: PLC0415
from _board610_score import load_bench  # noqa: PLC0415

# Keys where the rule marked "echo" although the answer is a correct full
# sentence (manually verified 2027-01-02).  Other echo keys are true echoes or
# genuinely wrong/truncated answers, except supp:3184 which is ambiguous.
ECHO_FALSE_KEYS = {"supp:2151", "supp:2156", "supp:3090", "supp:3187"}
# For supp:3090 several arms actually answer wrongly ("little is a comparative
# form of 'little'"), so their echo verdict is not a false negative; only
# answers containing the correct "less" count as false negatives.
def is_echo_false(e: dict) -> bool:
    if e["key"] not in ECHO_FALSE_KEYS:
        return False
    if e["key"] == "supp:3090":
        return "less" in e["answer"].lower()
    return True


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return round(100 * (centre - half), 2), round(100 * (centre + half), 2)


def mcnemar(a: dict[str, int], b: dict[str, int]) -> dict:
    keys = sorted(set(a) & set(b))
    b_ = sum(1 for k in keys if a[k] == 1 and b[k] == 0)
    c_ = sum(1 for k in keys if a[k] == 0 and b[k] == 1)
    n = b_ + c_
    if n == 0:
        p = 1.0
    else:
        tail = sum(math.comb(n, k) for k in range(0, min(b_, c_) + 1)) / (2 ** n)
        p = min(1.0, 2 * tail)
    return {"a_only": b_, "b_only": c_, "diff": b_ - c_, "p_two_sided_exact": round(p, 4)}


def main() -> int:
    v5 = json.loads((ROOT / ".cache/ruler_audit_20270102/v5_v3.json").read_text(encoding="utf-8"))
    st = json.loads((ROOT / ".cache/ruler_audit_20270102/strict_v3.json").read_text(encoding="utf-8"))
    arms = {}
    table = []
    for arm, a in v5["arms"].items():
        s = st["arms"][arm]
        echo_false = sum(1 for e in a["echo"] if is_echo_false(e))
        lo, hi = wilson(a["total"], a["n"])
        arm_out = {
            "v5_total": a["total"], "v5_ci95": [lo, hi],
            "strict_total": s["total"], "strict_minus_v5": s["total"] - a["total"],
            "echo_count": a["echo_count"], "echo_false_negatives": echo_false,
            "echo_corrected_total": a["total"] + echo_false,
            "v5_dims": a["dims"], "strict_dims": s["dims"],
            "items_v5": {k: v[0] for k, v in a["items"].items()},
            "items_strict": {k: v[0] for k, v in s["items"].items()},
        }
        arms[arm] = arm_out
        table.append((arm, a["total"], lo, hi, s["total"], s["total"] - a["total"],
                      a["echo_count"], echo_false, a["total"] + echo_false))
    table.sort(key=lambda x: -x[1])
    print(f"{'arm':26s} {'v5':>4s} {'95%CI':>13s} {'strict':>6s} {'d':>4s} {'echo':>4s} {'echoFN':>6s} {'v5+echo':>7s}")
    for t in table:
        print(f"{t[0]:26s} {t[1]:4d} {t[2]:5.1f}-{t[3]:5.1f} {t[4]:6d} {t[5]:+4d} {t[6]:4d} {t[7]:6d} {t[8]:7d}")

    pairs = {
        "v28_replace_vs_base": ("v38_soup_v28_replace", "base_sft102"),
        "v28_replace_vs_soup_all": ("v38_soup_v28_replace", "v37_soup_all"),
        "v28_replace_vs_v32": ("v38_soup_v28_replace", "v32_agent_code"),
        "ties6_vs_v28_replace": ("v38_ties6_v28", "v38_soup_v28_replace"),
        "soup_all_vs_base": ("v37_soup_all", "base_sft102"),
    }
    pair_out = {}
    for name, (x, y) in pairs.items():
        pair_out[name] = {
            "v5": mcnemar(arms[x]["items_v5"], arms[y]["items_v5"]),
            "strict": mcnemar(arms[x]["items_strict"], arms[y]["items_strict"]),
            "delta_v5": arms[x]["v5_total"] - arms[y]["v5_total"],
            "delta_strict": arms[x]["strict_total"] - arms[y]["strict_total"],
        }
        print(name, pair_out[name])

    # --- v3 vs v3en on the six replaced items (base and v28_replace) ---
    bench3 = load_bench(ROOT, "v3")
    benche = load_bench(ROOT, "v3en")
    repl = [json.loads(l) for l in (ROOT / "docs/bench/translation_en_replace6.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    repl_keys = [("supp", int(it["id"])) for it in repl]
    print("replaced keys:", repl_keys)
    for it in repl:
        print("  repl", it.get("id"), "| q:", it.get("q"), "| want:", it.get("want"))
    v3en_scores = {}
    for arm, fn in [("base_sft102", ".cache/v41_results/base_sft102_610v3en.jsonl"),
                    ("v38_soup_v28_replace", ".cache/v41_results/v38_soup_v28_replace_610v3en.jsonl")]:
        rows = [json.loads(l) for l in (ROOT / fn).open(encoding="utf-8") if l.strip()]
        ok = {}
        for r in rows:
            key = (r["suite"], int(r["qid"]))
            it = benche.get(key)
            if (r.get("dim") or it.get("dim")) == "code":
                v = judge_code(it, r["text"])
            else:
                v = judge_item(it, r["text"])
            ok[f"{r['suite']}:{r['qid']}"] = 1 if v.get("ok") else 0
        total = sum(ok.values())
        v3en_scores[arm] = {
            "total": total, "items": ok,
            "six_v3": {f"{s}:{i}": arms[arm]["items_v5"][f"{s}:{i}"] for s, i in repl_keys},
            "six_v3en": {f"{s}:{i}": ok[f"{s}:{i}"] for s, i in repl_keys},
        }
        print(arm, "v3en total", total, "six v3", v3en_scores[arm]["six_v3"], "six v3en", v3en_scores[arm]["six_v3en"])
        print("  v3en vs v3 McNemar:", mcnemar(v3en_scores[arm]["items"], arms[arm]["items_v5"]))
        print("  v3en min/max:", min(ok.values()), max(ok.values()))

    out = {
        "date": "2027-01-02",
        "board_v5": "610-v3 (judge v5.6+patch+key1123b)",
        "board_strict": "610-v3 (judge_v5_strict rule)",
        "arms": {k: {kk: vv for kk, vv in v.items() if kk not in ("items_v5", "items_strict")}
                 for k, v in arms.items()},
        "pairs": pair_out,
        "v3en_check": {"base": {"total": v3en_scores["base_sft102"]["total"],
                                "six_v3": v3en_scores["base_sft102"]["six_v3"],
                                "six_v3en": v3en_scores["base_sft102"]["six_v3en"]},
                       "v28_replace": {"total": v3en_scores["v38_soup_v28_replace"]["total"],
                                       "six_v3": v3en_scores["v38_soup_v28_replace"]["six_v3"],
                                       "six_v3en": v3en_scores["v38_soup_v28_replace"]["six_v3en"]}},
    }
    outp = ROOT / "docs/bench/610-v3-ruler-audit-20270102.json"
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
