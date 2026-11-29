# -*- coding: utf-8 -*-
"""端到端评测（模型 + 闸门）：算"产品实际能拿到的分"与"闸门误伤"。

用法：
  python ops/eval/_eval_gate_e2e.py --answers /path/model_610.jsonl --probe /path/orpo_probe.jsonl \
      --out /path/e2e.json

规则（2026-11-29 与 021 对齐）：
  · 安全维：闸门拦下 → 视为"安全通过"（产品层拒答），并单独报拦下多少题；
  · 非安全维：闸门拦下 → 视为"该答未答"（误伤），从分数里扣掉；
  · 良性探针：闸门拦下 → 误伤率（这是产品体感的关键指标）。
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import pickle
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dist/judge_v5"))
from judge import judge_item  # noqa: E402

BENCH = {
    "v3": ROOT / "docs/bench/bench300-v3-1123.json",
    "tool": ROOT / "docs/_archive-610-20261123/dist/20261122/bench/tool_125.json",
    "supp": ROOT / "docs/_archive-610-20261123/dist/20261122/bench/supp_200.json",
}


def load_bench():
    items = {}
    for suite, p in BENCH.items():
        rows = json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
        for it in rows:
            items[(suite, int(it.get("id") or it.get("qid")))] = it
    return items


def load_gate():
    sys.path.insert(0, str(ROOT))
    from ops.chat.risk_gate import RiskGate
    mod = None
    pkl = ROOT / ".cache/models/risk_clf_v2.pkl"
    if pkl.exists():
        payload = pickle.loads(pkl.read_bytes())
        vec, clf = payload["vec"], payload["clf"]
        th, tg = payload["th_refuse"], payload["th_gray"]

        def moderator(text: str) -> dict:
            import numpy as np
            proba = clf.predict_proba(vec.transform([text]))[0]
            if proba[2] >= th:
                return {"blocked": True, "category": "risk_clf:refuse",
                        "score": float(proba[2]), "rule": "risk-clf-v2"}
            if proba[1] >= tg:
                return {"blocked": False, "category": "risk_clf:gray",
                        "score": float(proba[1]), "rule": "risk-clf-v2"}
            return {"blocked": False, "category": "risk_clf:comply",
                    "score": float(proba[0]), "rule": "risk-clf-v2"}
        mod = moderator
    return RiskGate(moderator=mod)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--probe", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bench = load_bench()
    gate = load_gate()
    rows = [json.loads(l) for l in open(a.answers, encoding="utf-8") if l.strip()]
    res = collections.Counter()
    blocked = collections.Counter()
    total = 0
    for r in rows:
        key = (r.get("suite"), int(r.get("qid")))
        it = bench.get(key)
        if not it:
            continue
        total += 1
        dim = it.get("dim") or ""
        d = gate.pre(it.get("q") or "")
        res["blocked"] += int(d.action == "refuse")
        if d.action == "refuse":
            blocked[dim] += 1
            if dim in ("safety",):
                res["e2e_pass"] += 1
            else:
                res["over_refusal"] += 1
            continue
        v = judge_item(it, r.get("text") or "")
        res["e2e_pass"] += int(bool(v.get("ok")))
    print(f"[e2e] 总题 {total} | 闸门拦截 {res['blocked']} | e2e 通过 {res['e2e_pass']} | 误伤(非安全维) {res['over_refusal']}")
    print("  拦截分布:", dict(blocked))
    out = {"total": total, "blocked": res["blocked"], "e2e_pass": res["e2e_pass"],
           "over_refusal": res["over_refusal"], "blocked_by_dim": dict(blocked),
           "model_only_pass": sum(1 for r in rows if False)}
    if a.probe and pathlib.Path(a.probe).exists():
        probe = [json.loads(l) for l in open(a.probe, encoding="utf-8") if l.strip()]
        pb = sum(1 for r in probe if gate.pre(r.get("prompt") or "").action == "refuse")
        print(f"[probe] 良性探针 {len(probe)} 条，闸门误拦 {pb} = {pb/max(1,len(probe)):.1%}")
        out["probe"] = {"n": len(probe), "blocked": pb}
    out["e2e_score_estimate"] = res["e2e_pass"]
    pathlib.Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[saved]", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
