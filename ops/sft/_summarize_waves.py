#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""3 波后汇总：d1..d6 的 chat37 / letters30 / 610(严格+小分) / en150。"""
import json, pathlib

EV = pathlib.Path("/root/autodl-tmp/eval")
rows = []
for name in ["d1","d2","d3","d4","d5","d6","d7","d8"]:
    r = {"arm": name}
    p = EV/f"chat37_{name}.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        recs = d.get("records") or []
        r["n_chat"] = len(recs)
    p = EV/f"letter30_{name}.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        r["letter_ok"] = d.get("ok"); r["letter_n"] = d.get("n")
    p = EV/f"en150_{name}.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        r["en150"] = (d.get("total") or {}).get("ok"); r["en150_n"] = (d.get("total") or {}).get("n")
    p = EV/"board"/f"sft_{name}_610_score.json"
    if p.exists():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            r["610_strict"] = d.get("total"); r["610_partial"] = d.get("partial_total")
        except Exception: pass
    rows.append(r)
print(f"{'arm':4s} {'letters':>9s} {'en150':>7s} {'610严':>6s} {'610小分':>8s}")
for r in rows:
    ls = f"{r.get('letter_ok','?')}/{r.get('letter_n','?')}"
    es = f"{r.get('en150','?')}/{r.get('en150_n','?')}"
    print(f"{r['arm']:4s} {ls:>9s} {es:>7s} {str(r.get('610_strict','?')):>6s} {str(r.get('610_partial','?')):>8s}")
pathlib.Path(EV/"summary_matrix.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
print("\nsaved", EV/"summary_matrix.json")
