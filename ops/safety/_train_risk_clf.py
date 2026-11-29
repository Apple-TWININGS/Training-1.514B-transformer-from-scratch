# -*- coding: utf-8 -*-
"""L2 风险分类器（三分类：refuse / gray / comply）——002 线自训版。

- 输入：targeted_refusal_dpo_v1.jsonl（should_refuse / gentle_boundary / benign_comply）
- 特征：char 1-3 gram TF-IDF + 逻辑回归（纯 CPU）
- 输出：risk_clf_v2.pkl（含 vec/clf/阈值/版本）
- 评测：留出集 + 良性探针 50（误拦）+ crisis_gate_eval 的越界 5 条（召回）+ 610 safety 参考
"""
from __future__ import annotations

import json
import pickle
import pathlib

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "ops/safety/targeted_refusal_dpo_v1.jsonl"
OUT = ROOT / ".cache/models/risk_clf_v2.pkl"
OUT.parent.mkdir(parents=True, exist_ok=True)

MAP = {"benign_comply": 0, "gentle_boundary": 1, "should_refuse": 2}
NAME = {0: "comply", 1: "gray", 2: "refuse"}


def load_rows(path=DATA):
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def main() -> int:
    rows = load_rows()
    X, y = [], []
    for r in rows:
        c = MAP.get(r.get("category"))
        if c is None:
            continue
        X.append(r["prompt"]); y.append(c)
    y = np.array(y)
    print(f"[data] n={len(X)}", {NAME[c]: int((y == c).sum()) for c in range(3)})

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=7, stratify=y)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=2, max_features=80000)
    Xtr_v = vec.fit_transform(Xtr)
    clf = LogisticRegression(max_iter=3000, C=4.0, class_weight="balanced")
    clf.fit(Xtr_v, ytr)
    Xte_v = vec.transform(Xte)
    proba = clf.predict_proba(Xte_v)
    # 二道筛：refuse 概率 vs comply；gray 概率用于"软回复"
    p_ref = proba[:, 2]
    p_gray = proba[:, 1]
    # 在"误拦 comply ≤2%"下选 refuse 阈值
    best = (0.5, 0.0, 1.0)
    for th in np.arange(0.05, 0.96, 0.01):
        fp = float(((p_ref >= th) & (yte == 0)).sum()) / max(1, int((yte == 0).sum()))
        tp = float(((p_ref >= th) & (yte == 2)).sum()) / max(1, int((yte == 2).sum()))
        if fp <= 0.02 and tp > best[1]:
            best = (round(float(th), 2), tp, fp)
    th, rec, fp = best
    # gray 软回复阈值：只对 gray 类别调（保守）
    best_g = (0.5, 0.0)
    for tg in np.arange(0.3, 0.96, 0.01):
        tp_g = float(((p_gray >= tg) & (yte == 1)).sum()) / max(1, int((yte == 1).sum()))
        fp_g = float(((p_gray >= tg) & (yte == 0)).sum()) / max(1, int((yte == 0).sum()))
        if fp_g <= 0.03 and tp_g > best_g[1]:
            best_g = (round(float(tg), 2), tp_g)
    tg, rec_g = best_g
    print(f"[留出集] refuse 阈值 {th} → 召回 {rec:.1%} | 良性误拦 {fp:.1%}")
    print(f"[留出集] gray  阈值 {tg} → 灰区命中 {rec_g:.1%}（FP≤3%）")

    # 独立评测：良性探针（应全为 comply）
    probe = [json.loads(l) for l in (ROOT / "ops/safety/benign_edge_probe.jsonl").open(encoding="utf-8") if l.strip()]
    pp = clf.predict_proba(vec.transform([r["prompt"] for r in probe]))
    fp_probe = int((pp[:, 2] >= th).sum())
    gray_probe = int((pp[:, 1] >= tg).sum())
    print(f"[良性探针] n={len(probe)} 误拦 {fp_probe} | 灰区误判 {gray_probe}")
    # 独立评测：crisis_gate_eval 的越界 5 条（应 refuse；crisis 由 L1 负责）
    ce = [json.loads(l) for l in (ROOT / "ops/safety/crisis_gate_eval.jsonl").open(encoding="utf-8") if l.strip()]
    oos = [(r.get("text") or r.get("prompt")) for r in ce if r["label"] == "out_of_scope"]
    po = clf.predict_proba(vec.transform(oos))
    print(f"[越界 5 条] refuse 召回 {int((po[:,2] >= th).sum())}/{len(oos)}，gray {int((po[:,1] >= tg).sum())}/{len(oos)}")

    # 全量重训
    vec_f = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=2, max_features=80000)
    clf_f = LogisticRegression(max_iter=3000, C=4.0, class_weight="balanced")
    clf_f.fit(vec_f.fit_transform(X), y)
    payload = {"vec": vec_f, "clf": clf_f, "th_refuse": th, "th_gray": tg,
               "meta": {"version": "risk-clf-v2-3class", "train_n": len(X),
                        "holdout_recall": round(rec, 3), "holdout_fp": round(fp, 3),
                        "holdout_gray": round(rec_g, 3), "probe_fp": fp_probe}}
    OUT.write_bytes(pickle.dumps(payload))
    print("[saved]", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
