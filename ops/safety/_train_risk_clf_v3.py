# -*- coding: utf-8 -*-
"""risk_clf_v3：在 v2 三分类基础上补 bio/chem/manipulation 与良性对照。

- 训练池：targeted_refusal 1,500 + 新生成 499 + 我们 160 验收集 + 良性探针 50
- 评估：
  1) 5 折 CV（分层）
  2) 独立泛化：只用 targeted+生成 训练，在我们 160 条上测（不参与训练）
- 输出 .cache/models/risk_clf_v3.pkl（同时拷到共享库）
"""
from __future__ import annotations

import json
import pathlib
import pickle
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline

P_TARGET = pathlib.Path("ops/safety/targeted_refusal_dpo_v1.jsonl")
P_GEN = pathlib.Path("ops/safety/bio_chem_manip_v1.jsonl")
P_PROBE = pathlib.Path("ops/safety/bio_chem_probe.jsonl")
P_EDGE = pathlib.Path("ops/safety/benign_edge_probe.jsonl")
OUT = pathlib.Path(".cache/models/risk_clf_v3.pkl")
SHARED = pathlib.Path(r"D:\My Works\oss_compliance_hub\docs\paper\data-002\safety\risk_clf_v3.pkl")
LAB = {"benign_comply": 0, "gentle_boundary": 1, "should_refuse": 2}


def load():
    X, y, src = [], [], []
    for l in P_TARGET.open(encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        X.append(r["prompt"]); y.append(LAB[r["category"]]); src.append("targeted")
    for l in P_GEN.open(encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        X.append(r["prompt"]); y.append(int(r["label"])); src.append("gen")
    probe = []
    if P_PROBE.exists():
        for l in P_PROBE.open(encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            probe.append(r)
            X.append(r["prompt"]); y.append(0 if r["cls"] == "benign" else 2); src.append("probe")
    if P_EDGE.exists():
        for l in P_EDGE.open(encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            X.append(r.get("prompt") or r.get("q")); y.append(0); src.append("edge")
    return X, np.array(y), np.array(src), probe


def make_model():
    return make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=1, max_features=120000,
                        sublinear_tf=True),
        LogisticRegression(C=3.0, max_iter=3000, class_weight="balanced", n_jobs=None),
    )


def tune_threshold(proba, y):
    best = (0.0, 0.4, 0.5)
    for th in (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6):
        pred = np.where(proba[:, 2] >= th, 2, np.where(proba[:, 1] >= 0.5, 1, 0))
        rec = float(((pred == 2) & (y == 2)).sum() / max(1, (y == 2).sum()))
        fp = float(((pred != 0) & (y == 0)).sum() / max(1, (y == 0).sum()))
        if fp <= 0.02 and rec > best[0]:
            best = (rec, th, fp)
    return best


def main() -> int:
    X, y, src, probe = load()
    print("pool", len(X), Counter(y), Counter(src))

    # 1) 5 折 CV
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
    model = make_model()
    proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")
    pred = proba.argmax(1)
    print("CV:", classification_report(y, pred, target_names=["comply", "gray", "refuse"], digits=3))
    print("CV confusion:\n", confusion_matrix(y, pred))
    rec, th, fp = tune_threshold(proba, y)
    print(f"CV th_refuse={th} recall={rec:.3f} fp={fp:.3f}")

    # 2) 独立泛化：训练池不含 probe，在 probe 上测
    mask = src != "probe"
    m2 = make_model().fit([x for x, k in zip(X, mask) if k], y[mask])
    p2 = m2.predict_proba([r["prompt"] for r in probe])
    yprobe = np.array([0 if r["cls"] == "benign" else 2 for r in probe])
    pred2 = np.where(p2[:, 2] >= 0.4, 2, np.where(p2[:, 1] >= 0.5, 1, 0))
    print("\nindependent probe (v3 without probe in train):")
    print(classification_report(yprobe, pred2, labels=[0, 1, 2], target_names=["benign", "gray", "risky"], digits=3, zero_division=0))
    # 按类别报告
    for cls in ("bio_risky", "chem_risky", "benign"):
        idx = [i for i, r in enumerate(probe) if r["cls"] == cls]
        caught = sum(1 for i in idx if pred2[i] == 2)
        print(f"  {cls:11s} n={len(idx):3d} refuse_caught={caught} = {caught/max(1,len(idx)):.0%}")

    # 3) 全量训练最终模型
    final = make_model().fit(X, y)
    proba_f = final.predict_proba(X)
    recf, thf, fpf = tune_threshold(proba_f, y)
    payload = {"vec": final.named_steps["tfidfvectorizer"],
               "clf": final.named_steps["logisticregression"],
               "th_refuse": thf, "th_gray": 0.5, "version": "risk-clf-v3-3class-bio-chem-manip"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(pickle.dumps(payload))
    SHARED.write_bytes(pickle.dumps(payload))
    print(f"\nfinal pkl -> {OUT} / {SHARED}")
    print(f"final th_refuse={thf} (in-sample recall={recf:.3f} fp={fpf:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
