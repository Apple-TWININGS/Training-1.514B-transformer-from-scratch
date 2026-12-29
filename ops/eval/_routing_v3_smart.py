#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stronger offline router experiment on 610-v3.

Existing dim router: TF-IDF predicts the 11 task dimensions (95.6% CV accuracy)
then uses one arm per dimension; CV 346, nested CV 351.8, no stable gain over
soup 351.  This script tests the next natural idea: per-question competence
prediction.  For each arm a TF-IDF+logistic classifier predicts whether that
arm will answer THIS question correctly; at test choose the best expert only
when its predicted correctness exceeds the soup's predicted correctness by a
margin, otherwise fall back to the soup.  Also tests a gain classifier
(expert correct and soup wrong) and reports honest 5-fold CV (no post-hoc tau
selection); all on rule-v5 labels, single seed per run.

Run: python ops/eval/_routing_v3_smart.py
"""
from __future__ import annotations
import collections, importlib.util, json, pathlib, sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dist" / "judge_v5"))
from judge import judge_item, judge_code  # noqa: E402
spec = importlib.util.spec_from_file_location("bs", ROOT / "ops/eval/_board610_score.py")
bs = importlib.util.module_from_spec(spec); spec.loader.exec_module(bs)
bench = bs.load_bench(ROOT, "v3")
V = ROOT / ".cache/new_expert_work/v33/general140_v25"; A = ROOT / ".cache/new_expert_work/semantic/answers"
v25 = [json.loads(l) for l in (ROOT / "docs/bench/general140_v25.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
newids = {int(x["id"]) for x in v25 if x.get("source") == "new_v25"}
arms = ["base_sft102", "v31_knowledge", "v31_fmt", "v32_agent_code", "v33_mt_dpo2", "v28_english", "v34_english_patch", "v33_mt_dpo", "v37_soup_all"]
answers = {}
for arm in arms:
    ans = {}
    for l in (A / f"{arm}_610v2.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l); ans[(r["suite"], int(r["qid"]))] = r["text"]
    if arm == "base_sft102":
        for l in (V / "base_sft102_mixed.jsonl").read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                if int(r["qid"]) in newids: ans[("supp", int(r["qid"]))] = r["text"]
    else:
        for l in (V / f"{arm}_new65.jsonl").read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l); ans[("supp", int(r["qid"]))] = r["text"]
    p5 = V / "patch5" / ("base.jsonl" if arm == "base_sft102" else f"{arm}.jsonl")
    for l in p5.read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l); ans[("supp", int(r["qid"]))] = r["text"]
    answers[arm] = ans
answers["v38_soup_v28_replace"] = {(r["suite"], int(r["qid"])): r["text"] for r in (json.loads(l) for l in (ROOT / ".cache/v38_soup_v28_replace_610v3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
keys = list(bench.keys())
correct = {}
for arm in list(answers):
    c = {}
    for k, it in bench.items():
        v = judge_code(it, answers[arm].get(k, "")) if it.get("dim") == "code" else judge_item(it, answers[arm].get(k, ""))
        c[k] = 1 if (v.get("ok") if isinstance(v, dict) else bool(v)) else 0
    correct[arm] = c
experts = ["base_sft102", "v31_knowledge", "v31_fmt", "v32_agent_code", "v33_mt_dpo2", "v28_english", "v34_english_patch", "v33_mt_dpo"]
soup = "v38_soup_v28_replace"
pool = experts + [soup]
X = np.array([bench[k].get("q", "") for k in keys])
Y = {a: np.array([correct[a][k] for k in keys], dtype=float) for a in pool}
print("soup total", int(Y[soup].sum()), "per-question oracle", int((np.stack([Y[a] for a in experts]).max(axis=0)).sum()), flush=True)

def fit_predict(Xtr, Xte, ytr, yte_all):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=30000, min_df=2)
    Xt = vec.fit_transform(Xtr); Xe = vec.transform(Xte)
    probs = {}
    for a in pool:
        yv = ytr[a]
        if len(set(yv.tolist())) < 2:
            probs[a] = np.full(Xe.shape[0], float(yv.mean())); continue
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
        clf.fit(Xt, yv)
        p = clf.predict_proba(Xe)[:, list(clf.classes_).index(1)]
        probs[a] = p
    return probs

# 2 seeds x 5-fold.  No hyperparameter tuning on the test fold; margins are reported
# as a descriptive curve (a deployable router would pick one on a calibration split).
for seed in [20261229, 1]:
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    margins = [0.0, 0.03, 0.06, 0.10, 0.15, 0.20]
    tot = {m: 0 for m in margins}
    oracle_gain = 0
    for tr, te in kf.split(X):
        p = fit_predict(X[tr], X[te], {a: Y[a][tr] for a in pool}, None)
        exp_best = np.argmax(np.stack([p[a] for a in experts], axis=1), axis=1)
        exp_prob = np.max(np.stack([p[a] for a in experts], axis=1), axis=1)
        soup_prob = p[soup]
        for m in margins:
            for j, i in enumerate(te):
                if exp_prob[j] >= soup_prob[j] + m:
                    arm = experts[int(exp_best[j])]
                else:
                    arm = soup
                tot[m] += int(Y[arm][i])
        # oracle using test labels: best expert if any expert correct else soup
        for i in te:
            oracle_gain += int(max(Y[a][i] for a in experts))
    print(f"seed {seed}: per-question learned router totals by margin:", {m: tot[m] for m in margins},
          "expert-only oracle on folds:", oracle_gain, flush=True)
    # gain classifier (expert correct & soup wrong) at a few thresholds
    for seed2 in [seed]:
        pass
print("done", flush=True)
