#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Offline MoE-routing check on 610-v3: dim-oracle, per-question oracle, rule router, CV task router."""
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
v25ids = {int(x["id"]) for x in v25}; newids = {int(x["id"]) for x in v25 if x.get("source") == "new_v25"}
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
# ties5 constructed; v28_replace direct
ans = {}
for l in (A / "v37_ties5_610v2.jsonl").read_text(encoding="utf-8").splitlines():
    if l.strip(): r = json.loads(l); ans[(r["suite"], int(r["qid"]))] = r["text"]
for l in (V / "v37_ties5_new65.jsonl").read_text(encoding="utf-8").splitlines():
    if l.strip(): r = json.loads(l); ans[("supp", int(r["qid"]))] = r["text"]
for l in (V / "patch5" / "v37_ties5.jsonl").read_text(encoding="utf-8").splitlines():
    if l.strip(): r = json.loads(l); ans[("supp", int(r["qid"]))] = r["text"]
answers["v37_ties5"] = ans
answers["v38_soup_v28_replace"] = {(r["suite"], int(r["qid"])): r["text"] for r in (json.loads(l) for l in (ROOT / ".cache/v38_soup_v28_replace_610v3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
keys = list(bench.keys())
correct = {}
for arm in list(answers):
    c = {}
    for k, it in bench.items():
        v = judge_code(it, answers[arm].get(k, "")) if it.get("dim") == "code" else judge_item(it, answers[arm].get(k, ""))
        c[k] = 1 if v.get("ok") else 0
    correct[arm] = c
experts = ["base_sft102", "v31_knowledge", "v31_fmt", "v32_agent_code", "v33_mt_dpo2", "v28_english", "v34_english_patch", "v33_mt_dpo"]
pools = {"experts_only": experts, "experts_plus_soups": experts + ["v37_soup_all", "v37_ties5", "v38_soup_v28_replace"]}
X = np.array([bench[k].get("q", "") for k in keys])
y = np.array([bench[k].get("dim") for k in keys])
for name, pool in pools.items():
    cons = {a: sum(correct[a][k] for k in keys) for a in pool}
    dim_pick = {}
    for d in sorted(set(y)):
        kk = [k for k in keys if bench[k].get("dim") == d]
        best = max(pool, key=lambda a: sum(correct[a][k] for k in kk))
        dim_pick[d] = best
    dim_oracle = sum(sum(correct[dim_pick[bench[k].get("dim")]][k] for k in keys if bench[k].get("dim") == d) for d in dim_pick)
    pq = sum(1 for k in keys if any(correct[a][k] for a in pool))
    kf = KFold(n_splits=5, shuffle=True, random_state=20261229)
    fold_tot = []; fold_acc = []
    fold_info = []
    for tr, te in kf.split(X):
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=30000, min_df=2)
        Xtr = vec.fit_transform(X[tr]); Xte = vec.transform(X[te])
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
        clf.fit(Xtr, y[tr]); pred = clf.predict(Xte)
        # choose expert per predicted dim using train labels only
        pick = {}
        for d in sorted(set(y[tr])):
            kk = [keys[i] for i in tr if bench[keys[i]].get("dim") == d]
            pick[d] = max(pool, key=lambda a: sum(correct[a][k] for k in kk))
        tot = sum(correct[pick[d]][keys[i]] for i, d in zip(te, pred))
        fold_tot.append(int(tot)); fold_acc.append(float((pred == y[te]).mean()))
        fold_info.append((te, pred, clf.predict_proba(Xte).max(axis=1), pick))
    print(name, "pool", pool)
    print("  totals", {a: cons[a] for a in pool})
    print("  dim_oracle", dim_oracle, "dim_picks", dim_pick)
    print("  per_question_oracle", pq)
    print("  CV dim-router folds", fold_tot, "total", sum(fold_tot), "dim_acc", round(float(np.mean(fold_acc)), 3))
    if name == "experts_plus_soups":
        for tau in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]:
            total = 0
            for te, pred, maxp, pick in fold_info:
                for i, d, p in zip(te, pred, maxp):
                    arm = pick[d] if p >= tau else "v38_soup_v28_replace"
                    total += correct[arm][keys[i]]
            print("  fallback tau", tau, "total", total)
        # Nested CV: choose tau on inner folds only; outer test is untouched by selection.
        tau_grid = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]
        def _fit_predict(tr_idx, te_idx):
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=30000, min_df=2)
            Xtr = vec.fit_transform(X[tr_idx]); Xte = vec.transform(X[te_idx])
            clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
            clf.fit(Xtr, y[tr_idx])
            pred = clf.predict(Xte); proba = clf.predict_proba(Xte)
            dclasses = list(clf.classes_)
            pick = {}
            for d in sorted(set(y[tr_idx])):
                kk = [keys[i] for i in tr_idx if bench[keys[i]].get("dim") == d]
                pick[d] = max(pool, key=lambda a: sum(correct[a][k] for k in kk))
            return pred, proba.max(axis=1), pick
        nested_tot = []; nested_tau = []
        for seed in [20261229, 1, 2, 3, 4]:
            kf = KFold(n_splits=5, shuffle=True, random_state=seed)
            folds = []
            for tr, te in kf.split(X):
                # inner CV to pick tau
                ikf = KFold(n_splits=5, shuffle=True, random_state=seed + 100)
                inner = {t: 0 for t in tau_grid}
                for itr, ite in ikf.split(tr):
                    ipred, iprob, ipick = _fit_predict(tr[itr], tr[ite])
                    for j, d, p in zip(tr[ite], ipred, iprob):
                        for t in tau_grid:
                            arm = ipick[d] if p >= t else "v38_soup_v28_replace"
                            inner[t] += correct[arm][keys[j]]
                tau = max(tau_grid, key=lambda t: inner[t])
                folds.append((tr, te, tau))
            tot = 0
            seed_taus = []
            for tr, te, tau in folds:
                seed_taus.append(tau)
                pred, prob, pick = _fit_predict(tr, te)
                for i, d, p in zip(te, pred, prob):
                    arm = pick[d] if p >= tau else "v38_soup_v28_replace"
                    tot += correct[arm][keys[i]]
            nested_tot.append(int(tot)); nested_tau.append(seed_taus)
        print("  nested-CV totals", nested_tot, "mean", round(float(np.mean(nested_tot)), 1),
              "taus", nested_tau)
