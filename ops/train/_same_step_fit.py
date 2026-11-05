# -*- coding: utf-8 -*-
"""同一步折算 v2：补标准误 / 置信区间，并修正敏感性检验（按"访问次数"而非"日志点数"）。

模型：loss(step, profile) ≈ a_profile + b·log(step)
  a_profile = 扣掉时间趋势后这个 profile 有多难
  b         = 时间趋势（负 = 越训越好）
"""
import json
import pathlib

import numpy as np

REPLAY = pathlib.Path("/root/_replay_map.json")
LOGJ = pathlib.Path("/root/autodl-tmp/ckpt_31b_v2/log.jsonl")
WARM, REF = 2000, 12000.0

blob = json.loads(REPLAY.read_text(encoding="utf-8"))
per_step = blob["per_step"]
step2prof = {s: p for s, p, _ in per_step}

#: 访问次数（profile 连续段）
visits, last, cnt = {}, object(), {}
for s, p, _ in per_step:
    if p != last:
        cnt[p] = cnt.get(p, 0) + 1
        last = p
visits = cnt

rows = []
for line in LOGJ.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    r = json.loads(line)
    st, ls = int(r["step"]), float(r["loss"])
    if st >= WARM and st in step2prof:
        rows.append((st, ls, step2prof[st]))

profs = sorted({p for _, _, p in rows})


def fit(data, prof_list, ref=REF):
    X = np.zeros((len(data), len(prof_list) + 1))
    y = np.zeros(len(data))
    for i, (st, ls, p) in enumerate(data):
        X[i, prof_list.index(p)] = 1.0
        X[i, -1] = np.log(st / ref)
        y[i] = ls
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    sigma2 = float(resid @ resid) / max(1, n - k)
    cov = sigma2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
    return beta, se, cov, r2, float(np.sqrt(sigma2)), resid


beta, se, cov, r2, sd, resid = fit(rows, profs)
print("=== 主拟合（全部 %d 点 / %d profile）===" % (len(rows), len(profs)))
print("R² = %.4f · 残差标准差 = %.3f · 时间斜率 b = %+.4f ± %.4f" % (r2, sd, beta[-1], se[-1]))

print("\n=== 折算到 step=%d（同一步比较，括号内 ±1σ）===" % int(REF))
print("  %-18s %8s %8s %6s  %s" % ("profile", "折算loss", "±1σ", "点数", "访问次数"))
for p in profs:
    j = profs.index(p)
    n = sum(1 for _, _, q in rows if q == p)
    print("  %-18s %8.3f %8.3f %6d  %d" % (p, beta[j], se[j], n, visits.get(p, 0)))

i_sc, i_dl = profs.index("code_sc"), profs.index("dl_code")
gap = beta[i_dl] - beta[i_sc]
gap_se = float(np.sqrt(cov[i_dl, i_dl] + cov[i_sc, i_sc] - 2 * cov[i_dl, i_sc]))
print("\n=== code_sc vs dl_code：同步折算后 ===")
print("  code_sc %.3f ± %.3f   dl_code %.3f ± %.3f"
      % (beta[i_sc], se[i_sc], beta[i_dl], se[i_dl]))
print("  同步后差 = %+.3f nat  · 1σ = %.3f  · 95%% CI = [%+.3f, %+.3f]"
      % (gap, gap_se, gap - 1.96 * gap_se, gap + 1.96 * gap_se))
print("  原始口径差 = %+.3f nat（1.438 − 1.998）" % (1.438 - 1.998))
print("  ⇒ 时间趋势可解释 %+.3f nat（占原始差的 %.0f%%）"
      % ((gap) - (1.438 - 1.998), 100 * (1 - abs(gap) / abs(1.438 - 1.998))))
print("  ⇒ 同步后 %s 与 0 区分%s（95%% CI %s 0）"
      % ("**不能**", "" if (gap - 1.96 * gap_se) * (gap + 1.96 * gap_se) > 0 else "**能**",
         "不含" if (gap - 1.96 * gap_se) * (gap + 1.96 * gap_se) > 0 else "含"))

#: 敏感性：只用「访问 ≥2 次」的 profile
rep = [p for p in profs if visits.get(p, 0) >= 2]
sub = [r for r in rows if r[2] in rep]
if rep:
    b2, se2, _, r2b, sdb, _ = fit(sub, rep)
    print("\n=== 敏感性：只用访问 ≥2 次的 profile ===")
    print("  %s → %d 点 / %d profile" % (rep, len(sub), len(rep)))
    print("  时间斜率 b = %+.4f ± %.4f（全样本 %+.4f）· R² = %.4f"
          % (b2[-1], se2[-1], beta[-1], r2b))
    print("  → %s" % ("同号且量级一致，趋势估计稳定"
                      if np.sign(b2[-1]) == np.sign(beta[-1])
                      and abs(b2[-1] - beta[-1]) < 0.3 * abs(beta[-1])
                      else "异号或量级不一致，趋势估计不稳定"))
else:
    print("\n[warn] 没有访问 ≥2 次的 profile")

print("\n=== 残差检查 ===")
for p in profs:
    ii = [i for i, (_, _, q) in enumerate(rows) if q == p]
    print("  %-18s 残差均值 %+.3f · 标准差 %.3f" % (p, float(resid[ii].mean()), float(resid[ii].std())))
