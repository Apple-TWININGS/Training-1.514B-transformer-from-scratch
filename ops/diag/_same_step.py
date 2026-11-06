# -*- coding: utf-8 -*-
"""用「profile 固定效应 + log(step) 时间趋势」把 code_sc / dl_code 折算到同一步。

思路：loss(step, profile) ≈ a_profile + b·log(step)
  a_profile 就是「扣掉时间趋势后，这个 profile 有多难」。
只要 prof 的出现时刻不是完全共线，b 就能估出来。
本次 11 个 profile、333 个点，其中 5 个被重复访问（提供时间信息）。
"""
import json
import pathlib

import numpy as np

REPLAY = pathlib.Path("/root/_replay_map.json")
LOGJ = pathlib.Path("/root/autodl-tmp/ckpt_31b_v2/log.jsonl")
WARM = 2000
REF = 12000.0                       #: 参照步，用于报「同步折算后的 loss」

blob = json.loads(REPLAY.read_text(encoding="utf-8"))
step2prof = {s: p for s, p, _ in blob["per_step"]}

rows = []
for line in LOGJ.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    r = json.loads(line)
    st, ls = int(r["step"]), float(r["loss"])
    if st < WARM or st not in step2prof:
        continue
    rows.append((st, ls, step2prof[st]))

profs = sorted({p for _, _, p in rows})
print("样本 %d 个点 · %d 个 profile" % (len(rows), len(profs)))
for p in profs:
    n = sum(1 for _, _, q in rows if q == p)
    print("  %-18s %3d 点" % (p, n))

X = np.zeros((len(rows), len(profs) + 1))
y = np.zeros(len(rows))
for i, (st, ls, p) in enumerate(rows):
    X[i, profs.index(p)] = 1.0
    X[i, -1] = np.log(st / REF)      #: 中心化到 REF，截距即「step=REF 时的 loss」
    y[i] = ls

beta, *_ = np.linalg.lstsq(X, y, rcond=None)
resid = y - X @ beta
n, k = X.shape
sd = float(np.sqrt(resid @ resid / (n - k)))
yhat = X @ beta
r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))

print("\n=== 拟合 ===")
print("R² = %.4f · 残差标准差 = %.3f · 参数 %d 个 / 样本 %d 个" % (r2, sd, k, n))
print("时间斜率 b = %+.4f nat / 每次 e 倍增步数（负=越训越好）" % beta[-1])

print("\n=== 折算到 step=%d 的 loss（同一步比较）===" % int(REF))
print("  %-18s %8s   %s" % ("profile", "折算loss", "实测均值（受测量时刻影响）"))
for p in profs:
    a = beta[profs.index(p)]
    obs = np.mean([ls for _, ls, q in rows if q == p])
    print("  %-18s %8.3f   %8.3f" % (p, a, obs))

a_sc = beta[profs.index("code_sc")]
a_dl = beta[profs.index("dl_code")]
print("\n=== 结论 ===")
print("code_sc 折算 %.3f · dl_code 折算 %.3f → **同步后差 %+.3f nat**"
      % (a_sc, a_dl, a_dl - a_sc))
print("原始口径差 %.3f nat（1.438 − 1.998）" % (1.438 - 1.998))
print("其中可归因于时间趋势的部分 ≈ %+.3f nat"
      % ((a_dl - a_sc) - (1.438 - 1.998)))

#: 只用重复访问的 profile 也能单独估 b，看看稳不稳
rep = [p for p in profs if sum(1 for _, _, q in rows if q == p) >= 2]
idx = [i for i, (_, _, p) in enumerate(rows) if p in rep]
X2 = np.zeros((len(idx), len(rep) + 1))
y2 = np.zeros(len(idx))
for j, i in enumerate(idx):
    X2[j, rep.index(rows[i][2])] = 1.0
    X2[j, -1] = np.log(rows[i][0] / REF)
    y2[j] = rows[i][1]
b2, *_ = np.linalg.lstsq(X2, y2, rcond=None)
print("\n敏感性：只用 %d 个重复访问 profile（%d 点）重估，时间斜率 b = %+.4f"
      % (len(rep), len(idx), b2[-1]))
print("  → 与全样本斜率 %+.4f 同号%s" % (beta[-1], "" if np.sign(b2[-1]) == np.sign(beta[-1]) else "（**异号，不稳定**）"))

#: 残差检查：code 两段有没有系统性偏离
for p in ("code_sc", "dl_code"):
    ii = [i for i, (_, _, q) in enumerate(rows) if q == p]
    print("  %-10s 残差均值 %+.3f · 标准差 %.3f" % (p, float(resid[ii].mean()), float(resid[ii].std())))
