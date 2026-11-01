"""从 p4 的 (n_s,n_m) 生成 keep：丢掉 frac >= t 的文档。

usage: _v8_keepat.py <p4prefix> <t> <out.npy>
"""
import json, sys
import numpy as np

pref, t, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
z = np.load(pref + ".npz")
n_s = z["n_s"].astype(np.int64)
n_m = z["n_m"].astype(np.int64)
frac = np.zeros(len(n_s))
ok = n_s > 0
frac[ok] = n_m[ok] / n_s[ok]
keep = ~(frac >= t)
np.save(out, keep)
print("%s: t>=%.3f -> drop %d / %d docs, keep %.2f%% of sampled tokens"
      % (pref, t, int((~keep).sum()), len(keep),
         100.0 * n_s[keep].sum() / max(1, n_s.sum())))
