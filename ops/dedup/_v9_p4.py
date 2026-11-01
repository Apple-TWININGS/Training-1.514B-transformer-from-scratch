"""v9 p4: 文档级覆盖率分布曲线（28 路）。

对每个分片的每篇文档：
  tot   = 该文档起点落在文档内的抽样窗口数
  cov   = 其中「被其他 27 个分片的并集覆盖」的窗口数
  ratio = cov/tot        （tot==0 的短文档无法评估，一律保留并单独报告）

产出：
  /root/autodl-tmp/_v9work/doc/<name>.npz   每文档 doclen / tot / cov
  p4_curve.json                             阈值 -> 删除 token / 篇数
  p4_hist.json                              ratio 分箱（token 加权 + 篇数加权）
  p4_pos.json                               被覆盖窗口在文档内的相对位置分布（模板特征）
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, "/root/autodl-tmp/_v9work/code")
import v9lib as L

FP = "/root/autodl-tmp/_v9work/fp"
OUT = "/root/autodl-tmp/_v9work"
DOCDIR = os.path.join(OUT, "doc")
os.makedirs(DOCDIR, exist_ok=True)

st = json.load(open(os.path.join(FP, "p1_stats28.json")))
SHARDS = sorted(st)
MULTI = np.load(os.path.join(OUT, "multi.npy"))
print("MULTI size=%d (%.0f MB)" % (MULTI.size, MULTI.nbytes / 1e6), flush=True)

THR = [round(0.05 * i, 2) for i in range(1, 21)]      # 0.05 .. 1.00
NBIN = 20

rm_tok = {t: 0 for t in THR}
rm_doc = {t: 0 for t in THR}
tot_tok = 0
tot_doc = 0
zero_tot_docs = 0
zero_tot_tokens = 0
hist_tok = np.zeros(NBIN + 1, np.int64)     # ratio 落在 [i/NBIN,(i+1)/NBIN) 的 token 数
hist_doc = np.zeros(NBIN + 1, np.int64)
pos_covered = np.zeros(10, np.int64)
pos_all = np.zeros(10, np.int64)

t0 = time.time()
for name in SHARDS:
    h = np.load(os.path.join(FP, "h_" + name + ".npy"))
    d = np.load(os.path.join(FP, "d_" + name + ".npy"))
    r = np.load(os.path.join(FP, "r_" + name + ".npy"))
    eos = np.load(os.path.join(FP, "eos_" + name + ".npy"))
    ndocs = int(eos.size)
    bounds = np.empty(ndocs + 1, np.int64)
    bounds[0] = -1
    bounds[1:] = eos
    doclen = (np.diff(bounds) - 1).astype(np.int32)
    # 覆盖判定：MULTI 里的哈希 = 至少在另一个分片里出现过
    pos = np.searchsorted(MULTI, h)
    ok = pos < MULTI.size
    covw = np.zeros(h.size, bool)
    covw[ok] = MULTI[pos[ok]] == h[ok]
    del pos, ok
    tot = np.bincount(d, minlength=ndocs).astype(np.int32)
    cov = np.bincount(d[covw], minlength=ndocs).astype(np.int32)
    np.savez(os.path.join(DOCDIR, name + ".npz"), doclen=doclen, tot=tot, cov=cov)

    # --- 位置分布：被覆盖窗口 vs 全部窗口，相对位置分 10 段 ---
    rel_all = (r * 10 // np.maximum(1, doclen[d])).clip(0, 9)
    pos_all += np.bincount(rel_all, minlength=10)
    pos_covered += np.bincount(rel_all[covw], minlength=10)

    # --- 曲线 ---
    have = tot > 0
    ratio = np.zeros(ndocs, float)
    ratio[have] = cov[have] / tot[have]
    tok = doclen.astype(np.int64)
    tot_tok += int(tok.sum()) + ndocs          # + EOS
    tot_doc += ndocs
    zero_tot_docs += int((~have).sum())
    zero_tot_tokens += int(tok[~have].sum()) + int((~have).sum())
    hi = np.minimum((ratio * NBIN).astype(np.int64), NBIN)
    hist_tok += np.bincount(hi, weights=tok + 1, minlength=NBIN + 1).astype(np.int64)
    hist_doc += np.bincount(hi, minlength=NBIN + 1).astype(np.int64)
    for t in THR:
        sel = have & (ratio >= t)
        n = int(sel.sum())
        if n:
            rm_doc[t] += n
            rm_tok[t] += int(tok[sel].sum()) + n        # 删掉的文档含其 EOS
    print("%-10s docs=%7d tok=%11d covered_win=%7d (%.2f%%) zero_tot_docs=%6d %.0fs"
          % (name, ndocs, tok.sum(), int(covw.sum()), 100.0 * covw.mean(),
             int((~have).sum()), time.time() - t0), flush=True)
    del h, d, r, eos, doclen, tot, cov, covw, rel_all, hi, ratio, tok

curve = [dict(threshold=t, removed_tokens=rm_tok[t], removed_docs=rm_doc[t],
              pct_tokens=100.0 * rm_tok[t] / tot_tok, pct_docs=100.0 * rm_doc[t] / tot_doc)
         for t in THR]
res = dict(total_tokens=tot_tok, total_docs=tot_doc,
           zero_tot_docs=zero_tot_docs, zero_tot_tokens=zero_tot_tokens,
           curve=curve,
           hist_tokens=[int(x) for x in hist_tok], hist_docs=[int(x) for x in hist_doc],
           hist_bins=["[%.2f,%.2f)" % (i / NBIN, (i + 1) / NBIN) for i in range(NBIN)] + ["1.00"],
           pos_covered=[int(x) for x in pos_covered], pos_all=[int(x) for x in pos_all],
           seconds=round(time.time() - t0, 1))
json.dump(res, open(os.path.join(OUT, "p4_curve.json"), "w"), indent=1)

print("\n=== 覆盖率分箱（token 加权）===", flush=True)
for i in range(NBIN + 1):
    lab = "[%.2f,%.2f)" % (i / NBIN, (i + 1) / NBIN) if i < NBIN else "1.00"
    print("  cov %-12s tok=%11d (%6.2f%%)  docs=%8d"
          % (lab, hist_tok[i], 100.0 * hist_tok[i] / tot_tok, hist_doc[i]), flush=True)
print("\n=== 阈值曲线 ===", flush=True)
for c in curve:
    print("  t=%.2f  del_tok=%11d (%6.3f%%)  del_docs=%8d (%6.3f%%)"
          % (c["threshold"], c["removed_tokens"], c["pct_tokens"],
             c["removed_docs"], c["pct_docs"]), flush=True)
print("\n=== 被覆盖窗口在文档内的相对位置 ===", flush=True)
for i in range(10):
    print("  dec%d  all=%10d  covered=%8d  rate=%6.2f%%"
          % (i, pos_all[i], pos_covered[i],
             100.0 * pos_covered[i] / max(1, pos_all[i])), flush=True)
print("DONE %.0fs" % (time.time() - t0), flush=True)
