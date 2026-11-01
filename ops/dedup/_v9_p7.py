"""v9 p7: 全 53 profile 两两 16-gram containment（1/64 内容定址）+ 残余率基线。

残余率定义（写进报告，两版一致）：
  R1 = Σ_{无序对 A<B} 64·|uniq(A) ∩ uniq(B)| / Σ tokens      # 每对只计一次，抽 1/64 换算回 token
  R2 = Σ_{无序对} (cont_ab·tok_a + cont_ba·tok_b)/2 / Σ tokens

输出 fp8/p7_pairs.jsonl（1378 行） + p7_summary.json
"""
import gc, json, os, sys, time
import numpy as np

sys.path.insert(0, "/root/autodl-tmp/_v9work/code")
import v9lib as L

FP = "/root/autodl-tmp/_v9work/fp8"
OUT = "/root/autodl-tmp/_v9work"
st = json.load(open(os.path.join(FP, "p6_stats.json")))
names = sorted(st)
tokens = {n: st[n]["tokens"] for n in names}
arr = {n: np.load(os.path.join(FP, n + ".npy"), mmap_mode="r") for n in names}
tot_tok = sum(tokens.values())
print("profiles=%d total_tokens=%d uniq_sum=%d"
      % (len(names), tot_tok, sum(int(a.size) for a in arr.values())), flush=True)


def hitmask(a, b):
    m = np.zeros(a.size, bool)
    if a.size and b.size:
        pos = np.searchsorted(b, a)
        ok = pos < b.size
        m[ok] = np.asarray(b[pos[ok]]) == np.asarray(a[ok])
    return m


t0 = time.time()
rows = []
fh = open(os.path.join(OUT, "p7_pairs.jsonl"), "w")
for i, a in enumerate(names):
    A = arr[a]
    for j in range(i + 1, len(names)):
        b = names[j]
        B = arr[b]
        hit = int(hitmask(A, B).sum())
        rec = dict(a=a, b=b, uniq_a=int(A.size), uniq_b=int(B.size), hit=hit,
                   cont_ab=hit / max(1, int(A.size)), cont_ba=hit / max(1, int(B.size)),
                   tok_a=tokens[a], tok_b=tokens[b])
        rec["r1_tok"] = 64 * hit
        rec["r2_tok"] = 0.5 * (rec["cont_ab"] * tokens[a] + rec["cont_ba"] * tokens[b])
        rows.append(rec)
        fh.write(json.dumps(rec) + "\n")
        del B
    fh.flush()
    print("%-16s done %.0fs" % (a, time.time() - t0), flush=True)
fh.close()

R1 = sum(r["r1_tok"] for r in rows) / tot_tok
R2 = sum(r["r2_tok"] for r in rows) / tot_tok
rows.sort(key=lambda r: -r["r1_tok"])
summary = dict(n_profiles=len(names), total_tokens=tot_tok, n_pairs=len(rows),
               residual_R1=R1, residual_R2=R2,
               R1_formula="sum_pairs 64*hit / total_tokens",
               R2_formula="sum_pairs (cont_ab*tok_a+cont_ba*tok_b)/2 / total_tokens",
               seconds=round(time.time() - t0, 1),
               top20=[dict(pair=r["a"] + " <-> " + r["b"], hit=r["hit"],
                           cont_ab_pct=round(100 * r["cont_ab"], 4),
                           cont_ba_pct=round(100 * r["cont_ba"], 4),
                           r1_tok=r["r1_tok"], r1_pct_of_total=round(100.0 * r["r1_tok"] / tot_tok, 4))
                      for r in rows[:20]])
json.dump(summary, open(os.path.join(OUT, "p7_summary.json"), "w"), indent=1)
print(json.dumps(summary, indent=1, ensure_ascii=False), flush=True)
