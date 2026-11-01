"""v9 p3: 378 对（28 选 2）逐对 16-gram containment 复测 —— 验证题目给的
1.0436%..1.1996%、std 0.03 点，并给出 p2 的 pair_sum 交叉验证。

输出 /root/autodl-tmp/_v9work/p3_pairs.jsonl （378 行） + p3_summary.json
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, "/root/autodl-tmp/_v9work/code")
import v9lib as L

FP = "/root/autodl-tmp/_v9work/fp"
OUT = "/root/autodl-tmp/_v9work"
st = json.load(open(os.path.join(FP, "p1_stats28.json")))
SHARDS = sorted(st)
NS = len(SHARDS)

arr = {n: np.load(os.path.join(FP, "u_" + n + ".npy"), mmap_mode="r") for n in SHARDS}


def hitmask(a, b):
    m = np.zeros(a.size, bool)
    if a.size and b.size:
        pos = np.searchsorted(b, a)
        ok = pos < b.size
        m[ok] = np.asarray(b[pos[ok]]) == np.asarray(a[ok])
    return m


t0 = time.time()
rows = []
fh = open(os.path.join(OUT, "p3_pairs.jsonl"), "w")
for i in range(NS):
    a = SHARDS[i]
    A = arr[a]
    for j in range(i + 1, NS):
        b = SHARDS[j]
        B = arr[b]
        m = hitmask(A, B)
        hit = int(m.sum())
        rec = dict(a=a, b=b, uniq_a=int(A.size), uniq_b=int(B.size), hit=hit,
                   cont_ab=hit / max(1, int(A.size)), cont_ba=hit / max(1, int(B.size)),
                   tok_a=st[a]["tokens"], tok_b=st[b]["tokens"],
                   ov_tok_ab=round(hit / max(1, int(A.size)) * st[a]["tokens"]),
                   ov_tok_ba=round(hit / max(1, int(B.size)) * st[b]["tokens"]))
        rows.append(rec)
        fh.write(json.dumps(rec) + "\n")
        del m
    fh.flush()
    print("%-10s done, pairs so far=%d  %.0fs" % (a, len(rows), time.time() - t0), flush=True)
fh.close()

c = np.array([r["cont_ab"] for r in rows] + [r["cont_ba"] for r in rows])
sum_hit = sum(r["hit"] for r in rows)
summary = dict(
    n_pairs=len(rows),
    cont_all_min=float(c.min()), cont_all_max=float(c.max()),
    cont_all_mean=float(c.mean()), cont_all_std_pt=float(c.std() * 100),
    cont_ab_min=float(min(r["cont_ab"] for r in rows)), cont_ab_max=float(max(r["cont_ab"] for r in rows)),
    cont_ba_min=float(min(r["cont_ba"] for r in rows)), cont_ba_max=float(max(r["cont_ba"] for r in rows)),
    n_above_5pct=int((c >= 0.05).sum()),
    max_single_pair_pct=float(c.max() * 100),
    sum_pairwise_hits=int(sum_hit),
    sum_ov_tok_ab=int(sum(r["ov_tok_ab"] for r in rows)),
    sum_ov_tok_both=int(sum(r["ov_tok_ab"] + r["ov_tok_ba"] for r in rows)),
    seconds=round(time.time() - t0, 1),
)
json.dump(summary, open(os.path.join(OUT, "p3_summary.json"), "w"), indent=1)
print(json.dumps(summary, indent=1), flush=True)
