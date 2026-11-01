"""v9 p12: java_residual 第二轮删之后，只重算它涉及的 52 对，并把残余率 R1/R2 精确更新。

其余 1326 对完全不受影响（那些 profile 是软链，java_residual 变短只会让它们的 hit 变少不会变多；
对 java 的 hit 必须重算）。
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, "/root/autodl-tmp/_v9work/code")
import v9lib as L

WK = "/root/autodl-tmp/_v9work"
FP = os.path.join(WK, "fp9")
ROOT = "/root/autodl-tmp/corpus-v9"
man = json.load(open(os.path.join(ROOT, "manifest.json")))
J = "java_residual"


def path_of(name):
    return os.path.join(ROOT, name, man["profiles"][name]["shards"][0]["file"])


def main():
    t0 = time.time()
    # 其余 profile 的 token 以字节为准
    tok = {}
    for n in man["profiles"]:
        tok[n] = os.path.getsize(path_of(n)) // 2
    # 重算 java 的 1/64 指纹
    parts = []

    def cb(keep, t, idx, parts=parts):
        parts.append(keep)

    L.xh64_stream(path_of(J), 63, cb)
    a = np.concatenate(parts) if parts else np.empty(0, np.uint64)
    del parts[:]
    au = L.uniq(a)
    del a
    np.save(os.path.join(FP, J + ".npy"), au)
    print("java_residual 1/64 uniq=%d tokens=%d  %.0fs" % (au.size, tok[J], time.time() - t0), flush=True)

    rows = [json.loads(l) for l in open(os.path.join(WK, "p11_pairs.jsonl"))]
    keep_rows = [r for r in rows if J not in (r["a"], r["b"])]
    new_rows = []
    arr = {n: np.load(os.path.join(FP, n + ".npy"), mmap_mode="r") for n in man["profiles"]}
    for n in sorted(man["profiles"]):
        if n == J:
            continue
        B = arr[n]
        m = np.zeros(au.size, bool)
        if au.size and B.size:
            pos = np.searchsorted(B, au)
            ok = pos < B.size
            m[ok] = np.asarray(B[pos[ok]]) == au[ok]
        hit = int(m.sum())
        del m
        rec = dict(a=J, b=n, hit=hit, uniq_a=int(au.size), uniq_b=int(B.size),
                   cont_ab=hit / max(1, int(au.size)), cont_ba=hit / max(1, int(B.size)),
                   tok_a=tok[J], tok_b=tok[n])
        rec["r1_tok"] = 64 * hit
        rec["r2_tok"] = 0.5 * (rec["cont_ab"] * tok[J] + rec["cont_ba"] * tok[n])
        new_rows.append(rec)
    allrows = keep_rows + new_rows
    T = sum(tok.values())
    R1 = sum(r["r1_tok"] for r in allrows) / T
    R2 = sum(r["r2_tok"] for r in allrows) / T
    za = [n for n in tok if n.startswith(("za__", "zn__"))]
    z = [r for r in allrows if r["a"] in za and r["b"] in za]
    c = np.array([r["cont_ab"] for r in z] + [r["cont_ba"] for r in z])
    jc = [r for r in new_rows if r["b"] == "code_plus"][0]
    allrows.sort(key=lambda r: -r["r1_tok"])
    out = dict(total_tokens=T, n_pairs=len(allrows), n_profiles=len(tok),
               residual_R1=R1, residual_R2=R2,
               za_pairs=len(z), za_max_pct=float(c.max() * 100), za_mean_pct=float(c.mean() * 100),
               za_min_pct=float(c.min() * 100),
               java_tokens=int(tok[J]), java_uniq=int(au.size),
               java_to_code_plus_pct=100 * jc["cont_ab"],
               code_plus_to_java_pct=100 * jc["cont_ba"],
               top12=[dict(pair=r["a"] + " <-> " + r["b"], hit=r["hit"],
                           cont_ab_pct=round(100 * r["cont_ab"], 4),
                           cont_ba_pct=round(100 * r["cont_ba"], 4),
                           r1_pct=round(100.0 * r["r1_tok"] / T, 4)) for r in allrows[:12]])
    json.dump(out, open(os.path.join(WK, "p12_final.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "top12"}, indent=1), flush=True)
    for x in out["top12"]:
        print("  %-42s hit=%6d ab=%.4f%% r1=%.4f%%" % (" ".join(x["pair"].split()), x["hit"],
                                                       x["cont_ab_pct"], x["r1_pct"]), flush=True)


main()
