"""p7: corpus-v8 复测（任务书第五步 4）—— 处理过的对，containment 必须 <5%。

1) 对 v8 全 54 profile 重算 1/64 内容定址指纹（独立于 v7 的指纹，重新从字节算）。
2) 复测所有"含改动 profile 的对"（v7 里 >2% 的对 + 所有沾到改动的对）。
3) 给出 v7/v8 逐对对比，以及 token 加权的残余重复率。
输出 p7_recheck.json
"""
import gc, json, os, sys, time
import numpy as np

sys.path.insert(0, "/root/_v8work")
import v8lib as L

ROOT = "/root/autodl-tmp/corpus-v8"
FP = "/root/_v8work/fp64v8"
OUTJ = "/root/_v8work/p7_recheck.json"
SMASK = 63
os.makedirs(FP, exist_ok=True)

rows = [json.loads(l) for l in open("/root/_v8work/p2_pairs.jsonl") if l.strip()]
v7pairs = {}
spr7 = {}
for r in rows:
    if r.get("kind") is None:
        v7pairs[(r["a"], r["b"])] = r
    elif r.get("kind") == "spread":
        spr7[r["profile"]] = r
build = json.load(open(os.path.join(ROOT, "_build.json")))
names = sorted(build)
tokens8 = {n: os.path.getsize(os.path.join(ROOT, n, n + ".bin")) // 2 for n in names}
tokens7 = {n: spr7[n]["tok_a"] if "tok_a" in spr7[n] else None for n in spr7}
ST = json.load(open("/root/_v8work/p1_stats.json"))
tokens7 = {k: v["tokens"] for k, v in ST.items()}
changed = set(json.load(open("/root/_v8work/touched.json")))

# ---- 1) v8 指纹 ----
t0 = time.time()
for n in names:
    f = os.path.join(FP, n + ".npy")
    if os.path.exists(f):
        continue
    path = os.path.join(ROOT, n, n + ".bin")
    parts = []
    nwin, nkept = L.xh64_stream(path, SMASK, lambda k, t, i: parts.append(k))
    arr = L.uniq(np.concatenate(parts)) if parts else np.empty(0, np.uint64)
    del parts
    np.save(f, arr)
    print("fp8 %-16s uniq=%9d kept=%9d  %.0fs" % (n, arr.size, nkept, time.time() - t0), flush=True)
    del arr


def load8(n):
    return np.load(os.path.join(FP, n + ".npy"))


def hitmask(a, b):
    m = np.zeros(a.size, bool)
    if a.size and b.size:
        pos = np.searchsorted(b, a)
        ok = pos < b.size
        m[ok] = b[pos[ok]] == a[ok]
    return m


# ---- 2) 复测 ----
res = {"pairs": [], "spread8": {}, "changed": sorted(changed), "tokens8": tokens8}
watch = sorted({k for k, v in v7pairs.items()
                if max(v["cont_ab"], v["cont_ba"]) > 0.02 or k[0] in changed or k[1] in changed})
print("watching %d pairs" % len(watch), flush=True)
need = sorted({x for k in watch for x in k if x in names})
cache = {n: load8(n) for n in need}
for a, b in watch:
    if a not in names or b not in names:
        continue
    A, B = cache[a], cache[b]
    m = hitmask(A, B)
    mb = hitmask(B, A)
    old = v7pairs[(a, b)]
    rec = dict(a=a, b=b, v7_ab=old["cont_ab"], v7_ba=old["cont_ba"],
               v8_ab=float(m.sum()) / max(1, A.size), v8_ba=float(mb.sum()) / max(1, B.size),
               tok_a8=tokens8[a], tok_b8=tokens8[b],
               ov_tok_a8=round(float(m.sum()) / max(1, A.size) * tokens8[a]))
    res["pairs"].append(rec)
    print("%-16s -> %-16s  v7 %7.4f%%/%7.4f%%   v8 %7.4f%%/%7.4f%%"
          % (a, b, 100 * rec["v7_ab"], 100 * rec["v7_ba"], 100 * rec["v8_ab"], 100 * rec["v8_ba"]),
          flush=True)
    del m, mb

# ---- 3) 改动 profile 的 spread（v8）----
for a in sorted(changed):
    if a not in names:
        continue
    A = cache[a] if a in cache else load8(a)
    mask = np.zeros(A.size, bool)
    for b in names:
        if b == a:
            continue
        if b in cache:
            mask |= hitmask(A, cache[b])
        else:
            B = load8(b)
            mask |= hitmask(A, B)
            del B
    res["spread8"][a] = float(mask.mean())
    print("spread8 %-16s v8 %.4f%%  (v7 %.4f%%)"
          % (a, 100 * res["spread8"][a], 100 * spr7[a]["spread"]), flush=True)
    del A, mask
    gc.collect()

# ---- 4) token 加权残余重复率（同一口径 v7 vs v8）----
def rate(tokens, spread):
    num = sum(spread[p] * tokens[p] for p in tokens if p in spread)
    den = sum(tokens.values())
    return num / den


spr7f = dict((p, spr7[p]["spread"]) for p in spr7)
spread8_full = dict(spr7f)
spread8_full.update(res["spread8"])
res["residual_v7"] = rate(tokens7, spr7f)
res["residual_v8"] = rate({p: tokens8[p] for p in names}, spread8_full)
res["residual_note"] = ("未改动 profile 的 spread 沿用 v7 实测值（只会变小，所以 v8 这个数是上界）；"
                        "口径=sum(spread(p)*tokens(p))/total，双向计数")
print("residual: v7 %.4f%% -> v8 %.4f%% (token-weighted, double-counted upper bound)"
      % (100 * res["residual_v7"], 100 * res["residual_v8"]), flush=True)
json.dump(res, open(OUTJ, "w"), indent=1)
print("saved", OUTJ)
