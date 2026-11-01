"""p9: 最终数字。

1) zh_extra' -> 28 分片并集（v8 实测，1/64）
2) 修正后的 v8 spread：未改动 profile 用
      spread8(p) = spread7(p) - sum_c [cont7(p->c) - cont8(p->c)]   (c = 改动过的 profile)
   —— 因为 p7 只重算了改动 profile 的 spread，未改动的只有"对改动 profile 的那部分"变了。
3) token 加权残余重复率（v7/v8 同口径）
"""
import json, os
import numpy as np

W = "/root/_v8work"
FP7 = W + "/fp64"
FP8 = W + "/fp64v8"
rows = [json.loads(l) for l in open(W + "/p2_pairs.jsonl") if l.strip()]
pairs7 = {}
spr7 = {}
for r in rows:
    if r.get("kind") is None:
        pairs7[(r["a"], r["b"])] = r
    elif r.get("kind") == "spread":
        spr7[r["profile"]] = r
p7 = json.load(open(W + "/p7_recheck.json"))
ST = json.load(open(W + "/p1_stats.json"))
tokens7 = {k: v["tokens"] for k, v in ST.items()}
build = json.load(open("/root/autodl-tmp/corpus-v8/_build.json"))
tokens8 = {n: build[n]["tokens_out"] for n in build}
changed = set(json.load(open(W + "/touched.json")))


def load(d, n):
    return np.load(os.path.join(d, n + ".npy"))


shards = [n for n in build if n.startswith("za__") or n.startswith("zn__")]
Z = load(FP8, "zh_extra")
mask = np.zeros(Z.size, bool)
per = []
for n in shards:
    B = load(FP8, n)
    pos = np.searchsorted(B, Z)
    ok = pos < B.size
    m = np.zeros(Z.size, bool)
    m[ok] = B[pos[ok]] == Z[ok]
    mask |= m
    per.append((n, float(m.sum()) / Z.size))
    del B, m
cu = float(mask.sum()) / Z.size
print("[1] v8: zh_extra' -> 28-shard union = %.4f%% (= %d tok);  per-shard %.4f%%..%.4f%%"
      % (100 * cu, round(cu * tokens8["zh_extra"]), 100 * min(x[1] for x in per),
         100 * max(x[1] for x in per)))
print("    v7 was 8.0721%% (= %d tok)" % 51269248)

# ---- 2) 修正 spread8 ----
delta = {p: 0.0 for p in spr7}
for r in p7["pairs"]:
    a, b = r["a"], r["b"]
    for x, y, k_ab, k_ba in ((a, b, "v7_ab", "v7_ba"), (b, a, "v7_ba", "v7_ab")):
        if x in changed and y in delta:
            pass
    # x 对 y 的 containment：v7 用 (a,b) 记录的两个方向
    if b in changed and a in delta:
        delta[a] += max(0.0, r["v7_ab"] - r["v8_ab"])
    if a in changed and b in delta:
        delta[b] += max(0.0, r["v7_ba"] - r["v8_ba"])
spr8 = {}
for p in spr7:
    base = spr7[p]["spread"]
    if p in p7["spread8"]:
        spr8[p] = p7["spread8"][p]
    else:
        spr8[p] = max(0.0, base - delta[p])


def rate(tokens, spread):
    return sum(spread[p] * tokens[p] for p in tokens if p in spread) / sum(tokens.values())


r7 = rate(tokens7, {p: spr7[p]["spread"] for p in spr7})
r8_mad = rate(tokens8, spr8)
print("[2] token-weighted residual (double-counted): v7 %.4f%% -> v8 %.4f%%" % (100 * r7, 100 * r8_mad))
print("    (uncorrected upper bound was 6.4465%%)")

print("\n[3] v8 spread 修正后 top 14：")
for p, v in sorted(spr8.items(), key=lambda x: -x[1])[:14]:
    if p in tokens8:
        print("    %-16s v7 %6.3f%% -> v8 %6.3f%%   tok %12d  贡献 %7.1fM"
              % (p, 100 * spr7[p]["spread"], 100 * v, tokens8[p], v * tokens8[p] / 1e6))

fam = sum(spr8[n] * tokens8[n] for n in shards)
print("\n[4] za/zn 28 分片贡献 %d tok (%.3f%% of corpus, 双向计数)"
      % (round(fam), 100 * fam / sum(tokens8.values())))
print("    分片 mean spread: v7 %.3f%% -> v8 %.3f%%"
      % (100 * np.mean([spr7[n]["spread"] for n in shards]),
         100 * np.mean([spr8[n] for n in shards])))
json.dump(dict(zh_union_v8=cu, zh_union_tok_v8=round(cu * tokens8["zh_extra"]),
               per_shard_v8=per, spread8_corrected=spr8,
               residual_v7=r7, residual_v8=r8_mad),
          open(W + "/p9_final.json", "w"), indent=1)
print("\nsaved p9_final.json")
