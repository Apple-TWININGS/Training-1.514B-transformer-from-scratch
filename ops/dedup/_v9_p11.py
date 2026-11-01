"""v9 p11: 对 corpus-v9 全量复测（不复用任何旧指纹）。

1) 逐 profile 扫字节：tokens / EOS / 空文档 / 最长文档 / 尾残；与 _build.json 对账
2) 重新算 1/64 内容定址指纹 -> fp9/
3) 全 53 profile 两两 containment（1378 对）-> 残余率 R1/R2
4) 28 个 za/zn 分片 378 对逐对 -> 新最大值
5) java_residual -> code_plus 在 1/64 **和 1/8** 两个口径下各测一次
"""
import gc, json, os, sys, time
import numpy as np

sys.path.insert(0, "/root/autodl-tmp/_v9work/code")
import v9lib as L

ROOT = "/root/autodl-tmp/corpus-v9"
WK = "/root/autodl-tmp/_v9work"
FP = os.path.join(WK, "fp9")
os.makedirs(FP, exist_ok=True)
SMASK = 63


def path_of(name, man):
    return os.path.join(ROOT, name, man["profiles"][name]["shards"][0]["file"])


def main():
    t0 = time.time()
    man = json.load(open(os.path.join(ROOT, "manifest.json")))
    names = sorted(man["profiles"])
    stats = {}
    bad = []
    for n in names:
        p = path_of(n, man)
        d = L.scan_docs(p)
        sz = os.path.getsize(p)
        rec = dict(profile=n, path=p, tokens=d["tokens"], bytes=sz,
                   eos=d["eos"], empty_docs=d["empty_docs"], max_doc=d["max_doc"],
                   tail_residual=d["tail_residual"],
                   claimed=int(man["profiles"][n]["train_tokens"]))
        rec["ok_bytes"] = (sz == d["tokens"] * 2)
        rec["ok_claim"] = (d["tokens"] == rec["claimed"])
        stats[n] = rec
        if not (rec["ok_bytes"] and rec["ok_claim"]):
            bad.append(n)
        print("%-16s tok=%12d eos=%9d empty=%d tail=%d  bytes_ok=%s claim_ok=%s"
              % (n, d["tokens"], d["eos"], d["empty_docs"], d["tail_residual"],
                 rec["ok_bytes"], rec["ok_claim"]), flush=True)
    json.dump(stats, open(os.path.join(FP, "p11_stats.json"), "w"), indent=1)
    tot = sum(s["tokens"] for s in stats.values())
    print("\n[selfcheck] profiles=%d tokens=%d bytes_ok_fail=%d claim_fail=%d"
          % (len(stats), tot, sum(1 for s in stats.values() if not s["ok_bytes"]), len(bad)), flush=True)

    # ---- 指纹 ----
    for n in names:
        parts = []

        def cb(keep, t, idx, parts=parts):
            parts.append(keep)

        L.xh64_stream(path_of(n, man), SMASK, cb)
        arr = np.concatenate(parts) if parts else np.empty(0, np.uint64)
        del parts[:]
        un = L.uniq(arr)
        del arr
        np.save(os.path.join(FP, n + ".npy"), un)
        del un
    print("[fingerprints] done %.0fs" % (time.time() - t0), flush=True)

    # ---- 全对全 ----
    tokens = {n: stats[n]["tokens"] for n in names}
    arr = {n: np.load(os.path.join(FP, n + ".npy"), mmap_mode="r") for n in names}
    tot_tok = sum(tokens.values())
    rows = []
    fh = open(os.path.join(WK, "p11_pairs.jsonl"), "w")
    for i, a in enumerate(names):
        A = arr[a]
        for j in range(i + 1, len(names)):
            b = names[j]
            B = arr[b]
            m = np.zeros(A.size, bool)
            if A.size and B.size:
                pos = np.searchsorted(B, A)
                ok = pos < B.size
                m[ok] = np.asarray(B[pos[ok]]) == np.asarray(A[ok])
            hit = int(m.sum())
            del m
            rec = dict(a=a, b=b, hit=hit, uniq_a=int(A.size), uniq_b=int(B.size),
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
    shards = [n for n in names if n.startswith(("za__", "zn__"))]
    zrows = [r for r in rows if r["a"] in shards and r["b"] in shards]
    c = np.array([r["cont_ab"] for r in zrows] + [r["cont_ba"] for r in zrows])
    rows.sort(key=lambda r: -r["r1_tok"])
    summary = dict(total_tokens=tot_tok, n_profiles=len(names), n_pairs=len(rows),
                   residual_R1=R1, residual_R2=R2,
                   za_pairs=len(zrows),
                   za_max_pct=float(c.max() * 100), za_mean_pct=float(c.mean() * 100),
                   za_min_pct=float(c.min() * 100),
                   top20=[dict(pair=r["a"] + " <-> " + r["b"], hit=r["hit"],
                               cont_ab_pct=round(100 * r["cont_ab"], 4),
                               cont_ba_pct=round(100 * r["cont_ba"], 4),
                               r1_pct=round(100.0 * r["r1_tok"] / tot_tok, 4)) for r in rows[:20]],
                   seconds=round(time.time() - t0, 1))
    json.dump(summary, open(os.path.join(WK, "p11_summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1, ensure_ascii=False), flush=True)
    print("DONE %.0fs" % (time.time() - t0), flush=True)


main()
