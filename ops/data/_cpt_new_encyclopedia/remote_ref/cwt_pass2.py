#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CWT pass2: global dedupe (full + 128-prefix), overlap vs V17/fixed2/old, write final shards."""
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

BUILD = "/root/autodl-tmp/corpus-knowledge-cpt/_cwt_build"
P1 = BUILD + "/pass1"
IDX = BUILD + "/old_index"
OUT = "/root/autodl-tmp/corpus-knowledge-cpt/cpt_new/cwt"
os.makedirs(OUT, exist_ok=True)
CAP_TOKENS = 500_000_000          # deliver <= 0.5B clean tokens
TARGET_TOKENS = 470_000_000       # aim ~0.47B (within 0.3-0.5B)


def in_sorted(arr, x):
    if len(arr) == 0:
        return np.zeros(len(x), dtype=bool)
    pos = np.searchsorted(arr, x)
    np.clip(pos, 0, len(arr) - 1, out=pos)
    return arr[pos] == x


def main():
    t0 = time.time()
    p1 = json.load(open(P1 + "/pass1_totals.json", encoding="utf-8"))
    meta = json.load(open(IDX + "/index_meta.json", encoding="utf-8"))
    U_full = np.load(IDX + "/union.full.npy")
    U_p128 = np.load(IDX + "/union.p128.npy")
    G = {}
    for g in ("v17", "fixed2", "old"):
        G[g] = (np.load(IDX + "/group_%s.full.npy" % g), np.load(IDX + "/group_%s.p128.npy" % g))
    nfiles = len(p1["files"])
    print("old union full", U_full.size, "p128", U_p128.size, "files", nfiles, flush=True)

    # output accumulation
    out_shards = []
    buf = bytearray()
    cur_tokens = 0
    cur_docs = 0
    fh = None
    fh_path = None
    shard_idx = 0

    def flush():
        nonlocal buf, cur_tokens, cur_docs, fh, shard_idx
        if cur_docs == 0:
            return
        fh.write(bytes(buf))
        fh.close()
        tmp = fh_path + ".part"
        os.replace(tmp, fh_path)
        out_shards.append({"file": os.path.basename(fh_path), "tokens": cur_tokens, "docs": cur_docs})
        print("  wrote shard", out_shards[-1], flush=True)
        buf = bytearray(); cur_tokens = 0; cur_docs = 0; shard_idx += 1

    def open_next():
        nonlocal fh, fh_path
        fh_path = os.path.join(OUT, "cwt2hq-%03d.bin" % shard_idx)
        fh = open(fh_path + ".part", "wb")

    open_next()
    totals = defaultdict(int)
    group_stats = {g: {"full_docs": 0, "full_tokens": 0, "p128_docs": 0, "p128_tokens": 0} for g in ("v17", "fixed2", "old")}
    per_file = []
    seen_full = set()
    seen_p128 = set()
    stop = False
    for fi in range(nfiles):
        if stop:
            break
        base = "p1-%03d" % fi
        hf = np.load(os.path.join(P1, base + ".full.npy"))
        hp = np.load(os.path.join(P1, base + ".p128.npy"))
        lens = np.load(os.path.join(P1, base + ".lens.npy"))
        arr = np.fromfile(os.path.join(P1, base + ".bin"), dtype="<u2")
        assert int(lens.sum()) == int(arr.size), (fi, int(lens.sum()), int(arr.size))
        n = len(hf)
        uf = in_sorted(U_full, hf); up = in_sorted(U_p128, hp)
        gmask = {}
        for g in ("v17", "fixed2", "old"):
            gf = in_sorted(G[g][0], hf); gp = in_sorted(G[g][1], hp)
            gmask[g] = (gf, gp)
            group_stats[g]["full_docs"] += int(gf.sum()); group_stats[g]["p128_docs"] += int(gp.sum())
            # token sums per group
            starts = np.concatenate(([0], np.cumsum(lens.astype(np.int64))))
            # tokens per doc = lens
            group_stats[g]["full_tokens"] += int(lens[gf].sum()); group_stats[g]["p128_tokens"] += int(lens[gp].sum())
        f_df = f_dp = f_over_f = f_over_p = f_u_f = f_u_p = 0
        tok_df = tok_dp = tok_over_f = tok_over_p = tok_u_f = tok_u_p = 0
        t_tok = [0] * 6
        start = 0
        for j in range(n):
            ln = int(lens[j])
            doc = arr[start:start + ln]
            start += ln
            if uf[j] or up[j]:
                if uf[j]:
                    f_over_f += 1; tok_over_f += ln
                else:
                    f_over_p += 1; tok_over_p += ln
                continue
            fb = hf[j].tobytes(); pb = hp[j].tobytes()
            if fb in seen_full:
                f_df += 1; tok_df += ln; continue
            if pb in seen_p128:
                f_dp += 1; tok_dp += ln; continue
            if cur_tokens + ln > CAP_TOKENS:
                stop = True
                break
            seen_full.add(fb); seen_p128.add(pb)
            buf.extend(doc.tobytes())
            cur_tokens += ln; cur_docs += 1
            if cur_tokens >= 80_000_000:
                flush(); open_next()
        per_file.append({"idx": fi, "file": p1["files"][fi]["file"], "docs_pass1": int(n), "tokens_pass1": int(arr.size),
                         "dup_full_docs": f_df, "dup_p128_docs": f_dp, "overlap_full_docs": f_over_f, "overlap_p128_docs": f_over_p})
        totals["docs_pass1"] += n; totals["tokens_pass1"] += int(arr.size)
        totals["dup_full_docs"] += f_df; totals["dup_p128_docs"] += f_dp; totals["dup_full_tokens"] += tok_df; totals["dup_p128_tokens"] += tok_dp
        totals["overlap_full_docs"] += f_over_f; totals["overlap_p128_docs"] += f_over_p
        totals["overlap_full_tokens"] += tok_over_f; totals["overlap_p128_tokens"] += tok_over_p
        print("[%02d] p1 docs=%d dupF=%d dupP=%d ovF=%d ovP=%d kept_sofar=%d %.1fs" % (fi, n, f_df, f_dp, f_over_f, f_over_p, totals.get("kept_tokens", 0) + cur_tokens + sum(s["tokens"] for s in out_shards), time.time() - t0), flush=True)
    if cur_docs > 0:
        flush()
    totals["kept_tokens"] = sum(s["tokens"] for s in out_shards)
    totals["kept_docs"] = sum(s["docs"] for s in out_shards)
    totals["shards"] = len(out_shards)
    stats = {"totals": dict(totals), "group_overlap": group_stats, "shards": out_shards, "per_file": per_file,
             "cap_tokens": CAP_TOKENS, "stop_at_cap": bool(stop), "elapsed_secs": round(time.time() - t0, 1),
             "hash": "blake2b-128(token bytes excl EOS); p128 = first 128 tokens bytes",
             "old_index": meta}
    json.dump(stats, open(BUILD + "/pass2_stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({"totals": stats["totals"], "group_overlap": group_stats, "shards": out_shards}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
