#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build full-doc / 128-token-prefix blake2b-128 hash indices for V17 mix, fixed2, and old used pools."""
import os, sys, json, glob, time, hashlib, gc
from concurrent.futures import ProcessPoolExecutor

import numpy as np

T = "/root/autodl-tmp"
KN = T + "/corpus-knowledge-cpt"
OUT = KN + "/_cwt_build/old_index"
os.makedirs(OUT, exist_ok=True)

USED_OLD = {
    "fixed2_wiki2": T + "/corpus-v2-full-v8ianneal-fixed2/new_encyclopedia_wiki2",
    "zhwiki_clean": T + "/zhwiki_clean",
    "fixed6_wiki_k12": T + "/corpus-v2-full-v8ianneal-fixed6/new_wiki_k12",
    "fixed2_new_zh_mnbvc": T + "/corpus-v2-full-v8ianneal-fixed2/new_zh_mnbvc",
    "v21_mnbvc_clean": T + "/corpus-v21/mnbvc_clean",
    "v22_mnbvc_clean": T + "/corpus-v22/mnbvc_clean",
    "v8i4_replay_math_clean": T + "/v8i4_replay_math_clean",
    "fixed2_new_foreign_math": T + "/corpus-v2-full-v8ianneal-fixed2/new_foreign_math",
    "code18d_replay_code": T + "/corpus-v2-full-v8ianneal-code18d/replay_code",
    "fixed6_replay_code": T + "/corpus-v2-full-v8ianneal-fixed6/replay_code",
    "v21_megamath": T + "/corpus-v21/megamath",
    "v22_annual_report": T + "/corpus-v22/annual_report",
    "v21_annual_report": T + "/corpus-v21/annual_report",
}


def build(task):
    group, name, files = task
    t0 = time.time()
    pref = os.path.join(OUT, "%s__%s" % (group, name))
    F = []; P = []; nd = 0; nt = 0
    for f in files:
        try:
            if os.path.getsize(f) < 4:
                continue
            a = np.memmap(f, dtype="<u2", mode="r")
        except Exception:
            continue
        eos = np.flatnonzero(a == 1)
        prev = 0
        for en in eos.tolist():
            st = prev; prev = en + 1
            if en <= st:
                continue
            raw = a[st:en].tobytes()
            F.append(hashlib.blake2b(raw, digest_size=16).digest())
            P.append(hashlib.blake2b(raw[:256], digest_size=16).digest())
            nd += 1; nt += (en - st)
        del a
    F = np.sort(np.array(F, dtype="V16")) if F else np.zeros(0, dtype="V16")
    P = np.sort(np.array(P, dtype="V16")) if P else np.zeros(0, dtype="V16")
    np.save(pref + ".full.npy", F)
    np.save(pref + ".p128.npy", P)
    print("[%s] %-24s files=%d docs=%d tokens=%d full_uniq=%d secs=%.1f" % (group, name, len(files), nd, nt, len(np.unique(F)), time.time() - t0), flush=True)
    return {"group": group, "name": name, "files": len(files), "docs": nd, "tokens": nt, "unique_full": int(len(np.unique(F))), "secs": round(time.time() - t0, 1)}


def main():
    tasks = []
    # v17 mix
    mix = KN + "/cpt_v17_mix"
    m17 = json.load(open(mix + "/manifest.json", encoding="utf-8"))
    for prof, p in m17["profiles"].items():
        files = [os.path.join(mix, s["file"]) for s in p["shards"]]
        tasks.append(("v17", prof, files))
    # fixed2
    f2 = T + "/corpus-v2-full-v8ianneal-fixed2"
    m2 = json.load(open(f2 + "/manifest.json", encoding="utf-8"))
    for prof, p in m2["profiles"].items():
        files = []
        for s in p["shards"]:
            b = os.path.basename(s["file"])
            for cand in (os.path.join(f2, prof, b), os.path.join(f2, s["file"]), os.path.join(f2, prof, s["file"])):
                if os.path.exists(cand):
                    files.append(cand); break
        tasks.append(("fixed2", prof, files))
    # old used lists
    for name, d in USED_OLD.items():
        files = sorted(f for f in glob.glob(d + "/*.bin") if os.path.exists(f) and os.path.getsize(f) > 4)
        if not files:
            print("SKIP old", name, d, "no bin", flush=True)
            continue
        tasks.append(("old", name, files))
    print("tasks", len(tasks), flush=True)
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for r in ex.map(build, tasks):
            results.append(r)
    json.dump(results, open(OUT + "/per_profile.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("built %d profiles in %.1fs" % (len(results), time.time() - t0), flush=True)

    # -------- merge per group & union --------
    groups = {}
    for group in ("v17", "fixed2", "old"):
        fs = []; ps = []; docs = 0; toks = 0
        for r in results:
            if r["group"] != group:
                continue
            pref = os.path.join(OUT, "%s__%s" % (group, r["name"]))
            fs.append(np.load(pref + ".full.npy")); ps.append(np.load(pref + ".p128.npy"))
            docs += r["docs"]; toks += r["tokens"]
        if fs:
            F = np.sort(np.concatenate(fs)); P = np.sort(np.concatenate(ps))
            np.save(os.path.join(OUT, "group_%s.full.npy" % group), F)
            np.save(os.path.join(OUT, "group_%s.p128.npy" % group), P)
            groups[group] = {"docs": docs, "tokens": toks, "full_entries": int(F.size), "p128_entries": int(P.size),
                             "unique_full": int(len(np.unique(F)))}
            print("GROUP", group, groups[group], flush=True)
            del fs, ps, F, P; gc.collect()
    # union
    allF = []; allP = []
    for group in groups:
        allF.append(np.load(os.path.join(OUT, "group_%s.full.npy" % group)))
        allP.append(np.load(os.path.join(OUT, "group_%s.p128.npy" % group)))
    UF = np.sort(np.concatenate(allF)); UP = np.sort(np.concatenate(allP))
    np.save(os.path.join(OUT, "union.full.npy"), UF); np.save(os.path.join(OUT, "union.p128.npy"), UP)
    meta = {"groups": groups, "union": {"full_entries": int(UF.size), "p128_entries": int(UP.size)},
            "note": "hash = blake2b-128(token bytes excl EOS); p128 = first 128 tokens bytes; sorted V16 arrays"}
    json.dump(meta, open(os.path.join(OUT, "index_meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("UNION", meta["union"], flush=True)


if __name__ == "__main__":
    main()
