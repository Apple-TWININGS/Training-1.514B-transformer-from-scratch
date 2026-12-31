# -*- coding: utf-8 -*-
"""Build full/p128 blake2b-128 doc-hash indexes for the NEW target corpora
(cpt_extra, cwt, english, zhwiki) used by zh_edu dedup."""
import glob, hashlib, json, os, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

BUILD = "/root/autodl-tmp/corpus-knowledge-cpt/_enc_build"
IDX = BUILD + "/new_index"
os.makedirs(IDX, exist_ok=True)
KN = "/root/autodl-tmp/corpus-knowledge-cpt"

TARGETS = {
    "cpt_extra": sorted(glob.glob(KN + "/cpt_extra/**/*.bin", recursive=True)),
    "cwt": sorted(glob.glob(KN + "/cpt_new/cwt/*.bin")),
    "english": sorted(glob.glob(KN + "/cpt_new/english/*.bin")),
    "reasoning": sorted(glob.glob(KN + "/cpt_new/reasoning/*.bin")),
    "zhwiki": sorted(glob.glob(KN + "/cpt_new/encyclopedia/zhwiki/*.bin")),
}
TARGETS = {k: [f for f in v if os.path.isfile(f) and os.path.getsize(f) > 4] for k, v in TARGETS.items()}


def work(f):
    a = np.memmap(f, dtype="<u2", mode="r")
    eos = np.flatnonzero(a == 1)
    F = []; P = []; nd = 0; nt = 0
    prev = 0
    for en in eos.tolist():
        st = prev; prev = en + 1
        if en <= st:
            continue
        raw = a[st:en].tobytes()
        F.append(hashlib.blake2b(raw, digest_size=16).digest())
        P.append(hashlib.blake2b(raw[:256], digest_size=16).digest())
        nd += 1; nt += (en - st)
    return f, nd, nt, F, P


def main():
    t0 = time.time()
    meta = {}
    for name, files in TARGETS.items():
        if not files:
            print("SKIP empty", name, flush=True)
            continue
        Fs = []; Ps = []; docs = 0; toks = 0
        with ProcessPoolExecutor(max_workers=min(16, max(1, len(files)))) as ex:
            for f, nd, nt, F, P in ex.map(work, files):
                Fs.append(np.array(F, dtype="V16")); Ps.append(np.array(P, dtype="V16"))
                docs += nd; toks += nt
        F = np.sort(np.concatenate(Fs)) if Fs else np.zeros(0, dtype="V16")
        P = np.sort(np.concatenate(Ps)) if Ps else np.zeros(0, dtype="V16")
        np.save(os.path.join(IDX, name + ".full.npy"), F)
        np.save(os.path.join(IDX, name + ".p128.npy"), P)
        meta[name] = {"files": len(files), "docs": docs, "tokens": toks,
                      "full_entries": int(F.size), "p128_entries": int(P.size), "files_list": [os.path.basename(x) for x in files]}
        print(name, meta[name]["docs"], meta[name]["tokens"], "entries", F.size, "secs", round(time.time() - t0, 1), flush=True)
    json.dump(meta, open(os.path.join(IDX, "meta.json"), "w"), ensure_ascii=False, indent=1)
    print("DONE", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
