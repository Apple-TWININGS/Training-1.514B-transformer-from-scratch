# -*- coding: utf-8 -*-
"""Final EOS/shape verification for encyclopedia bins (zhwiki + zh_edu)."""
import glob, json, os, sys, hashlib
import numpy as np

BUILD = "/root/autodl-tmp/corpus-knowledge-cpt/_enc_build"
BASE = "/root/autodl-tmp/corpus-knowledge-cpt/cpt_new/encyclopedia"


def check(files, stats, label):
    res = {"label": label, "files": [], "ok": True}
    tot_tokens = 0; tot_docs = 0
    for f in files:
        a = np.memmap(f, dtype="<u2", mode="r")
        n = int(a.size)
        nbytes = os.path.getsize(f)
        eos = np.flatnonzero(a == 1)
        ndocs = int(eos.size)
        # consecutive EOS?
        if ndocs > 1:
            cons = int(np.count_nonzero(np.diff(eos) == 1))
        else:
            cons = 0
        first_eos = int(eos[0]) if ndocs else -1
        last_eos = int(eos[-1]) if ndocs else -1
        n0 = int(np.count_nonzero(a == 0))
        n_gt3 = int(np.count_nonzero((a > 3) & (a < 65536)))
        chk = {
            "file": os.path.basename(f), "bytes": nbytes, "tokens": n, "eos_count": ndocs,
            "even_bytes": nbytes % 2 == 0, "last_token_is_eos": int(a[-1]) == 1 if n else False,
            "first_eos": first_eos, "last_eos": last_eos, "consecutive_eos": cons,
            "zero_tokens": n0, "empty_docs": bool(first_eos == 0 or cons > 0),
            "min_token": int(a.min()) if n else None, "max_token": int(a.max()) if n else None,
            "sha256_prefix16": hashlib.sha256(a[: min(n, 1_000_000)].tobytes()).hexdigest()[:16],
            "content_tokens": n - ndocs,
        }
        ok = (chk["even_bytes"] and chk["last_token_is_eos"] and cons == 0 and n0 == 0 and first_eos != 0)
        chk["ok"] = bool(ok)
        res["ok"] = res["ok"] and ok
        res["files"].append(chk)
        tot_tokens += n; tot_docs += ndocs
    res["total_tokens_incl_eos"] = tot_tokens
    res["total_docs"] = tot_docs
    res["total_content_tokens"] = tot_tokens - tot_docs
    exp_tokens = stats["final"]["tokens_incl_eos"]; exp_docs = stats["final"]["docs"]
    res["matches_stats"] = bool(tot_tokens == exp_tokens and tot_docs == exp_docs)
    res["expected_tokens"] = exp_tokens; res["expected_docs"] = exp_docs
    res["ok"] = res["ok"] and res["matches_stats"]
    return res


def main():
    out = {}
    for label, d, pat in (("zhwiki", BASE + "/zhwiki", "zhwiki-*.bin"), ("zh_edu", BASE + "/zh_edu", "zh_edu-*.bin")):
        files = sorted(glob.glob(os.path.join(d, pat)))
        if label == "zhwiki":
            stats = json.load(open(os.path.join(d, "_zhwiki_stats.json"), encoding="utf-8"))
        else:
            stats = json.load(open(os.path.join(d, "_zh_edu_stats.json"), encoding="utf-8"))
        out[label] = check(files, stats, label)
        print(label, "files", len(files), "ok", out[label]["ok"], "tokens", out[label]["total_tokens_incl_eos"],
              "docs", out[label]["total_docs"], "match_stats", out[label]["matches_stats"], flush=True)
        for f in out[label]["files"]:
            print("   ", f["file"], f["tokens"], f["eos_count"], "ok", f["ok"], "zero", f["zero_tokens"],
                  "max", f["max_token"], "cons", f["consecutive_eos"], flush=True)
    json.dump(out, open(BASE + "/_verify_final.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
