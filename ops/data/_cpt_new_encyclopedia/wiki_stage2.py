# -*- coding: utf-8 -*-
"""zhwiki stage 2: tokenize + dedup (full / 128-prefix / lead fingerprint) + write tokens + QA sample."""
import gzip
import glob
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from tokenizers import Tokenizer

BUILD = "/root/autodl-tmp/corpus-knowledge-cpt/_enc_build"
S1 = BUILD + "/wiki_s1"
IDX = "/root/autodl-tmp/corpus-knowledge-cpt/_cwt_build/old_index"
OUT = "/root/autodl-tmp/corpus-knowledge-cpt/cpt_new/encyclopedia/zhwiki"
os.makedirs(OUT, exist_ok=True)
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"

CAP_TOKENS = 800_000_000        # hard cap (deliver up to 0.8B); target is 0.3-0.6B
SHARD_TOKENS = 60_000_000
MIN_FINAL_TOKENS = 80
QA_TARGET = 320

sys.path.insert(0, BUILD)
from wiki_clean_v2 import polish_text  # noqa

NORM_RE = re.compile(r"[^0-9A-Za-z\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def in_sorted(arr, x):
    if arr is None or len(arr) == 0 or len(x) == 0:
        return np.zeros(len(x), dtype=bool)
    pos = np.searchsorted(arr, x)
    pos = np.clip(pos, 0, len(arr) - 1)
    return arr[pos] == x


def main():
    t0 = time.time()
    tok = Tokenizer.from_file(TOK)

    Uf = np.load(IDX + "/union.full.npy", mmap_mode="r")
    Up = np.load(IDX + "/union.p128.npy", mmap_mode="r")
    groups = {}
    for g in ("v17", "fixed2", "old"):
        groups[g] = (np.load(f"{IDX}/group_{g}.full.npy", mmap_mode="r"),
                     np.load(f"{IDX}/group_{g}.p128.npy", mmap_mode="r"))
    profiles = {
        "v17__wiki": (np.load(IDX + "/v17__wiki.full.npy", mmap_mode="r"), np.load(IDX + "/v17__wiki.p128.npy", mmap_mode="r")),
        "old__fixed2_wiki2": (np.load(IDX + "/old__fixed2_wiki2.full.npy", mmap_mode="r"), np.load(IDX + "/old__fixed2_wiki2.p128.npy", mmap_mode="r")),
        "old__zhwiki_clean": (np.load(IDX + "/old__zhwiki_clean.full.npy", mmap_mode="r"), np.load(IDX + "/old__zhwiki_clean.p128.npy", mmap_mode="r")),
        "old__fixed6_wiki_k12": (np.load(IDX + "/old__fixed6_wiki_k12.full.npy", mmap_mode="r"), np.load(IDX + "/old__fixed6_wiki_k12.p128.npy", mmap_mode="r")),
    }
    for extra in ("fixed2__new_encyclopedia.full.npy", "fixed2__new_encyclopedia.p128.npy"):
        if not os.path.exists(IDX + "/" + extra):
            print("NOTE missing", extra)
    lead = np.load(BUILD + "/old_wiki_lead.npy")
    print(f"[s2] indices loaded: union {Uf.size}/{Up.size} lead {lead.size} ({time.time()-t0:.0f}s)", flush=True)

    stats = {
        "source_xml": "/root/autodl-tmp/new_src/zhwiki_latest/zhwiki-20261201-pages-articles.xml.bz2",
        "tokenizer": TOK,
        "eos": 1,
        "hash": "blake2b-128(token bytes excl EOS); p128=first 128 tokens bytes",
        "dedup_reference": {
            "union": {"full_entries": int(Uf.size), "p128_entries": int(Up.size)},
            "groups": ["v17", "fixed2", "old"],
            "profiles_breakdown": ["v17__wiki", "old__fixed2_wiki2", "old__zhwiki_clean", "old__fixed6_wiki_k12"],
            "lead_fingerprint": "old raw zhwiki_clean, first 64 CJK/alnum chars of decoded lead",
            "lead_entries": int(lead.size),
        },
        "caps": {"cap_tokens": CAP_TOKENS, "shard_tokens": SHARD_TOKENS, "min_final_tokens": MIN_FINAL_TOKENS},
        "counters": {},
    }
    C = Counter()
    ghits = {g: Counter() for g in groups}
    phits = {k: Counter() for k in profiles}
    drop_reason_tokens = Counter()

    # output shard state
    shards = []
    buf = []
    cur_tokens = 0
    cur_docs = 0
    shard_idx = 0
    fh = None
    fpath = None

    def open_shard():
        nonlocal fh, fpath
        fpath = os.path.join(OUT, "zhwiki-20261201-%03d.bin.part" % shard_idx)
        fh = open(fpath, "wb")

    def flush_shard():
        nonlocal buf, cur_tokens, cur_docs, fh, fpath, shard_idx
        if cur_docs == 0:
            return
        fh.write(b"".join(buf))
        fh.close()
        final = fpath[:-5]
        os.replace(fpath, final)
        shards.append({"file": os.path.basename(final), "tokens": cur_tokens, "docs": cur_docs})
        print("  wrote", shards[-1], flush=True)
        buf = []; cur_tokens = 0; cur_docs = 0; shard_idx += 1
        open_shard()

    open_shard()

    files = sorted(glob.glob(S1 + "/kept_part-*.jsonl.gz"))
    kept_lens = []
    qa_res = []
    qa_rng = random.Random(20261221)
    total_final_docs = 0
    max_doc_tokens = 0
    stop_all = False
    for fi, fp in enumerate(files):
        if stop_all:
            break
        n_file = 0
        with gzip.open(fp, "rt", encoding="utf-8") as f:
            while True:
                lines = []
                for _ in range(1024):
                    ln = f.readline()
                    if not ln:
                        break
                    lines.append(ln)
                if not lines:
                    break
                recs = [json.loads(x) for x in lines]
                pres = [r["pre"] for r in recs]
                titles = [r["title"] for r in recs]
                # encode pre for dedup
                encs = tok.encode_batch(pres, add_special_tokens=False)
                pre_lens = [len(e.ids) for e in encs]
                fh_arr = []
                ph_arr = []
                for e in encs:
                    b = np.asarray(e.ids, dtype="<u2").tobytes()
                    fh_arr.append(hashlib.blake2b(b, digest_size=16).digest())
                    ph_arr.append(hashlib.blake2b(b[:256], digest_size=16).digest())
                HF = np.array(fh_arr, dtype="V16")
                HP = np.array(ph_arr, dtype="V16")
                uf = in_sorted(Uf, HF)
                up = in_sorted(Up, HP)
                gmasks = {}
                for g in groups:
                    gf = in_sorted(groups[g][0], HF)
                    gp = in_sorted(groups[g][1], HP)
                    gmasks[g] = (gf, gp)
                    ghits[g]["full_docs"] += int(gf.sum())
                    ghits[g]["p128_docs"] += int(gp.sum())
                    ghits[g]["full_tokens"] += int(sum(pre_lens[i] for i in np.flatnonzero(gf)))
                    ghits[g]["p128_tokens"] += int(sum(pre_lens[i] for i in np.flatnonzero(gp)))
                pmasks = {}
                for k in profiles:
                    pf = in_sorted(profiles[k][0], HF)
                    pp = in_sorted(profiles[k][1], HP)
                    pmasks[k] = (pf, pp)
                    phits[k]["full_docs"] += int(pf.sum())
                    phits[k]["p128_docs"] += int(pp.sum())
                    phits[k]["full_tokens"] += int(sum(pre_lens[i] for i in np.flatnonzero(pf)))
                    phits[k]["p128_tokens"] += int(sum(pre_lens[i] for i in np.flatnonzero(pp)))
                lead_hashes = []
                for pre in pres:
                    s = NORM_RE.sub("", pre[:800])[:64]
                    lead_hashes.append(hashlib.blake2b(s.encode("utf-8"), digest_size=16).digest())
                LH = np.array(lead_hashes, dtype="V16")
                lh = in_sorted(lead, LH)

                # classify
                keep_idx = []
                for i in range(len(recs)):
                    n_file += 1
                    C["checked_docs"] += 1
                    C["checked_pre_tokens"] += pre_lens[i]
                    if uf[i]:
                        C["drop_dup_full_docs"] += 1; drop_reason_tokens["dup_full"] += pre_lens[i]; continue
                    if up[i]:
                        C["drop_dup_p128_docs"] += 1; drop_reason_tokens["dup_p128"] += pre_lens[i]; continue
                    if lh[i]:
                        C["drop_dup_lead_docs"] += 1; drop_reason_tokens["dup_lead"] += pre_lens[i]; continue
                    keep_idx.append(i)
                if not keep_idx:
                    continue
                finals = []
                for i in keep_idx:
                    body = polish_text(pres[i])
                    finals.append(titles[i].strip() + "\n" + body)
                fencs = tok.encode_batch(finals, add_special_tokens=False)
                for j, i in enumerate(keep_idx):
                    ids = fencs[j].ids
                    ntok = len(ids) + 1
                    if ntok < MIN_FINAL_TOKENS:
                        C["drop_short_tokens_docs"] += 1; drop_reason_tokens["short_tokens"] += ntok; continue
                    body = finals[j].split("\n", 1)[1] if "\n" in finals[j] else finals[j]
                    if ("包括：。" in body and "的时区为" in body) or body.count("包括：。") >= 1 and body.count("面积，") >= 1:
                        C["drop_template_gap_docs"] += 1; drop_reason_tokens["template_gap"] += ntok; continue
                    if max_doc_tokens and ntok > max_doc_tokens:
                        C["drop_too_long_tokens_docs"] += 1; drop_reason_tokens["too_long_tokens"] += ntok; continue
                    if cur_tokens + ntok > CAP_TOKENS and cur_tokens > 0:
                        stop_all = True
                        C["cap_reached"] = 1
                        break
                    arr = np.asarray(ids + [1], dtype="<u2")
                    buf.append(arr.tobytes())
                    cur_tokens += ntok; cur_docs += 1
                    C["kept_docs"] += 1; C["kept_tokens"] += ntok
                    kept_lens.append(ntok)
                    total_final_docs += 1
                    # QA sample: reservoir sampling (uniform over kept docs)
                    qa_rec = {"id": recs[i].get("id"), "title": titles[i], "ntok": ntok,
                              "pre_chars": len(pres[i]), "final_chars": len(finals[j]),
                              "list_ratio": recs[i].get("list_ratio"),
                              "text": finals[j]}
                    if len(qa_res) < QA_TARGET:
                        qa_res.append(qa_rec)
                    else:
                        ji = qa_rng.randrange(total_final_docs)
                        if ji < QA_TARGET:
                            qa_res[ji] = qa_rec
                    if cur_tokens >= SHARD_TOKENS or cur_docs >= 200_000:
                        flush_shard()
                if stop_all:
                    break
        print(f"[s2] file {fi+1}/{len(files)} {os.path.basename(fp)} +{n_file} docs "
              f"kept_docs={C['kept_docs']} kept_tokens={C['kept_tokens']} elapsed={time.time()-t0:.0f}s", flush=True)
    flush_shard()
    if fh is not None and not fh.closed:
        fh.close()

    arrl = np.array(kept_lens, dtype=np.int32)
    stats["counters"] = dict(C)
    stats["drop_reason_tokens"] = dict(drop_reason_tokens)
    stats["group_hits"] = {g: dict(v) for g, v in ghits.items()}
    stats["profile_hits"] = {k: dict(v) for k, v in phits.items()}
    stats["final"] = {
        "docs": int(C["kept_docs"]),
        "tokens_incl_eos": int(C["kept_tokens"]),
        "content_tokens": int(C["kept_tokens"] - C["kept_docs"]),
        "shards": shards,
        "len_p10": int(np.percentile(arrl, 10)) if arrl.size else 0,
        "len_p50": int(np.percentile(arrl, 50)) if arrl.size else 0,
        "len_p90": int(np.percentile(arrl, 90)) if arrl.size else 0,
        "len_mean": float(arrl.mean()) if arrl.size else 0,
        "len_max": int(arrl.max()) if arrl.size else 0,
        "tokens_source": "tokens_incl_eos = uint16 count incl EOS=1; content = tokens - docs",
    }
    stats["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(stats, open(OUT + "/_zhwiki_stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(qa_res, open(BUILD + "/wiki_s2_qa_kept.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("DONE", json.dumps(stats["counters"], ensure_ascii=False), flush=True)
    print("FINAL", json.dumps({k: v for k, v in stats["final"].items() if k != "shards"}), flush=True)


if __name__ == "__main__":
    main()
