# -*- coding: utf-8 -*-
"""chinese-fineweb-edu-v2 build on 002.

usage:
  zh_edu_build.py clean      # parquet -> clean/filter (pool) -> edu_s1/kept_part-*.jsonl.gz
  zh_edu_build.py tokenize   # kept jsonl -> tokenize + dedup -> final bins + stats + QA sample
"""
import glob
import gzip
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import get_context

import numpy as np
from tokenizers import Tokenizer

BUILD = "/root/autodl-tmp/corpus-knowledge-cpt/_enc_build"
S1 = BUILD + "/edu_s1"
SRC_DIR = "/root/autodl-tmp/new_src/zh_edu_v2"
OUT = "/root/autodl-tmp/corpus-knowledge-cpt/cpt_new/encyclopedia/zh_edu"
IDX_OLD = "/root/autodl-tmp/corpus-knowledge-cpt/_cwt_build/old_index"
IDX_NEW = BUILD + "/new_index"
os.makedirs(S1, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

SHARDS = [os.path.join(SRC_DIR, "00000.parquet"), os.path.join(SRC_DIR, "00001.parquet")]
SHARD_TOKENS = 60_000_000
CAP_TOKENS = 600_000_000
MIN_TOKENS = 80
QA_TARGET = 320

sys.path.insert(0, BUILD)


def _worker_init():
    global Z
    import zh_edu_clean as Z


def _clean_batch(batch):
    import zh_edu_clean as Z
    out = []
    for idx, source, score, text in batch:
        try:
            t, info = Z.preclean(text or "")
            f = Z.analyze(t)
            reason = Z.gate(f)
        except Exception as e:  # noqa
            out.append(("D", "clean_error", "", 0))
            continue
        if reason:
            out.append(("D", reason, (text or "")[:260].replace("\n", " "), len(t)))
        else:
            out.append(("K", t, {"idx": idx, "source": source, "score": score,
                                 "raw_len": len(text or ""), "clean_len": len(t),
                                 "cjk": f["cjk"], "cjk_latin_ratio": f["cjk_latin_ratio"],
                                 "ad3": f["ad3"], "nav3": f["nav3"], "seo3": f["seo3"],
                                 "tmpl": f["tmpl"], "dup_line_ratio": f["dup_line_ratio"]}))
    return out


def phase_clean():
    import pyarrow.parquet as pq
    t0 = time.time()
    reasons = Counter()
    bysrc = defaultdict(Counter)
    bysrc_totals = Counter()
    bysrc_score = Counter()
    src_chars = Counter()
    keep_chars = Counter()
    keep_score = Counter()
    drop_samples = defaultdict(list)
    MAXS = 30
    total_rows = 0
    total_chars = 0
    kept_total = 0
    score_hist = Counter()
    part_idx = 0
    fh = None
    part_kept = 0
    PART_SIZE = 100_000

    def open_part():
        nonlocal fh, part_idx
        fh = gzip.open(os.path.join(S1, "kept_part-%03d.jsonl.gz" % part_idx), "wt", encoding="utf-8", compresslevel=1)
        part_idx += 1

    open_part()
    ctx = get_context("fork")
    pool = ctx.Pool(processes=64, initializer=_worker_init)
    BATCH = 512
    for shard_i, spath in enumerate(SHARDS):
        pf = pq.ParquetFile(spath)
        for bi, b in enumerate(pf.iter_batches(batch_size=BATCH, columns=["text", "score", "source", "__index__"])):
            tl = b.column(0).to_pylist(); sl = b.column(1).to_pylist(); sr = b.column(2).to_pylist(); il = b.column(3).to_pylist()
            batch = list(zip(il, sr, sl, tl))
            n = len(batch)
            total_rows += n
            for i in range(n):
                s = sr[i]; total_chars += len(tl[i] or ""); bysrc_totals[s] += 1
                src_chars[s] += len(tl[i] or "")
                bysrc_score[s] += sl[i]
                score_hist[round(sl[i], 2)] += 1
            res = pool.map(_clean_batch, [batch], chunksize=1)[0]
            # align stats by index
            for j, r in enumerate(res):
                s = sr[j]; sc = sl[j]
                if r[0] == "D":
                    reasons[r[1]] += 1
                    bysrc[s][r[1]] += 1
                    if len(drop_samples[r[1]]) < MAXS:
                        drop_samples[r[1]].append({"source": s, "score": round(sc, 4), "reason": r[1], "sample": r[2]})
                else:
                    meta = r[2]
                    fh.write(json.dumps({"idx": meta["idx"], "source": s, "score": sc, "text": r[1],
                                         "raw_len": meta["raw_len"], "clean_len": meta["clean_len"],
                                         "cjk": meta["cjk"], "t": meta["cjk_latin_ratio"]}, ensure_ascii=False, separators=(",", ":")) + "\n")
                    kept_total += 1; part_kept += 1
                    keep_chars[s] += meta["clean_len"]; keep_score[s] += sc; keep_score["__n__"] += 1
            if part_kept >= PART_SIZE:
                fh.close(); open_part(); part_kept = 0
            if bi % 50 == 0:
                print(f"[clean] shard{shard_i} rg_batch={bi}/{pf.metadata.num_row_groups} rows={total_rows} kept={kept_total} elapsed={time.time()-t0:.0f}s", flush=True)
    pool.close(); pool.join()
    fh.close()
    by_source = {}
    for s in bysrc_totals:
        n = bysrc_totals[s]
        drops = dict(bysrc[s])
        k = n - sum(drops.values())
        by_source[s] = {"total": n, "kept": k, "drop": drops,
                        "keep_rate": round(k / max(n, 1), 4),
                        "raw_chars": src_chars[s], "kept_chars": keep_chars[s],
                        "mean_score_all": round(bysrc_score[s] / max(n, 1), 4),
                        "mean_score_kept": round((keep_score[s] / keep_score["__n__"]), 4) if keep_score["__n__"] else 0}
    stats = {
        "source_files": SHARDS,
        "rows_total": total_rows, "chars_total": total_chars,
        "kept_rows": kept_total, "kept_chars": sum(keep_chars.values()),
        "keep_rate_docs": round(kept_total / max(total_rows, 1), 4),
        "drop_reasons": dict(reasons.most_common()),
        "drop_total": sum(reasons.values()),
        "by_source": by_source,
        "score_hist": dict(sorted(score_hist.items())),
        "criteria": {"min_chars": 300, "max_chars": 120000, "min_cjk": 100, "min_cjk_latin_ratio": 0.45,
                     "min_cjk_nonws": 0.25, "max_digit_ratio": 0.30,
                     "ad_seo": "ad3>=2 or (ad3>=1 and len<1200)",
                     "nav": "nav3>=3 or (nav3>=2 and len<1500)",
                     "seo": "seo3>=3 or (seo3>=2 and len<1500) or (seo3>=1 and seo1>=8)",
                     "template": "tmpl>=2 or (tmpl>=1 and len<1200)",
                     "garble": "fffd>=2 or moji>=2",
                     "dup_internal": "dup_line_ratio>=0.30 or dup_sent_ratio>=0.35",
                     "low_entropy": "char8_uniq<0.35", "toc": "toc_line_ratio>=0.5 and lines>=8"},
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(stats, open(os.path.join(S1, "clean_stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({k: v[:MAXS] for k, v in drop_samples.items()}, open(os.path.join(S1, "drop_samples.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("DONE clean", json.dumps({k: stats[k] for k in ("rows_total", "chars_total", "kept_rows", "kept_chars", "keep_rate_docs", "drop_reasons", "elapsed_s")}, ensure_ascii=False), flush=True)


def in_sorted(arr, x):
    if arr is None or len(arr) == 0 or len(x) == 0:
        return np.zeros(len(x), dtype=bool)
    pos = np.searchsorted(arr, x)
    pos = np.clip(pos, 0, len(arr) - 1)
    return arr[pos] == x


def phase_tokenize():
    t0 = time.time()
    tok = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
    Uf = np.load(IDX_OLD + "/union.full.npy", mmap_mode="r")
    Up = np.load(IDX_OLD + "/union.p128.npy", mmap_mode="r")
    targets = {"used_union_V17_fixed2_old": (Uf, Up)}
    for name in ("cpt_extra", "cwt", "english", "reasoning", "zhwiki"):
        fp = os.path.join(IDX_NEW, name + ".full.npy")
        pp = os.path.join(IDX_NEW, name + ".p128.npy")
        if os.path.exists(fp) and os.path.exists(pp):
            targets[name] = (np.load(fp, mmap_mode="r"), np.load(pp, mmap_mode="r"))
        else:
            print("WARN target missing", name, flush=True)
    print("[tok] index sizes:", {k: (int(v[0].size), int(v[1].size)) for k, v in targets.items()}, flush=True)

    C = Counter()
    hit = {k: Counter() for k in targets}
    bysrc = defaultdict(Counter)
    bysrc_kept_chars = Counter()
    drop_tokens = Counter()
    shards = []
    buf = []
    cur_tokens = 0
    cur_docs = 0
    shard_idx = 0
    fh = None
    fpath = None

    def open_shard():
        nonlocal fh, fpath
        fpath = os.path.join(OUT, "zh_edu-%03d.bin.part" % shard_idx)
        fh = open(fpath, "wb")

    def flush_shard():
        nonlocal buf, cur_tokens, cur_docs, fh, fpath, shard_idx
        if cur_docs == 0:
            return
        fh.write(b"".join(buf)); fh.close()
        final = fpath[:-5]
        os.replace(fpath, final)
        shards.append({"file": os.path.basename(final), "tokens": cur_tokens, "docs": cur_docs})
        print("  wrote", shards[-1], flush=True)
        buf = []; cur_tokens = 0; cur_docs = 0; shard_idx += 1
        open_shard()

    open_shard()
    seen_full = set(); seen_p128 = set()
    qa_res = []; qa_rng = random.Random(20261221)
    kept_lens = []
    stop_all = False
    files = sorted(glob.glob(S1 + "/kept_part-*.jsonl.gz"))
    shuf_files = sorted(glob.glob(S1 + "/shuf/shuf_part-*.jsonl.gz"))
    if shuf_files:
        files = shuf_files
        print("[tok] using shuffled files:", len(files), flush=True)
    for fi, fp in enumerate(files):
        if stop_all:
            break
        nfile = 0
        with gzip.open(fp, "rt", encoding="utf-8") as f:
            while True:
                lines = []
                for _ in range(512):
                    ln = f.readline()
                    if not ln:
                        break
                    lines.append(ln)
                if not lines:
                    break
                recs = [json.loads(x) for x in lines]
                texts = [r["text"] for r in recs]
                srcs = [r["source"] for r in recs]
                encs = tok.encode_batch(texts, add_special_tokens=False)
                n = len(recs)
                hf_l = []; hp_l = []; lens = []
                for e in encs:
                    ids = e.ids
                    lens.append(len(ids))
                    b = np.asarray(ids, dtype="<u2").tobytes()
                    hf_l.append(hashlib.blake2b(b, digest_size=16).digest())
                    hp_l.append(hashlib.blake2b(b[:256], digest_size=16).digest())
                HF = np.array(hf_l, dtype="V16"); HP = np.array(hp_l, dtype="V16")
                masks = {}
                for k, (af, ap) in targets.items():
                    mf = in_sorted(af, HF); mp = in_sorted(ap, HP)
                    masks[k] = (mf, mp)
                    hit[k]["full_docs"] += int(mf.sum()); hit[k]["p128_docs"] += int(mp.sum())
                    hit[k]["full_tokens"] += int(sum(lens[i] for i in np.flatnonzero(mf)))
                    hit[k]["p128_tokens"] += int(sum(lens[i] for i in np.flatnonzero(mp)))
                for i in range(n):
                    nfile += 1
                    C["checked_docs"] += 1; C["checked_tokens"] += lens[i]
                    s = srcs[i]
                    if masks["used_union_V17_fixed2_old"][0][i]:
                        C["drop_old_full_docs"] += 1; drop_tokens["old_full"] += lens[i]; bysrc[s]["drop_old_full"] += 1; continue
                    if masks["used_union_V17_fixed2_old"][1][i]:
                        C["drop_old_p128_docs"] += 1; drop_tokens["old_p128"] += lens[i]; bysrc[s]["drop_old_p128"] += 1; continue
                    # new-target hits (any of cpt_extra/cwt/english/zhwiki)
                    newfull = any(masks[k][0][i] for k in targets if k != "used_union_V17_fixed2_old")
                    newp = any(masks[k][1][i] for k in targets if k != "used_union_V17_fixed2_old")
                    if newfull:
                        C["drop_newtarget_full_docs"] += 1; drop_tokens["newtarget_full"] += lens[i]; bysrc[s]["drop_newtarget_full"] += 1; continue
                    if newp:
                        C["drop_newtarget_p128_docs"] += 1; drop_tokens["newtarget_p128"] += lens[i]; bysrc[s]["drop_newtarget_p128"] += 1; continue
                    fb = HF[i].tobytes(); pb = HP[i].tobytes()
                    if fb in seen_full:
                        C["drop_self_full_docs"] += 1; drop_tokens["self_full"] += lens[i]; bysrc[s]["drop_self_full"] += 1; continue
                    if pb in seen_p128:
                        C["drop_self_p128_docs"] += 1; drop_tokens["self_p128"] += lens[i]; bysrc[s]["drop_self_p128"] += 1; continue
                    ntok = lens[i] + 1
                    if ntok < MIN_TOKENS:
                        C["drop_short_tokens_docs"] += 1; drop_tokens["short_tokens"] += ntok; bysrc[s]["drop_short_tokens"] += 1; continue
                    if cur_tokens + ntok > CAP_TOKENS and cur_tokens > 0:
                        stop_all = True; C["cap_reached"] = 1; break
                    seen_full.add(fb); seen_p128.add(pb)
                    arr = np.asarray(encs[i].ids + [1], dtype="<u2")
                    buf.append(arr.tobytes())
                    cur_tokens += ntok; cur_docs += 1
                    C["kept_docs"] += 1; C["kept_tokens"] += ntok
                    kept_lens.append(ntok)
                    bysrc[s]["kept_docs"] += 1; bysrc[s]["kept_tokens"] += ntok
                    bysrc_kept_chars[s] += len(texts[i])
                    qa_rec = {"idx": recs[i]["idx"], "source": s, "score": recs[i]["score"],
                              "ntok": ntok, "chars": len(texts[i]), "text": texts[i]}
                    if len(qa_res) < QA_TARGET:
                        qa_res.append(qa_rec)
                    else:
                        ji = qa_rng.randrange(C["kept_docs"])
                        if ji < QA_TARGET:
                            qa_res[ji] = qa_rec
                    if cur_tokens >= SHARD_TOKENS or cur_docs >= 200_000:
                        flush_shard()
                if stop_all:
                    break
        print(f"[tok] file {fi+1}/{len(files)} +{nfile} kept_docs={C['kept_docs']} kept_tokens={C['kept_tokens']} elapsed={time.time()-t0:.0f}s", flush=True)
    flush_shard()
    if fh is not None and not fh.closed:
        fh.close()
    arrl = np.array(kept_lens, dtype=np.int32)
    stats = {
        "source_files": SHARDS,
        "tokenizer": "/root/autodl-tmp/tokenizer65k/tokenizer.json", "eos": 1,
        "hash": "blake2b-128(token bytes excl EOS); p128=first 128 tokens bytes",
        "dedup_targets": {k: {"full_entries": int(v[0].size), "p128_entries": int(v[1].size)} for k, v in targets.items()},
        "counters": dict(C), "drop_tokens": dict(drop_tokens),
        "hits": {k: dict(v) for k, v in hit.items()},
        "by_source": {s: dict(v) for s, v in bysrc.items()},
        "final": {"docs": int(C["kept_docs"]), "tokens_incl_eos": int(C["kept_tokens"]),
                  "content_tokens": int(C["kept_tokens"] - C["kept_docs"]), "shards": shards,
                  "len_p10": int(np.percentile(arrl, 10)) if arrl.size else 0,
                  "len_p50": int(np.percentile(arrl, 50)) if arrl.size else 0,
                  "len_p90": int(np.percentile(arrl, 90)) if arrl.size else 0,
                  "len_mean": float(arrl.mean()) if arrl.size else 0,
                  "len_max": int(arrl.max()) if arrl.size else 0},
        "caps": {"cap_tokens": CAP_TOKENS, "shard_tokens": SHARD_TOKENS, "min_tokens": MIN_TOKENS},
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(stats, open(OUT + "/_zh_edu_stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(qa_res, open(BUILD + "/edu_s2_qa_kept.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("DONE tok", json.dumps(stats["counters"], ensure_ascii=False), flush=True)
    print("FINAL", json.dumps({k: v for k, v in stats["final"].items() if k != "shards"}), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "clean":
        phase_clean()
    else:
        phase_tokenize()
