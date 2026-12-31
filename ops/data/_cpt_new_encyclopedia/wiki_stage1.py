# -*- coding: utf-8 -*-
"""zhwiki 20261201 stage 1: stream bz2 XML -> clean + filter -> kept jsonl.gz + drop stats/samples."""
import bz2
import gzip
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from multiprocessing import get_context

sys.path.insert(0, "/root/autodl-tmp/corpus-knowledge-cpt/_enc_build")
from wiki_clean_v2 import (clean_raw_to_pre, cjk_stats, DISAMBIG_RAW_RE, LIST_PREFIX_RE)

BUILD = "/root/autodl-tmp/corpus-knowledge-cpt/_enc_build"
OUT = BUILD + "/wiki_s1"
os.makedirs(OUT, exist_ok=True)
XML = "/root/autodl-tmp/new_src/zhwiki_latest/zhwiki-20261201-pages-articles.xml.bz2"

MIN_CHARS = 250
MIN_CJK_CHARS = 100
MIN_CJK_RATIO = 0.20
MAX_CHARS = 250_000
MIN_LIST_LINES = 12
MAX_LIST_RATIO = 0.55
MIN_LIST_PROSE_CHARS = 700
MAX_LINE_DUP_RATIO = 0.25
META_TAG_RE = re.compile(
    r"\{\{\s*(?:delete|db-[a-z0-9]+|deletequeue|afd|fd|copyvio|copyvio/auto|notability|關注度|关注度|notchinese|notmandarin|sd|speedy|g11|自传|自傳|存废讨论|存廢討論|侵权|侵權)\b", re.I)
LIST_TITLE_RE = re.compile(r"(列表|列表)\s*$")
BAD_TITLE_RE = re.compile(r"[\x00-\x1f]|消歧义|消歧義")
REDIRECT_PREFIX = ("#redirect", "#重定向", "#重新導向", "#redirect ")


def process_page(item):
    pageid, revid, title, raw = item
    if raw is None or not raw.strip():
        return ("D", "empty_raw", title, "")
    low = raw.lstrip()[:30].lower()
    if low.startswith("#redirect") or low.startswith("#重定向") or low.startswith("#重新導向"):
        return ("D", "redirect", title, "")
    if DISAMBIG_RAW_RE.search(raw[:2000]):
        return ("D", "disambig", title, raw[:500])
    tm = META_TAG_RE.search(raw[:3000])
    if tm:
        return ("D", "meta_tag", title, raw[:500])
    if BAD_TITLE_RE.search(title):
        return ("D", "bad_title", title, "")
    if LIST_TITLE_RE.search(title):
        return ("D", "list_title", title, "")
    try:
        pre, info = clean_raw_to_pre(raw)
    except Exception as e:  # noqa
        return ("D", "clean_error", title, repr(e)[:300])
    L = len(pre)
    if L < MIN_CHARS:
        return ("D", "short_lt250", title, pre[:500])
    if L > MAX_CHARS:
        return ("D", "too_long", title, pre[:500])
    cjk, latin, ratio = cjk_stats(pre)
    if cjk < MIN_CJK_CHARS or ratio < MIN_CJK_RATIO:
        return ("D", "low_cjk", title, pre[:500])
    if info["markup_resid"] > 40:
        return ("D", "markup_resid", title, pre[:500])
    if (info["list_lines"] >= MIN_LIST_LINES and info["list_ratio"] > MAX_LIST_RATIO
            and info.get("prose_chars", 0) < MIN_LIST_PROSE_CHARS):
        return ("D", "list_dominant", title, pre[:500])
    # duplicate line ratio
    lines = [x for x in pre.split("\n") if len(x.strip()) >= 12]
    if len(lines) >= 6:
        dup = len(lines) - len(set(lines))
        if dup / len(lines) > MAX_LINE_DUP_RATIO:
            return ("D", "dup_lines", title, pre[:500])
    # stats
    return ("K", pageid, revid, title, pre, info["list_ratio"], len(raw), info["markup_resid"], cjk, latin)


def main():
    t0 = time.time()
    counters = Counter()
    drop_samples = defaultdict(list)
    MAX_SAMPLE_PER_REASON = 40
    n_pages = 0
    keep_n = 0
    keep_chars = 0
    keep_list = []
    part_idx = 0
    PART_SIZE = 100_000
    fh = None
    fpath = None
    next_sample = 0

    def open_part():
        nonlocal fh, fpath, part_idx
        fpath = os.path.join(OUT, "kept_part-%03d.jsonl.gz" % part_idx)
        fh = gzip.open(fpath, "wt", encoding="utf-8", compresslevel=3)
        part_idx += 1

    open_part()
    ctx = get_context("fork")
    pool = ctx.Pool(processes=48)
    batch = []
    BATCH = 512

    def handle(res_list):
        nonlocal keep_n, keep_chars, keep_list, fh, next_sample, part_idx
        for r in res_list:
            if r[0] == "D":
                reason = r[1]
                counters[reason] += 1
                if len(drop_samples[reason]) < MAX_SAMPLE_PER_REASON:
                    drop_samples[reason].append({"title": r[2], "reason": reason, "sample": r[3][:500]})
            else:
                _, pageid, revid, title, pre, list_ratio, raw_len, resid, cjk, latin = r
                keep_n += 1
                keep_chars += len(pre)
                rec = {"id": pageid, "revid": revid, "title": title, "pre": pre,
                       "list_ratio": list_ratio, "raw_len": raw_len, "resid": resid,
                       "cjk": cjk, "latin": latin}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if keep_n % 20000 == 0:
                    print(f"  [s1] pages={n_pages} kept={keep_n} chars={keep_chars/1e9:.2f}B elapsed={time.time()-t0:.0f}s", flush=True)
            if keep_n >= (part_idx) * PART_SIZE:
                fh.close(); open_part()

    with bz2.open(XML, "rb") as f:
        ctx_iter = ET.iterparse(f, events=("end",))
        for event, el in ctx_iter:
            if not el.tag.endswith("}page"):
                continue
            n_pages += 1
            ns = el.findtext("{*}ns")
            if ns != "0":
                counters["ns_other"] += 1
                el.clear(); continue
            title = el.findtext("{*}title") or ""
            pageid = el.findtext("{*}id") or ""
            redirect = el.find("{*}redirect") is not None
            rev = el.find("{*}revision")
            raw = None
            revid = ""
            if rev is not None:
                t_el = rev.find("{*}text")
                raw = t_el.text if t_el is not None else None
                revid = rev.findtext("{*}id") or ""
            if redirect:
                counters["redirect"] += 1
                el.clear(); continue
            batch.append((pageid, revid, title, raw))
            el.clear()
            if len(batch) >= BATCH:
                res = pool.map(process_page, batch, chunksize=4)
                handle(res)
                batch = []
                if n_pages % 50000 < BATCH:
                    print(f"[s1] parsed={n_pages} kept={keep_n} elapsed={time.time()-t0:.0f}s", flush=True)
        if batch:
            res = pool.map(process_page, batch, chunksize=4)
            handle(res)
    pool.close(); pool.join()
    fh.close()

    stats = {
        "source_xml": XML,
        "pages_parsed": n_pages,
        "kept": keep_n,
        "kept_chars": keep_chars,
        "drop": dict(counters),
        "drop_total": sum(counters.values()),
        "thresholds": {"min_chars": MIN_CHARS, "min_cjk_ratio": MIN_CJK_RATIO, "max_chars": MAX_CHARS,
                       "min_list_lines": MIN_LIST_LINES, "max_list_ratio": MAX_LIST_RATIO,
                       "max_line_dup_ratio": MAX_LINE_DUP_RATIO},
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(stats, open(os.path.join(OUT, "stage1_stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({k: v[:MAX_SAMPLE_PER_REASON] for k, v in drop_samples.items()},
              open(os.path.join(OUT, "drop_samples.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("DONE", json.dumps(stats, ensure_ascii=False)[:600], flush=True)


if __name__ == "__main__":
    main()
