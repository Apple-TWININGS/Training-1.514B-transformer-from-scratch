# -*- coding: utf-8 -*-
"""Assemble cpt_new/encyclopedia manifest + per-profile manifests after builds."""
import hashlib, json, os, time

B = "/root/autodl-tmp/corpus-knowledge-cpt/_enc_build"
BASE = "/root/autodl-tmp/corpus-knowledge-cpt/cpt_new/encyclopedia"
TW = BASE + "/zhwiki"
TE = BASE + "/zh_edu"


def load(p, default=None):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return default


def sha256_file_quick(p):
    h = hashlib.sha256()
    n = 0
    with open(p, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b); n += len(b)
    return h.hexdigest(), n


def main():
    ws = load(TW + "/_zhwiki_stats.json")
    es = load(TE + "/_zh_edu_stats.json")
    w1 = load(B + "/wiki_s1/stage1_stats.json")
    e1 = load(B + "/edu_s1/clean_stats.json")
    # patch mean_score_kept (bug: original denominator was total kept rows)
    try:
        tot = e1["kept_rows"]
        for s, v in e1["by_source"].items():
            v["mean_score_kept"] = round(v["mean_score_kept"] * tot / max(v["kept"], 1), 4)
        json.dump(e1, open(B + "/edu_s1/clean_stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    except Exception:
        pass
    ver = load(BASE + "/_verify_final.json", {})
    qa = load(BASE + "/_qa_encyclopedia.json", {})
    qaw = load(TW + "/_qa_zhwiki.json", qa.get("zhwiki"))
    qae = load(TE + "/_qa_zh_edu.json", qa.get("zh_edu"))

    now = time.strftime("%Y-%m-%d %H:%M:%S")
    prof_w = {
        "shards": ws["final"]["shards"],
        "train_tokens": ws["final"]["tokens_incl_eos"],
        "content_tokens": ws["final"]["content_tokens"],
        "docs": ws["final"]["docs"],
        "tokens_convention": "tokens = uint16 count in .bin incl EOS=1 per doc; content_tokens = tokens - docs",
        "files": [os.path.join("zhwiki", s["file"]) for s in ws["final"]["shards"]],
        "sha256": {s["file"]: sha256_file_quick(os.path.join(TW, s["file"]))[0] for s in ws["final"]["shards"]},
        "bytes": sum(os.path.getsize(os.path.join(TW, s["file"])) for s in ws["final"]["shards"]),
        "source": {
            "name": "zh.wikipedia.org official XML dump, run 2026-12-01 (pages-articles)",
            "file": "zhwiki-20261201-pages-articles.xml.bz2",
            "size_bytes": 3473127205,
            "md5": "2b4d77b3c12f0aff1cfb4e1a57846d34",
            "sha1": "be6459a05dcc56a391878fa0b58066a796013247",
            "last_modified": "2026-12-02T00:07:47Z",
            "url_official": "https://dumps.wikimedia.org/zhwiki/20261201/zhwiki-20261201-pages-articles.xml.bz2",
            "url_used_mirror": "https://ftp.acc.umu.se/mirror/wikimedia.org/dumps/zhwiki/20261201/zhwiki-20261201-pages-articles.xml.bz2",
            "license": "CC BY-SA 4.0 (Wikipedia)",
            "download": "2026-12-21; 24-connection range download, 867s, avg 4.0 MB/s; official host was ~48KB/s so used official-listed mirror",
            "local_path": "/root/autodl-tmp/new_src/zhwiki_latest/zhwiki-20261201-pages-articles.xml.bz2",
        },
        "pipeline": {
            "pages_parsed": w1["pages_parsed"], "ns0_pages": w1["pages_parsed"] - w1["drop"].get("ns_other", 0),
            "ns0_non_redirect_articles": w1["pages_parsed"] - w1["drop"].get("ns_other", 0) - w1["drop"].get("redirect", 0),
            "stage1_clean_docs": w1["kept"], "stage1_clean_chars": w1["kept_chars"],
            "stage1_drop": w1["drop"], "stage1_thresholds": w1["thresholds"],
            "stage1_seconds": w1["elapsed_s"],
        },
        "dedup": {
            "method": "blake2b-128(full doc token bytes excl EOS) + blake2b-128(first 128 tokens) vs union 60,646,372-doc old/fixed2/V17 token-hash index; plus lead fingerprint blake2b-128(first 64 CJK/alnum chars of cleaned lead) vs old raw zhwiki_clean (1,589,323 docs)",
            "counters": ws["counters"], "drop_reason_tokens": ws["drop_reason_tokens"],
            "group_hits": ws["group_hits"], "profile_hits": ws["profile_hits"],
            "union_entries_full": ws["dedup_reference"]["union"]["full_entries"],
            "union_entries_p128": ws["dedup_reference"]["union"]["p128_entries"],
            "lead_entries": ws["dedup_reference"]["lead_fingerprint"] and ws["dedup_reference"]["lead_entries"],
            "leak_note": "token-level full/p128 hashes have low sensitivity vs old-used bins because old clean pipelines differ (spaces/link handling/lang-variant); lead fingerprint is the robust old-article detector. Both reported.",
        },
        "final": {k: v for k, v in ws["final"].items() if k != "shards"},
        "qa": {"n_sampled": qaw["summary"]["n"] if qaw else None, "issues": qaw["summary"]["issues"] if qaw else None},
        "verify": ver.get("zhwiki"),
        "stats_file": "zhwiki/_zhwiki_stats.json",
    }
    prof_e = {
        "shards": es["final"]["shards"],
        "train_tokens": es["final"]["tokens_incl_eos"],
        "content_tokens": es["final"]["content_tokens"],
        "docs": es["final"]["docs"],
        "tokens_convention": "tokens = uint16 count in .bin incl EOS=1 per doc; content_tokens = tokens - docs",
        "files": [os.path.join("zh_edu", s["file"]) for s in es["final"]["shards"]],
        "sha256": {s["file"]: sha256_file_quick(os.path.join(TE, s["file"]))[0] for s in es["final"]["shards"]},
        "bytes": sum(os.path.getsize(os.path.join(TE, s["file"])) for s in es["final"]["shards"]),
        "source": {
            "name": "opencsg/chinese-fineweb-edu-v2 (HF, via hf-mirror)",
            "files": ["data/00000.parquet", "data/00001.parquet"],
            "sizes_bytes": [973012217, 972126163],
            "sha256": ["4b70c1023a67fa93cef241b9f8662e435d990087cd6c73c266b1ee104affa73c",
                       "c22c0693d52f2d4763fc3b1a8465365057ac7281f72a8defbc39ba2a8af4d9a2"],
            "url": "https://hf-mirror.com/datasets/opencsg/chinese-fineweb-edu-v2/resolve/main/data/00000.parquet (+00001.parquet)",
            "dataset_url": "https://huggingface.co/datasets/opencsg/chinese-fineweb-edu-v2",
            "license": "apache-2.0 (per dataset card)",
            "date_note": "dataset snapshot fetched 2026-12-21; dataset has no release-date field in file listing; card says v2 is deprecated in favour of Fineweb-Edu-Chinese-V2.1, used v2 as instructed",
            "local_dir": "/root/autodl-tmp/new_src/zh_edu_v2/",
            "rows": 600542,
            "columns": ["text", "score", "__index__", "source"],
        },
        "pipeline": {
            "rows": e1["rows_total"], "raw_chars": e1["chars_total"],
            "clean_kept_rows": e1["kept_rows"], "clean_kept_chars": e1["kept_chars"],
            "keep_rate_docs": e1["keep_rate_docs"], "drop_reasons": e1["drop_reasons"],
            "by_source": e1["by_source"], "criteria": e1["criteria"],
            "clean_seconds": e1["elapsed_s"],
        },
        "dedup": {
            "targets": es["dedup_targets"], "counters": es["counters"], "drop_tokens": es["drop_tokens"],
            "hits": es["hits"], "by_source": es["by_source"],
            "note": "full-doc + 128-token prefix blake2b-128 hashes; old used union (V17+fixed2+old) 60.6M docs; new targets cpt_extra, cwt, english, reasoning, zhwiki; within-source full+p128 dedup too",
        },
        "final": {k: v for k, v in es["final"].items() if k != "shards"},
        "qa": {"n_sampled": qae["summary"]["n"] if qae else None, "issues": qae["summary"]["issues"] if qae else None,
               "sources": qae["summary"].get("sources") if qae else None},
        "verify": ver.get("zh_edu"),
        "stats_file": "zh_edu/_zh_edu_stats.json",
    }
    manifest = {
        "eos": 1, "pad": 0, "vocab_size": 65536, "dtype": "uint16 little-endian",
        "tokenizer": "/root/autodl-tmp/tokenizer65k/tokenizer.json",
        "corpus_version": "knowledge-cpt-new-encyclopedia-20261221",
        "created_at": now,
        "profiles": {"zhwiki": prof_w, "zh_edu": prof_e},
        "total_train_tokens": prof_w["train_tokens"] + prof_e["train_tokens"],
        "total_content_tokens": prof_w["content_tokens"] + prof_e["content_tokens"],
        "total_docs": prof_w["docs"] + prof_e["docs"],
        "notes": [
            "Only NEW material: zhwiki 20261201 dump + chinese-fineweb-edu-v2 shards 00000/00001. No old ultrafine/ladder/megamath used.",
            "zhwiki old-used reference: cpt_v17_mix/wiki (8 shards/701.4M tok), fixed2 new_encyclopedia_wiki2 (8 shards/1.395B tok), old raw zhwiki_clean (36 shards/1.7236B tok; built 2026-12-04 from 2026-11-05-downloaded dump).",
            "zhwiki new clean is far below the 0.3-0.6B goal because old-used already covers 88.5% of quality-passing docs (same-article lead fingerprint). Not padded with near-duplicates; ~0.688B doc set that only passes loose token-hash dedup is NOT delivered because it is old article text (lead unchanged).",
            "zh_edu clean count varies by doc-level boundary; delivered tokens are capped at 600M incl EOS by design (target 0.3-0.6B).",
        ],
    }
    json.dump(manifest, open(BASE + "/manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({"eos": 1, "vocab_size": 65536, "tokenizer": manifest["tokenizer"], "corpus_version": manifest["corpus_version"],
               "created_at": now, "profiles": {"zhwiki": prof_w}, "total_train_tokens": prof_w["train_tokens"],
               "total_content_tokens": prof_w["content_tokens"], "total_docs": prof_w["docs"]},
              open(TW + "/manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({"eos": 1, "vocab_size": 65536, "tokenizer": manifest["tokenizer"], "corpus_version": manifest["corpus_version"],
               "created_at": now, "profiles": {"zh_edu": prof_e}, "total_train_tokens": prof_e["train_tokens"],
               "total_content_tokens": prof_e["content_tokens"], "total_docs": prof_e["docs"]},
              open(TE + "/manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("TOTALS", manifest["total_train_tokens"], manifest["total_content_tokens"], manifest["total_docs"])
    print("WROTE", BASE + "/manifest.json")


if __name__ == "__main__":
    main()
