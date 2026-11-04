# -*- coding: utf-8 -*-
"""Turn the cached probe results into the numbers quoted in
docs/evidence-20261029/corpus_sources.md  (no network).

Inputs (all produced by the _probe_* / _sample_* / _measure_* scripts):
  _cache/wiki_rows_stats.json     zh-wiki article length distribution (1400 rows)
  _cache/wiki_token_ratio.json    65k tokenizer tokens/char on that sample
  _cache/zhwiki_deepcat.json      deepcat subtree counts + article size samples
  _cache/zhwiki_cats.json         BFS category tree (depth 2, 480 cats) + size probes
  _cache/daizhige.json            Daizhige GitHub/HF mirrors (files, bytes, license)
  _cache/daizhige_text.json       Daizhige sample: bytes/char, tokens/char
  _cache/zhwiki_dumps.json        dump HEAD/sizes
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _net

C = _net.CACHE


def load(name: str):
    with open(os.path.join(C, name), encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    wiki = load("wiki_rows_stats.json")
    tokr = load("wiki_token_ratio.json")
    clean = load("wiki_clean_ratio.json")
    deep = load("zhwiki_deepcat.json")
    cats = load("zhwiki_cats.json")
    dz = load("daizhige.json")
    dzt = load("daizhige_text.json")
    dumps = load("zhwiki_dumps.json")

    articles = cats["zhwiki_articles"]           # API statistics, live count
    rows = wiki["num_rows_measured"]             # HF 20231101.zh row count
    mean_chars = wiki["chars_mean"]
    total_chars = mean_chars * rows
    tpc = tokr["tokens_per_char"]                # 0.7546 on the 1400-row sample
    tpc2 = clean["raw_tokens_per_char"]          # 0.7269 on a 300-row subset
    print(f"zhwiki articles(API)={articles:,}  hf_rows={rows:,}")
    print(f"chars/article mean={mean_chars}  total_chars={total_chars / 1e9:.3f}B "
          f"(utf8 {total_chars * wiki['utf8_bytes_per_char'] / 1e9:.2f} GB)")
    print(f"tokens/char {tpc} / {tpc2}  -> zhwiki total tokens "
          f"{total_chars * tpc / 1e9:.2f}B .. {total_chars * tpc2 / 1e9:.2f}B")

    seeds = deep["per_seed"]
    h, g, a = seeds["中国历史"]["hits"], seeds["中国地理"]["hits"], seeds["考古学"]["hits"]
    p = deep["pairs"]
    hg, ha, ga = p["中国历史&中国地理"], p["中国历史&考古学"], p["中国地理&考古学"]
    hga = deep["triple"]["历史&地理&考古"]
    union = h + g + a - hg - ha - ga + hga
    print(f"deepcat LB: hist={h:,} geo={g:,} arch={a:,} union={union:,} "
          f"= {union / articles:.2%} of articles")
    # 中国古代史 (67 827) is a sub-category of 中国历史 -> the 36 546 number is truncated
    sub_lb = max(h, seeds["中国古代史"]["hits"])
    print(f"hist lower bound via 中国古代史 = {sub_lb:,}")

    # token estimate for the domain: tokens/article = chars/article * tokens/char
    # chars/article for domain articles = wiki mean * size factor (1.5..2.5, see report)
    for factor in (1.5, 2.0, 2.5):
        ch = mean_chars * factor
        print(f"  factor {factor}: {ch:.0f} chars/article -> "
              f"{ch * 0.74:.0f} tok/article; union {union:,} -> {union * ch * 0.74 / 1e9:.2f}B tok")

    dz_bytes = dz["repos"]["garychowcmu/daizhigev20"]["tree_txt_bytes"]
    dz2_bytes = dz["repos"]["daizhige-org/daizhigev20"]["tree_all_bytes"]
    bpc = dzt["bytes_per_char"]
    dz_tpc = dzt["tokens_per_char"]
    print(f"Daizhige bytes={dz_bytes:,} ({dz_bytes / 1e9:.3f} GB), fork={dz2_bytes / 1e9:.3f} GB")
    for b in (dz_bytes, dz2_bytes):
        chars = b / bpc
        print(f"  {b / 1e9:.2f} GB -> {chars / 1e9:.3f}B chars -> "
              f"{chars * dz_tpc / 1e9:.3f}B tokens (tok/char {dz_tpc})")

    hf = dz.get("hf", {}).get("buddhist-nlp/daizhige")
    if isinstance(hf, dict) and "size" in str(hf)[:200]:
        pass
    # ctext stats were fetched through _net (cached): re-read via cache path
    import urllib.parse
    u = "https://api.ctext.org/getstats"
    p2 = _net._cache_path(u, ".txt")
    stats = json.loads(open(p2, encoding="utf-8").read())
    core = int(stats["chartotal"]["value"]) + int(stats["chartotal_posthan"]["value"])
    wiki_chars = int(stats["contribchars"]["value"])
    print(f"ctext core chars={core:,} ({core / 1e6:.2f}M) -> "
          f"{core * 0.90 / 1e6:.1f}M tokens @0.90 tok/char (classical)")
    print(f"ctext wiki chars={wiki_chars:,} ({wiki_chars / 1e9:.2f}B)")

    mus = seeds["博物馆"]["hits"] + seeds["世界遗产"]["hits"] + seeds["文物保护单位"]["hits"]
    print(f"museum/heritage/文物保单位 (exact, no truncation) = {mus:,} articles")

    # dump cross-check
    for k, v in dumps["heads"].items():
        if v.get("length"):
            print(f"dump {k}: {int(v['length']) / 1e9:.2f} GB bz2")

    print(f"\nclean_keep_ratio={clean['clean_keep_ratio']} (HF text is already plain text)")


if __name__ == "__main__":
    main()
