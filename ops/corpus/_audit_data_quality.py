# -*- coding: utf-8 -*-
"""v2 全量数据审计：跨语料 13-gram 重叠 / 源内去重 / 噪声与质量 / 长度分布。

在 002 上跑（只读，不占 GPU）：
  /root/miniconda3/bin/python ops/corpus/_audit_data_quality.py \
      --new /root/autodl-tmp/ladder_10b_final \
      --old /root/autodl-tmp/corpus-v21 \
      --out-json /root/autodl-tmp/_v2_data_audit.json \
      --out-md /root/autodl-tmp/_v2_data_audit.md \
      --old-tokens 60000000 --new-tokens 15000000

13-gram 用 token 级（两边同一 tokenizer），doc 边界用 EOS=1。
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import re
import time

import numpy as np
from tokenizers import Tokenizer

EOS = 1
DEFAULT_N = 10
BASE = 1000003
MOD = 1 << 64

SEQ = re.compile(r"[，。；：！？、,.;:!?]")
CJK = re.compile(r"[\u4e00-\u9fff]")
JUNK = re.compile(
    r"(点击|官网|责任编辑|搜狐|新浪|腾讯|网易|凤凰|股民|扫码|关注公众号|原标题|本文来自|版权声明|"
    r"免责声明|广告|推广|爆料|投稿|未经授权|转载请注明|返回搜狐|ICP备|公网安备|微信公众号)")
AGRI = re.compile(
    r"(母猪|绵羊|养殖场|饲料|兽医|配种|产仔|蛋鸡|畜牧|禽畜|种养|猪场|猪圈|"
    r"农业|农村|农民|种植|栽培|农作物|农田|农机|农药|化肥|稻谷|水稻|小麦|玉米|大豆|"
    r"肉牛|奶牛|家禽|饲养|饲喂|盆栽|园艺|养花|浇水|施肥|绿植|蔬菜|果树|花卉|苗木)")
BOILER = re.compile(r"(版权所有|All Rights Reserved|京ICP|沪ICP|粤ICP)")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def shingles(tokens: np.ndarray, n: int) -> np.ndarray:
    m = tokens.size - n + 1
    if m <= 0:
        return np.empty(0, dtype=np.uint64)
    h = np.zeros(m, dtype=np.uint64)
    for k in range(n):
        h += tokens[k:k + m].astype(np.uint64) * np.uint64(pow(BASE, k, MOD))
    return h


def sample_profile(root: str, profile: str, want: int) -> np.ndarray:
    d = os.path.join(root, profile)
    fs = [f for f in sorted(glob.glob(os.path.join(d, "*.bin"))) if os.path.isfile(f)]
    parts = []
    got = 0
    for f in fs:
        if got >= want:
            break
        need = int(want - got)
        try:
            a = np.fromfile(f, dtype=np.uint16, count=need)
        except OSError:
            continue
        parts.append(a)
        got += a.size
    if not parts:
        return np.empty(0, dtype=np.uint16)
    return np.concatenate(parts)


def old_hash_set(root: str, budget: int, n: int) -> tuple[np.ndarray, dict]:
    profs = [p for p in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, p))]
    sizes = {}
    for p in profs:
        if p.startswith(".") or p.lower().startswith("val"):
            continue
        fs = [f for f in sorted(glob.glob(os.path.join(root, p, "*.bin")))
              if os.path.isfile(f)]
        try:
            sizes[p] = sum(os.path.getsize(f) // 2 for f in fs)
        except OSError:
            sizes[p] = 0
    total = sum(sizes.values())
    arrs = []
    prof_tokens = {}
    for p in profs:
        if sizes[p] <= 0:
            continue
        want = int(budget * sizes[p] / max(1, total))
        if want < 10000:
            continue
        a = sample_profile(root, p, want)
        prof_tokens[p] = int(a.size)
        if a.size > n:
            arrs.append(shingles(a, n))
        del a
    hs = np.concatenate(arrs) if arrs else np.empty(0, dtype=np.uint64)
    del arrs
    log("old raw shingles", hs.size)
    hs = np.unique(hs)
    log("old unique shingles", hs.size)
    return hs, prof_tokens


def new_docs(root: str, max_docs: int, max_tokens: int):
    files = sorted(glob.glob(os.path.join(root, "*.bin")))
    docs = []
    toks = 0
    for f in files:
        try:
            a = np.fromfile(f, dtype=np.uint16)
        except OSError:
            continue
        idx = np.flatnonzero(a == EOS)
        starts = np.concatenate(([0], idx + 1))
        for s, e in zip(starts, idx):
            if e - s < 8:
                continue
            docs.append(a[s:e])
            toks += e - s
            if len(docs) >= max_docs or toks >= max_tokens:
                return docs
        del a
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default="/root/autodl-tmp/ladder_10b_final")
    ap.add_argument("--old", default="/root/autodl-tmp/corpus-v21")
    ap.add_argument("--ngram", type=int, default=DEFAULT_N)
    ap.add_argument("--old-tokens", type=int, default=60_000_000)
    ap.add_argument("--new-tokens", type=int, default=15_000_000)
    ap.add_argument("--max-docs", type=int, default=30000)
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--out-json", default="/root/autodl-tmp/_v2_data_audit.json")
    ap.add_argument("--out-md", default="/root/autodl-tmp/_v2_data_audit.md")
    a = ap.parse_args()
    t0 = time.time()

    tok_ = Tokenizer.from_file(a.tok)
    log("=== old ===")
    old, old_prof = old_hash_set(a.old, a.old_tokens, a.ngram)
    log("old profile tokens", old_prof)

    log("=== new docs ===")
    docs = new_docs(a.new, a.max_docs, a.new_tokens)
    log("sampled docs", len(docs), "tokens", int(sum(d.size for d in docs)))

    # ---------- 跨语料 13-gram 重叠（doc 级） ----------
    overlaps = []
    exact = collections.Counter()
    junk = cjk = eng = blank = 0
    lens = []
    char_lens = []
    uniq8 = []
    punct = []
    short = 0
    for d in docs:
        hs = shingles(d, a.ngram)
        if hs.size:
            pos = np.searchsorted(old, hs)
            pos[pos >= old.size] = old.size - 1
            hit = int(np.count_nonzero(old[pos] == hs)) if old.size else 0
            overlaps.append(hit / hs.size)
        else:
            overlaps.append(0.0)
        raw = d.tobytes()
        exact[hashlib.blake2b(raw, digest_size=8).digest()] += 1
        text = tok_.decode(d.tolist())
        chars = len(text)
        char_lens.append(chars)
        lens.append(int(d.size))
        if chars < 120:
            short += 1
        if not text.strip():
            blank += 1
        c = len(CJK.findall(text))
        cjk += c
        e = sum(1 for ch in text if ch.isascii() and ch.isalpha())
        eng += e
        if JUNK.search(text):
            junk += 1
        if BOILER.search(text):
            blank += 0
        if chars:
            punct.append(len(SEQ.findall(text)) / chars)
            grams = {text[i:i + 8] for i in range(0, max(1, chars - 7))}
            uniq8.append(len(grams) / max(1, chars - 7))
    n = len(docs)
    ov = np.array(overlaps) if overlaps else np.zeros(1)
    dup_docs = sum(v - 1 for v in exact.values() if v > 1)
    lens_sorted = sorted(lens)
    chars_sorted = sorted(char_lens)

    def pct(xs, p):
        return int(xs[min(len(xs) - 1, int(len(xs) * p))]) if xs else 0

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "old_sampled_tokens": int(sum(old_prof.values())),
        "ngram": a.ngram,
        "old_unique_grams": int(old.size),
        "new_docs": n,
        "new_tokens": int(sum(d.size for d in docs)),
        "cross_overlap": {
            "doc_mean": round(float(ov.mean()), 4),
            "doc_p50": round(float(np.median(ov)), 4),
            "doc_p90": round(float(np.percentile(ov, 90)), 4),
            "doc_p99": round(float(np.percentile(ov, 99)), 4),
            "doc_max": round(float(ov.max()), 4),
            "docs_gt_10pct": int((ov > 0.10).sum()),
            "docs_gt_30pct": int((ov > 0.30).sum()),
        },
        "exact_dup_docs": int(dup_docs),
        "exact_dup_rate": round(dup_docs / max(1, n), 4),
        "quality": {
            "tokens_p10": pct(lens_sorted, 0.10),
            "tokens_p50": pct(lens_sorted, 0.50),
            "tokens_p90": pct(lens_sorted, 0.90),
            "chars_p10": pct(chars_sorted, 0.10),
            "chars_p50": pct(chars_sorted, 0.50),
            "chars_p90": pct(chars_sorted, 0.90),
            "short_lt_120_chars": short,
            "short_rate": round(short / max(1, n), 4),
            "blank_docs": blank,
            "junk_docs": junk,
            "junk_rate": round(junk / max(1, n), 4),
            "cjk_ratio": round(cjk / max(1, sum(char_lens)), 4),
            "english_char_ratio": round(eng / max(1, sum(char_lens)), 4),
            "punct_ratio_mean": round(float(np.mean(punct)) if punct else 0, 4),
            "uniq8_mean": round(float(np.mean(uniq8)) if uniq8 else 0, 4),
        },
    }
    with open(a.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    md = ["# v2 数据审计（交叉去重 / 噪声 / 质量）", "",
          f"- 旧语料采样：{report['old_sampled_tokens']/1e6:.1f}M token，"
          f"唯一 {a.ngram}-gram {report['old_unique_grams']/1e6:.1f}M",
          f"- 新语料采样：{n} docs / {report['new_tokens']/1e6:.1f}M token", "",
          "## 跨语料重叠（%d-gram，doc 级）" % a.ngram, ""]
    for k, v in report["cross_overlap"].items():
        md.append(f"- {k}: {v}")
    md += ["", "## 源内去重", f"- 精确重复 docs: {report['exact_dup_docs']} "
           f"({report['exact_dup_rate']*100:.2f}%)", "", "## 质量/噪声", ""]
    for k, v in report["quality"].items():
        md.append(f"- {k}: {v}")
    open(a.out_md, "w", encoding="utf-8").write("\n".join(md) + "\n")
    log("DONE", json.dumps(report, ensure_ascii=False)[:1200])


if __name__ == "__main__":
    main()
