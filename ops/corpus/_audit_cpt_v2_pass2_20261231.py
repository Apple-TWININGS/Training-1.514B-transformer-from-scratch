#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""CPT v2 pilot 语料第二遍审计（2026-12-31，002，CPU）。

Pass 1（_audit_cpt_v2_20261231.py）做了：EOS 完整性、10/16-gram 评测污染、抽样解码。
Pass 2 做 pass 1 没覆盖的：
  1. 全量文件 sha256 → 跨 profile 的**文件级重复**（并核对 resolved path 别名）；
  2. 全量文档长度分布（EOS 切分）：<16 / <32 / <100 / >10k / >100k token 的文档数、空文档、
     最大/中位/分位数、尾部残留 token；
  3. 全量 token 频率：top-10 token 份额、distinct token 数、token 0 / 1 计数；
  4. 全量 run-length：最长连续相同 token、≥32 的 run 数（模板/复读信号）；
  5. 抽样文档解码质量 flag：广告/引流、试卷/答案模板、总结模板、URL/邮箱/手机号/身份证、
     乱码、高重复、think 标签、语言；并保存样本；
  6. 抽样文档前缀 hash（96 token）跨 profile 重合：估计**内容级**重复（同文档不同分片/不同池）。

输出：<corpus>/_audit_v2_pass2_20261231.json

运行（002；2 worker + 单线程 BLAS，已验证）：
  cd /root && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    /root/miniconda3/bin/python /root/_audit_cpt_v2_pass2_20261231.py --workers 2
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import pathlib
import random
import re
import sys
import time

import numpy as np

np.seterr(over="ignore")

B = pathlib.Path("/root/autodl-tmp/corpus-knowledge-cpt")
OUT = B / "_audit_v2_pass2_20261231.json"
TOKENIZER = "/root/autodl-tmp/tokenizer65k/tokenizer.json"

PROFILES = collections.OrderedDict([
    ("new_reasoning",  ["cpt_new/reasoning"]),
    ("math_extra",     ["cpt_extra/math"]),
    ("new_english",    ["cpt_new/english"]),
    ("extra_en",       ["cpt_extra/general/en"]),
    ("encyclopedia",   ["cpt_v19/new_encyclopedia"]),
    ("subject",        ["cpt800m_clean/subject"]),
    ("edu",            ["cpt800m_clean/edu"]),
    ("k12",            ["cpt800m_clean/k12"]),
    ("code_extra",     ["cpt_extra/general/code"]),
    ("code_clean",     ["cpt800m_clean/code"]),
    ("old_wiki",       ["cpt_v18_mix/old_wiki"]),
    ("old_core_code",  ["cpt_v19/old_core_code"]),
    ("old_math",       ["cpt_v18_mix/old_math"]),
    ("old_en",         ["cpt_v18_mix/old_en"]),
    ("old_multicode",  ["cpt_v18_mix/old_multicode"]),
])

ADS = re.compile(r"加微信|加我微信|加QQ|QQ群|公众号|扫码|免费领取|免费送|优惠券|代写|代发|论文代写|"
                 r"出售|批发出售|官网|下载APP|点击链接|复制打开|代购|刷单|兼职|返利|引流|推广|广告|"
                 r"联系电话|客服QQ|vx[:：]|薇信|扣扣")
EXAM = re.compile(r"试卷|考试题|参考答案|答题卡|选择题|真题|模拟题|押题|期末考试|高考试题|中考|"
                  r"答案：|答案:|参考答案：|【答案】")
TEMPLATE = re.compile(r"个人总结|学习总结|工作总结|心得体会|述职报告|思想汇报|自我鉴定|个人简历|"
                      r"范文|模板|大全|下载|资源|合集")
THINK = re.compile(r"<think>|</think>|Let me think|思考过程|分析过程|一步步")
PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
ID18 = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
URL = re.compile(r"https?://[^\s]+")
QQ = re.compile(r"QQ[:：]?\s?\d{5,11}")
CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
TOK = None


def shard_list():
    rows = []
    for name, srcs in PROFILES.items():
        for src in srcs:
            for f in sorted((B / src).glob("*.bin")):
                rows.append((name, f.name, str(f), f.is_symlink()))
    return rows


# ---------------------------------------------------------------- worker
def scan_shard(args):
    profile, fname, path, is_link = args
    t0 = time.time()
    r = pathlib.Path(path).resolve()
    # 1) full sha256
    h = hashlib.sha256()
    with open(r, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    sha = h.hexdigest()

    a = np.memmap(r, dtype=np.uint16, mode="r")
    n = int(a.size)

    counts = np.zeros(65536, dtype=np.int64)
    doc_lens = []
    prev_eos = -1
    cur_tok, cur_len = -1, 0
    max_run = 0
    runs_ge32 = 0
    CH = 4_000_000
    for s in range(0, n, CH):
        w = np.asarray(a[s:s + CH])
        m = int(w.size)
        counts += np.bincount(w.astype(np.int32), minlength=65536)
        # runs
        if m:
            ch = np.flatnonzero(w[1:] != w[:-1]) + 1
            starts = np.concatenate(([0], ch))
            ends = np.concatenate((ch, [m]))
            lens = (ends - starts).astype(np.int64)
            if cur_tok == int(w[0]):
                lens[0] += cur_len
            if lens.size > 1:
                body = lens[:-1]
                max_run = max(max_run, int(body.max()))
                runs_ge32 += int((body >= 32).sum())
            cur_tok, cur_len = int(w[-1]), int(lens[-1])
        # EOS
        pos = np.flatnonzero(w == 1)
        if pos.size:
            lens = np.diff(np.concatenate(([prev_eos], s + pos)))
            doc_lens.append(lens.astype(np.int32))
            prev_eos = int(s + pos[-1])
    if cur_len > max_run:
        max_run = cur_len
    if cur_len >= 32:
        runs_ge32 += 1
    tail_left = n - (prev_eos + 1)
    lengths = np.concatenate(doc_lens) if doc_lens else np.zeros(0, dtype=np.int32)
    q = np.quantile(lengths, [0.5, 0.9, 0.99]) if lengths.size else [0, 0, 0]

    # 5) sampled doc prefix hashes + lengths (K per shard)
    rng = np.random.RandomState(12345 + (abs(hash(profile)) % 100000))
    K = 300
    sampled = []
    if n > 10:
        for pos in rng.randint(0, n - 1, size=min(K, n)):
            pos = int(pos)
            lo = max(0, pos - 3000)
            hi = min(n, pos + 3000)
            w = np.asarray(a[lo:hi])
            off = pos - lo
            left = np.flatnonzero(w[:off + 1] == 1)
            right = np.flatnonzero(w[off:] == 1)
            start = lo + (int(left[-1]) + 1 if left.size else 0)
            end = (lo + off + int(right[0])) if right.size else (hi - 1)
            L = end - start
            if L <= 0:
                continue
            seg = np.asarray(a[start:min(end, start + 96)])
            ph = hashlib.sha1(seg.astype("<u2").tobytes()).hexdigest()[:20]
            sampled.append([ph, int(L)])
    return {
        "profile": profile, "file": fname, "path": path,
        "resolved": str(r), "is_symlink": bool(is_link),
        "size": int(n * 2), "tokens": n, "sha256": sha,
        "eos": int(counts[1]), "zero": int(counts[0]),
        "counts": counts, "lengths": lengths,
        "tail_left": int(tail_left),
        "doc_stats": {
            "n_docs": int(lengths.size),
            "min": int(lengths.min()) if lengths.size else None,
            "max": int(lengths.max()) if lengths.size else None,
            "median": float(q[0]), "p90": float(q[1]), "p99": float(q[2]),
            "lt16": int((lengths < 16).sum()), "lt32": int((lengths < 32).sum()),
            "lt100": int((lengths < 100).sum()),
            "gt10k": int((lengths > 10000).sum()), "gt100k": int((lengths > 100000).sum()),
            "eq1": int((lengths == 1).sum()),
        },
        "max_run": int(max_run), "runs_ge32": int(runs_ge32),
        "sampled": sampled, "sec": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------- parent helpers
def extract_doc(a, pos, pad=3000):
    n = int(a.size)
    lo = max(0, pos - pad)
    hi = min(n, pos + pad)
    w = np.asarray(a[lo:hi])
    off = pos - lo
    left = np.flatnonzero(w[:off + 1] == 1)
    right = np.flatnonzero(w[off:] == 1)
    start = lo + (int(left[-1]) + 1 if left.size else 0)
    end = (lo + off + int(right[0])) if right.size else (hi - 1)
    return start, end


def quality_flags(tokens):
    """tokens: python list of ints (doc content, no EOS)."""
    text = TOK.decode(tokens, skip_special_tokens=True)
    flags = []
    if ADS.search(text):
        flags.append("ads")
    if EXAM.search(text):
        flags.append("exam_template")
    if TEMPLATE.search(text):
        flags.append("template")
    if PHONE.search(text) or ID18.search(text):
        flags.append("phone_id")
    if EMAIL.search(text):
        flags.append("email")
    if URL.search(text):
        flags.append("url")
    if QQ.search(text):
        flags.append("qq")
    if THINK.search(text):
        flags.append("think_tag")
    if "\ufffd" in text:
        flags.append("ufffd")
    if CTRL.search(text):
        flags.append("ctrl")
    if re.search(r"(.)\1{9,}", text):
        flags.append("char_run10")
    # token-level repetition
    n = len(tokens)
    if n >= 20:
        grams = [tuple(tokens[i:i + 5]) for i in range(0, n - 4)]
        ratio = len(set(grams)) / max(1, len(grams))
        if ratio < 0.55:
            flags.append("repeat_high")
        elif ratio < 0.80:
            flags.append("repeat_mid")
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    alpha = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    if cjk + alpha:
        kind = "zh" if cjk / (cjk + alpha) > 0.5 else "en"
    else:
        kind = "other"
    return flags, kind, text


def main():
    import multiprocessing as mp

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out_path = pathlib.Path(a.out)

    rows = shard_list()
    print(f"[pass2] {len(rows)} shards, workers={a.workers}", flush=True)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    results = []
    with ctx.Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(scan_shard, rows)):
            results.append(r)
            if (i + 1) % 8 == 0 or i + 1 == len(rows):
                print(f"  {i+1}/{len(rows)} {r['profile']}/{r['file']} docs={r['doc_stats']['n_docs']} "
                      f"maxrun={r['max_run']} {r['sec']}s elapsed={time.time()-t0:.0f}s", flush=True)

    # aggregate per profile
    agg = {}
    for name in PROFILES:
        rs = [r for r in results if r["profile"] == name]
        counts = np.zeros(65536, dtype=np.int64)
        lengths = []
        for r in rs:
            counts += r["counts"]
            lengths.append(r["lengths"])
        lengths = np.concatenate(lengths) if lengths else np.zeros(0, dtype=np.int32)
        q = np.quantile(lengths, [0.01, 0.05, 0.5, 0.9, 0.99, 0.999]) if lengths.size else [0] * 6
        top = np.argsort(counts)[::-1][:10]
        total = int(counts.sum())
        agg[name] = {
            "tokens": sum(r["tokens"] for r in rs),
            "shards": len(rs),
            "sha256_dup": [r["sha256"] for r in rs],
            "eos": int(counts[1]), "zero": int(counts[0]),
            "distinct_tokens": int((counts > 0).sum()),
            "max_token": int(np.flatnonzero(counts)[-1]) if total else None,
            "top10": [{"tok": int(t), "cnt": int(counts[t]), "share": round(float(counts[t]) / max(1, total), 6)} for t in top],
            "top10_share": round(float(counts[top].sum()) / max(1, total), 5),
            "doc_stats": {
                "n_docs": int(lengths.size),
                "min": int(lengths.min()) if lengths.size else None,
                "max": int(lengths.max()) if lengths.size else None,
                "p01": float(q[0]), "p05": float(q[1]), "p50": float(q[2]),
                "p90": float(q[3]), "p99": float(q[4]), "p999": float(q[5]),
                "lt8": int((lengths < 8).sum()), "lt16": int((lengths < 16).sum()),
                "lt32": int((lengths < 32).sum()), "lt100": int((lengths < 100).sum()),
                "gt10k": int((lengths > 10000).sum()), "gt100k": int((lengths > 100000).sum()),
                "eq1": int((lengths == 1).sum()),
                "tokens_per_doc": round(sum(r["tokens"] for r in rs) / max(1, lengths.size), 1),
            },
            "max_run": max((r["max_run"] for r in rs), default=0),
            "runs_ge32": sum(r["runs_ge32"] for r in rs),
            "tail_left": sum(r["tail_left"] for r in rs),
        }
        del lengths

    # file-level duplicates
    by_sha = collections.defaultdict(list)
    for r in results:
        by_sha[r["sha256"]].append(f"{r['profile']}/{r['file']}")
    file_dups = {k: v for k, v in by_sha.items() if len(v) > 1}

    # resolved-path aliases
    by_resolved = collections.defaultdict(list)
    for r in results:
        by_resolved[r["resolved"]].append(f"{r['profile']}/{r['file']}")
    path_aliases = {k: v for k, v in by_resolved.items() if len(v) > 1}

    # sampled doc prefix-hash overlap
    by_hash = collections.defaultdict(list)
    sampled_counts = collections.Counter()
    sampled_lens = collections.defaultdict(list)
    for r in results:
        for ph, L in r["sampled"]:
            by_hash[ph].append(r["profile"])
            sampled_counts[r["profile"]] += 1
            sampled_lens[r["profile"]].append(L)
    cross = collections.Counter()
    for ph, profs in by_hash.items():
        uniq = sorted(set(profs))
        if len(uniq) > 1:
            for i in range(len(uniq)):
                for j in range(i + 1, len(uniq)):
                    cross[(uniq[i], uniq[j])] += 1
    # normalize: estimated fraction of sampled docs of A also seen in B
    overlap = []
    for (pa, pb), m in cross.most_common():
        na, nb = sampled_counts[pa], sampled_counts[pb]
        overlap.append({"a": pa, "b": pb, "match_hashes": int(m), "sampled_a": na, "sampled_b": nb,
                        "frac_a": round(m / max(1, na), 4), "frac_b": round(m / max(1, nb), 4)})

    # 6) quality sampling (decode)
    from tokenizers import Tokenizer
    global TOK
    TOK = Tokenizer.from_file(TOKENIZER)
    rng = random.Random(20261231)
    quality = {}
    examples = {}
    for name in PROFILES:
        files = [r["resolved"] for r in results if r["profile"] == name]
        per = []
        flag_counts = collections.Counter()
        kinds = collections.Counter()
        ex = []
        for _ in range(a.samples):
            f = rng.choice(files)
            arr = np.memmap(f, dtype=np.uint16, mode="r")
            n = int(arr.size)
            if n < 20:
                continue
            pos = rng.randrange(0, n - 1)
            start, end = extract_doc(arr, pos)
            seg = np.asarray(arr[start:min(end, start + 1500)], dtype=np.int64).tolist()
            if not seg:
                continue
            flags, kind, text = quality_flags(seg)
            for fl in flags:
                flag_counts[fl] += 1
            kinds[kind] += 1
            per.append({"len": int(end - start), "flags": flags, "kind": kind, "head": text[:160]})
            if flags and len(ex) < 6:
                ex.append({"flags": flags, "len": int(end - start), "head": text[:200]})
        quality[name] = {"sampled": len(per), "flag_counts": dict(flag_counts), "kinds": dict(kinds),
                         "mean_len": round(float(np.mean([p["len"] for p in per])), 1) if per else None,
                         "flag_rate": {k: round(v / max(1, len(per)), 3) for k, v in flag_counts.items()},
                         "samples": per[:8]}
        examples[name] = ex

    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_shards": len(results),
        "file_duplicates": file_dups,
        "path_aliases": path_aliases,
        "agg": agg,
        "sampled_doc_overlap": overlap,
        "quality": quality,
        "quality_examples": examples,
        "sec": round(time.time() - t0, 1),
    }
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    print("=== file dup groups ===", flush=True)
    for k, v in list(file_dups.items())[:30]:
        print("  ", k[:12], "->", v)
    print("=== path alias groups ===", flush=True)
    for k, v in list(path_aliases.items())[:30]:
        print("  ", k.split("/")[-2:], "->", v)
    print("=== doc stats / top token ===", flush=True)
    for name, v in agg.items():
        d = v["doc_stats"]
        print(f"{name:14s} docs={d['n_docs']:>9,} med={d['p50']:>7.0f} p99={d['p99']:>8.0f} max={d['max']:>9} "
              f"lt16={d['lt16']:>7,} gt100k={d['gt100k']:>4} maxrun={v['max_run']:>6} runs>=32={v['runs_ge32']:>6} "
              f"top1={v['top10'][0]['tok']}:{v['top10'][0]['share']:.3f} distinct={v['distinct_tokens']}", flush=True)
    print("=== sampled doc overlap ===", flush=True)
    for o in overlap[:30]:
        print(f"  {o['a']:14s} x {o['b']:14s} matches={o['match_hashes']:>4} fracA={o['frac_a']} fracB={o['frac_b']}", flush=True)
    print("=== quality flags ===", flush=True)
    for name, v in quality.items():
        print(f"{name:14s} n={v['sampled']:>3} {v['flag_rate']} kinds={v['kinds']}", flush=True)
    print(f"wrote {out_path} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
