#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""CPT v2 数据审计（2026-12-31，在 002 上跑）。

审计对象：CPT v2 3B 主配方 / 1B pilot 将用到的 15 个来源 profile。
输出：<corpus>/_audit_v2_20261231.json + 控制台摘要。

做什么：
  1. 盘点每个 profile 的分片、软链可达性、字节数（uint16 => tokens=bytes//2）；
  2. 全量 EOS 完整性扫描：EOS=1 计数、零 token、相邻 EOS、首/末 token、空文档；
  3. 评测污染扫描：把 610-v3(299+125+200) + general140_v25 + GSM8K-100 的题目
     tokenize 成 10-gram，在全部训练分片里用 64-bit rolling hash 全量检索，命中后
     做逐 token 精确校验（只报告真正命中的）；短题(<10 token) 无法做 10-gram，单独列出；
  4. 每个 profile 抽 1 段 240 token 解码样本，供人工看质量；
  5. 汇总已有 QA 文件（EOS QA、sample20 flag 汇总、validation、过滤统计等）。

用法：
  /root/miniconda3/bin/python /root/_audit_cpt_v2_20261231.py --scan
  /root/miniconda3/bin/python /root/_audit_cpt_v2_20261231.py          # 复用已有扫描结果，只重算抽样/QA
"""
from __future__ import annotations

import argparse
import collections
import json
import os

# 必须在 import numpy 之前设：否则每个 spawn worker 会被 OpenBLAS 开出 ~64 个线程，
# 8-24 个 worker 互相抢核（实测 8 worker 时 CPU 只有 1%，看起来像卡死）。
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import pathlib
import random
import sys
import time

import numpy as np

np.seterr(over="ignore")  # uint64 乘法回绕是预期行为

B = pathlib.Path("/root/autodl-tmp/corpus-knowledge-cpt")
BASE_CKPT = pathlib.Path("/root/autodl-tmp/ckpt_a3/latest.pt")
TOKENIZER = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
OUT = B / "_audit_v2_20261231.json"

# bucket -> 来源。weight 规则：
#   full-pool 来源：3B 配方用整个池子，pilot(1B) sample_weight = round(tokens/3)
#   sub-pool 来源：3B 配方只采一部分，pilot weight = round(3B_weight/3)，见 FIXED_WEIGHT_3B
PROFILES = collections.OrderedDict([
    # reasoning / math 31%
    ("new_reasoning",  dict(bucket="reasoning",  srcs=["cpt_new/reasoning"],             note="new OpenMathReasoning (8 shards)")),
    ("math_extra",     dict(bucket="reasoning",  srcs=["cpt_extra/math"],                note="reasoning_bins + new_foreign_math (8 shards)")),
    # english 21%
    ("new_english",    dict(bucket="english",    srcs=["cpt_new/english"],               note="new FineWeb-Edu (5 shards)")),
    ("extra_en",       dict(bucket="english",    srcs=["cpt_extra/general/en"],          note="replay_en 100M + new_foreign_en 60M")),
    # knowledge 23%
    ("encyclopedia",   dict(bucket="knowledge",  srcs=["cpt_v19/new_encyclopedia"],      note="V19 filtered zhwiki+zh_edu (exam/personal-summary templates dropped)")),
    ("subject",        dict(bucket="knowledge",  srcs=["cpt800m_clean/subject"],         note="clean subject QA (2 shards)")),
    ("edu",            dict(bucket="knowledge",  srcs=["cpt800m_clean/edu"],             note="clean zh education (1 shard)")),
    ("k12",            dict(bucket="knowledge",  srcs=["cpt800m_clean/k12"],             note="clean k12 (1 shard)")),
    # code 13%
    ("code_extra",     dict(bucket="code",       srcs=["cpt_extra/general/code"],        note="go/rust/java/cpp 150M")),
    ("code_clean",     dict(bucket="code",       srcs=["cpt800m_clean/code"],            note="clean new_foreign_code, pool 704.6M, 3B weight 250M")),
    # replay 11% (old clean pools; 3B weights: 200/80/30/20/11 M)
    ("old_wiki",       dict(bucket="replay",     srcs=["cpt_v18_mix/old_wiki"],          note="old clean wiki, 3B weight 200M")),
    ("old_core_code",  dict(bucket="replay",     srcs=["cpt_v19/old_core_code"],         note="old license/password-masked code, 3B weight 80M")),
    ("old_math",       dict(bucket="replay",     srcs=["cpt_v18_mix/old_math"],          note="old clean math, 3B weight 30M")),
    ("old_en",         dict(bucket="replay",     srcs=["cpt_v18_mix/old_en"],            note="old clean en, 3B weight 20M")),
    ("old_multicode",  dict(bucket="replay",     srcs=["cpt_v18_mix/old_multicode"],     note="old clean multicode, 3B weight 11M")),
])
FIXED_WEIGHT_3B = {
    "code_clean": 250_000_000,
    "old_wiki": 200_000_000,
    "old_core_code": 80_000_000,
    "old_math": 30_000_000,
    "old_en": 20_000_000,
    "old_multicode": 11_000_000,
}

EVAL_FILES = [
    ("610_v3",    "docs/bench/bench300-v3-1123.json",       "q"),
    ("610_tool",  "dist/20261122/bench/tool_125.json",      "q"),
    ("610_supp",  "dist/20261122/bench/supp_200.json",      "q"),
    ("general140", "docs/bench/general140_v25.jsonl",       "q"),
    ("gsm8k100",  "docs/bench/external_small/gsm8k_100.jsonl", "question"),
]
EVAL_ROOT = pathlib.Path("/root/repo")
NGRAM = 10
CHUNK = 4_000_000
B_HASH = 0x9E3779B97F4A7C15  # odd => invertible mod 2^64


# --------------------------------------------------------------------------
# 小工具
# --------------------------------------------------------------------------
def file_list(dirs):
    out = []
    for d in dirs:
        p = B / d
        if not p.exists():
            out.append(("__MISSING_DIR__", str(p), None, False))
            continue
        fs = sorted(p.glob("*.bin"))
        if not fs:
            out.append(("__NO_BIN__", str(p), None, False))
        for f in fs:
            out.append((f.name, str(f), f.resolve(), f.is_symlink()))
    return out


def profile_shards(spec):
    return file_list(spec["srcs"])


def all_shards():
    rows = []
    for name, spec in PROFILES.items():
        for fname, path, resolved, is_link in profile_shards(spec):
            rows.append((name, fname, path, str(resolved) if resolved else None, is_link))
    return rows


# --------------------------------------------------------------------------
# rolling hash n-gram
# --------------------------------------------------------------------------
def powers_array(base, m):
    """[base^0, base^1, ..., base^(m-1)] mod 2^64 (uint64 wrap), O(log m)."""
    p = np.array([1], dtype=np.uint64)
    cur = np.uint64(base % (1 << 64))
    while len(p) < m:
        p = np.concatenate([p, p * cur])
        cur = cur * cur
    return p[:m]


def ngram_hashes(tok, L, powb, invpow):
    """Hashes of all L-grams of tok (uint64)."""
    t = np.asarray(tok, dtype=np.uint64)
    m = t.size
    if m < L:
        return np.empty(0, dtype=np.uint64)
    prod = t * powb[:m]
    C = np.empty(m + 1, dtype=np.uint64)
    C[0] = 0
    np.cumsum(prod, dtype=np.uint64, out=C[1:])
    S = C[L:m + 1] - C[:m - L + 1]
    return S * invpow[:m - L + 1]


# ---- 全局（fork 给 worker 共享）----
EVAL_SORTED = None
EVAL_MAP = None
POWB = None
INVPOW = None
L_HASH = NGRAM


def build_eval_index(tokenizer, L=L_HASH):
    global EVAL_SORTED, EVAL_MAP, POWB, INVPOW
    POWB = powers_array(B_HASH, CHUNK)
    INVPOW = powers_array(pow(B_HASH, -1, 1 << 64), CHUNK)
    ev_map = collections.defaultdict(list)
    short = []
    info = {}
    for set_name, rel, field in EVAL_FILES:
        p = EVAL_ROOT / rel
        if not p.is_file():
            info[set_name] = {"error": "missing", "path": str(p)}
            continue
        if p.suffix == ".jsonl":
            items = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        else:
            d = json.loads(p.read_text(encoding="utf-8"))
            items = d if isinstance(d, list) else d.get("items", [])
        n = 0
        for it in items:
            q = str(it.get(field, "") or "")
            ids = tokenizer.encode(q).ids
            if len(ids) < L:
                short.append({"set": set_name, "id": it.get("id"), "tokens": len(ids), "q": q[:160]})
                continue
            hs = ngram_hashes(ids, L, POWB, INVPOW)
            for k, h in enumerate(hs.tolist()):
                key = (set_name, it.get("id"))
                ev_map[h].append({"set": set_name, "id": it.get("id"), "k": k, "tokens": ids[k:k + L]})
                n += 1
        info[set_name] = {"n_items": len(items), "n_ngrams": n}
    EVAL_SORTED = np.array(sorted(ev_map.keys()), dtype=np.uint64)
    EVAL_MAP = dict(ev_map)
    info["_ngram"] = L
    info["_short_items_lt_%d_tokens" % L] = short
    return info


def _init_worker(eval_sorted, eval_map, L):
    """spawn worker 初始化：接收 eval 索引 + 重算 powers（避免 fork 线程状态问题）。"""
    global EVAL_SORTED, EVAL_MAP, POWB, INVPOW, L_HASH
    EVAL_SORTED = eval_sorted
    EVAL_MAP = eval_map
    POWB = powers_array(B_HASH, CHUNK)
    INVPOW = powers_array(pow(B_HASH, -1, 1 << 64), CHUNK)
    L_HASH = L


def scan_shard(args):
    """worker: EOS stats + contamination hits for one shard."""
    profile, fname, path, resolved, is_link = args
    a = np.memmap(path, dtype=np.uint16, mode="r")
    n = int(a.size)
    eos = zero = adj = 0
    prev_eos = False
    for s in range(0, n, CHUNK):
        w = np.asarray(a[s:s + CHUNK])
        eos += int((w == 1).sum())
        zero += int((w == 0).sum())
        if w.size > 1:
            adj += int(((w[:-1] == 1) & (w[1:] == 1)).sum())
        if prev_eos and w.size and w[0] == 1:
            adj += 1
        prev_eos = bool(w.size and w[-1] == 1)
    first = int(a[0]) if n else None
    last = int(a[-1]) if n else None

    # 带重叠的循环：下一块从上一块末尾前 L-1 个 token 开始，保证跨块窗口也被覆盖
    hits = []
    hit_count = 0
    s = 0
    while s < n:
        e = min(n, s + CHUNK)
        w = np.asarray(a[s:e])
        m = int(w.size)
        if m >= L_HASH:
            t = w.astype(np.uint64)
            prod = t * POWB[:m]
            C = np.empty(m + 1, dtype=np.uint64)
            C[0] = 0
            np.cumsum(prod, dtype=np.uint64, out=C[1:])
            S = C[L_HASH:m + 1] - C[:m - L_HASH + 1]
            H = S * INVPOW[:m - L_HASH + 1]
            idx = np.searchsorted(EVAL_SORTED, H)
            valid = idx < EVAL_SORTED.size
            safe = np.minimum(idx, max(0, EVAL_SORTED.size - 1))
            hm = valid & (EVAL_SORTED[safe] == H)
            for i in np.nonzero(hm)[0]:
                key = int(H[i])
                win = tuple(int(x) for x in w[i:i + L_HASH])
                for ent in EVAL_MAP.get(key, []):
                    if tuple(ent["tokens"]) == win:
                        hit_count += 1
                        if len(hits) < 20:
                            hits.append({
                                "offset_tok": int(s + i), "profile": profile,
                                "eval": f"{ent['set']}:{ent['id']}",
                            })
        if e >= n:
            break
        s = e - (L_HASH - 1)

    return {
        "profile": profile, "file": fname, "path": path,
        "resolved": resolved, "is_symlink": bool(is_link),
        "target_exists": bool(resolved and os.path.exists(resolved)),
        "bytes": int(n * 2), "tokens": n,
        "first_token": first, "last_token": last,
        "eos": eos, "zero_tokens": zero, "adjacent_eos": adj,
        "hits": hits, "hit_count": hit_count,
    }


# --------------------------------------------------------------------------
# 抽样
# --------------------------------------------------------------------------
def decode_samples(tokenizer, n_per_profile=1, ntok=240):
    from tokenizers import Tokenizer  # noqa
    rng = random.Random(20261231)
    out = {}
    for name, spec in PROFILES.items():
        files = [r for f in profile_shards(spec) if (r := f[1])]
        files = [f for f in files if os.path.exists(f)]
        if not files:
            out[name] = {"error": "no files"}
            continue
        samples = []
        for _ in range(n_per_profile):
            f = rng.choice(files)
            a = np.memmap(f, dtype=np.uint16, mode="r")
            n = int(a.size)
            if n <= ntok + 4:
                start = 0
            else:
                start = rng.randrange(0, n - ntok - 1)
            w = np.asarray(a[start:start + ntok]).tolist()
            text = tokenizer.decode(w, skip_special_tokens=False)
            samples.append({"file": os.path.basename(f), "offset_tok": int(start),
                            "ntok": len(w), "text": text})
        out[name] = samples
    return out


# --------------------------------------------------------------------------
# QA 摘要
# --------------------------------------------------------------------------
def _digest(o, depth=0, max_list=3, max_str=260):
    if depth > 4:
        return "..."
    if isinstance(o, dict):
        return {k: _digest(v, depth + 1) for k, v in list(o.items())[:40]}
    if isinstance(o, list):
        return {"_len": len(o), "_first": [_digest(x, depth + 1) for x in o[:max_list]]}
    if isinstance(o, str):
        return o[:max_str]
    return o


def load_qa():
    qa = {}
    def load(name, rel, transform=None):
        p = B / rel
        if not p.is_file():
            qa[name] = {"_missing": str(p)}
            return
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            qa[name] = transform(d) if transform else _digest(d)
        except Exception as e:  # noqa
            qa[name] = {"_error": f"{type(e).__name__}: {e}"}
    load("v19_eos_qa", "cpt_v19_mix/_qa1_eos.json")
    load("v19_sample20", "cpt_v19_mix/_qa20_v19_summary.json")
    def vf(d):
        return {k: ({kk: vv for kk, vv in v.items() if kk != "files"} if isinstance(v, dict) else v) for k, v in d.items()}
    load("encyclopedia_verify_final", "cpt_new/encyclopedia/_verify_final.json", vf)
    def rv(d):
        return {k: v for k, v in d.items() if k != "per_shard"}
    load("reasoning_validation", "cpt_new/reasoning/_reasoning_validation.json", rv)
    load("math_extra_validation", "cpt_extra/math/_math_extra_validation.json", rv)
    def fs(d):
        return {k: v for k, v in d.items() if k not in ("source_files", "output_files")}
    load("encyclopedia_filter_stats", "cpt_v19/new_encyclopedia/_encyclopedia_filter_stats.json", fs)
    # 其余 QA 文件：给键名/结构摘要，具体数值按需再读
    for nm, rel in [("extra_qa20", "cpt_extra/general/_extra_qa20.json"),
                    ("extra_stats", "cpt_extra/general/_extra_stats.json"),
                    ("qa_encyclopedia", "cpt_new/encyclopedia/_qa_encyclopedia.json"),
                    ("v19_qa20", "cpt_v19/_v19_qa20.json")]:
        p = B / rel
        if p.is_file():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                qa[nm + "_topkeys"] = list(d.keys()) if isinstance(d, dict) else f"list[{len(d)}]"
                if isinstance(d, dict):
                    for k in list(d.keys())[:6]:
                        qa[f"{nm}_{k}"] = _digest(d[k])
            except Exception as e:  # noqa
                qa[nm + "_error"] = str(e)
    return qa


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", action="store_true", help="跑全量 EOS + 污染扫描（约几分钟）")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--ngram", type=int, default=NGRAM)
    ap.add_argument("--out", default="")
    ap.add_argument("--skip-reuse", action="store_true", help="忽略已有 out JSON，重新开始")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--no-samples", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    out_path = pathlib.Path(a.out) if a.out else OUT
    result = {}
    if out_path.is_file() and not a.skip_reuse:
        try:
            result = json.loads(OUT.read_text(encoding="utf-8"))
        except Exception:
            result = {}

    result["generated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    result["base_ckpt"] = {"path": str(BASE_CKPT), "size": BASE_CKPT.stat().st_size if BASE_CKPT.exists() else None}

    # 1) inventory
    inv = {}
    for name, spec in PROFILES.items():
        rows = []
        for fname, path, resolved, is_link in profile_shards(spec):
            if fname.startswith("__"):
                rows.append({"error": fname, "path": path})
                continue
            p = pathlib.Path(path)
            rows.append({
                "file": fname, "path": path,
                "resolved": str(resolved) if resolved else None,
                "is_symlink": is_link,
                "target_exists": bool(resolved and resolved.exists()),
                "bytes": p.stat().st_size if resolved and resolved.exists() else None,
                "tokens": (resolved.stat().st_size // 2) if resolved and resolved.exists() else None,
            })
        toks = sum(r["tokens"] for r in rows if r.get("tokens"))
        inv[name] = {
            "bucket": spec["bucket"], "note": spec["note"], "srcs": spec["srcs"],
            "shards": rows, "n_shards": sum(1 for r in rows if r.get("tokens") is not None),
            "tokens": toks, "bytes": toks * 2,
            "broken": [r for r in rows if r.get("tokens") is None],
            "even_bytes_ok": all((r["tokens"] or 0) * 2 == r["bytes"] for r in rows if r.get("tokens")),
        }
    result["inventory"] = inv

    # 权重/占比（pilot = 3B 配方 / 3）
    weights = {}
    for name, spec in PROFILES.items():
        if name in FIXED_WEIGHT_3B:
            w3 = FIXED_WEIGHT_3B[name]
        else:
            w3 = inv[name]["tokens"]
        weights[name] = {"weight_3b": w3, "weight_pilot": round(w3 / 3)}
    result["weights"] = weights
    result["pilot_total_weight"] = sum(v["weight_pilot"] for v in weights.values())
    result["bucket_tokens_3b"] = {}
    result["bucket_weight_pilot"] = {}
    for name, spec in PROFILES.items():
        b = spec["bucket"]
        result["bucket_tokens_3b"][b] = result["bucket_tokens_3b"].get(b, 0) + (FIXED_WEIGHT_3B.get(name, inv[name]["tokens"]))
        result["bucket_weight_pilot"][b] = result["bucket_weight_pilot"].get(b, 0) + weights[name]["weight_pilot"]

    # 2+3) scan
    if a.scan:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(TOKENIZER)
        ev_info = build_eval_index(tokenizer, a.ngram)
        result["eval_index"] = ev_info
        print("eval index:", json.dumps({k: v for k, v in ev_info.items() if not k.startswith("_")}, ensure_ascii=False), flush=True)
        rows = all_shards()
        print(f"scanning {len(rows)} shards with {a.workers} workers ...", flush=True)
        import multiprocessing as mp
        # 注意：不能用 fork —— 父进程已初始化 tokenizers 的线程池，fork 出来的 worker
        # 会在 futex 上死锁（实测 24 个 worker 4 分钟几乎零 CPU/零读盘）。
        ctx = mp.get_context("spawn")
        scan = []
        with ctx.Pool(a.workers, initializer=_init_worker,
                      initargs=(EVAL_SORTED, EVAL_MAP, a.ngram)) as pool:
            for i, r in enumerate(pool.imap_unordered(scan_shard, rows)):
                scan.append(r)
                if (i + 1) % 8 == 0 or (i + 1) == len(rows):
                    print(f"  {i+1}/{len(rows)} {r['profile']}/{r['file']} hits={r['hit_count']} elapsed={time.time()-t0:.0f}s", flush=True)
        scan.sort(key=lambda r: (list(PROFILES).index(r["profile"]), r["file"]))
        result["scan"] = scan
        # aggregate
        agg = {}
        for name in PROFILES:
            rs = [r for r in scan if r["profile"] == name]
            agg[name] = {
                "n_shards": len(rs),
                "tokens": sum(r["tokens"] for r in rs),
                "eos": sum(r["eos"] for r in rs),
                "docs": sum(r["eos"] for r in rs),
                "zero_tokens": sum(r["zero_tokens"] for r in rs),
                "adjacent_eos": sum(r["adjacent_eos"] for r in rs),
                "start_eos": sum(1 for r in rs if r["first_token"] == 1),
                "tail_ok": sum(1 for r in rs if r["last_token"] == 1),
                "hit_count": sum(r["hit_count"] for r in rs),
                "bad_shards": [
                    {"file": r["file"], "eos": r["eos"], "zero": r["zero_tokens"],
                     "adj": r["adjacent_eos"], "first": r["first_token"], "last": r["last_token"]}
                    for r in rs if r["last_token"] != 1 or r["first_token"] == 1 or r["adjacent_eos"] or r["zero_tokens"]
                ],
            }
        result["agg"] = agg
        print("=== aggregate ===", flush=True)
        for k, v in agg.items():
            print(f"{k:14s} tokens={v['tokens']:>12,} eos={v['eos']:>9,} tail_ok={v['tail_ok']}/{v['n_shards']} "
                  f"start_eos={v['start_eos']} adj={v['adjacent_eos']} zero={v['zero_tokens']} hits={v['hit_count']}", flush=True)

    # 4) samples
    if not a.no_samples:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(TOKENIZER)
        result["samples"] = decode_samples(tokenizer, n_per_profile=a.samples)
        print("=== samples (truncated) ===", flush=True)
        for k, v in result["samples"].items():
            for s in v:
                if isinstance(s, dict) and "text" in s:
                    print(f"--- {k} [{s['file']} @{s['offset_tok']}] {s['text'][:220]!r}", flush=True)

    # 5) QA
    result["qa"] = load_qa()

    result["ngram"] = a.ngram
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out_path} ({out_path.stat().st_size/1024:.0f} KB) in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
