#!/usr/bin/env python3
"""Read-only full-bucket audit of anneal corpus code18d on 002.

Outputs /root/_audit_all18d.json
Phases:
  1. stat all shards (size/2 = actual tokens), symlink targets
  2. full-file EOS count (streaming) -> exact doc count + EOS density + trailing EOS
  3. per-bucket textual sampling: <=2 shards, first 4M tokens head + 1M token tail
  4. cross-bucket dedupe: up to 300 doc sha1 per bucket
  5. anomaly flags
"""
import os, sys, json, time, hashlib, random, statistics, zlib
import numpy as np
from tokenizers import Tokenizer

BASE = '/root/autodl-tmp/corpus-v2-full-v8ianneal-code18d'
OUT = '/root/_audit_all18d.json'
HEAD_TOK = 4_000_000
TAIL_TOK = 1_000_000
DEDUPE_DOCS = 300
DEDUPE_MAX_TOK = 64_000_000
SCAN_CHUNK_BYTES = 64 * 1024 * 1024

TEMPLATE_WORDS = ["版权所有", "登录", "注册", "http", "下载App", "扫描二维码",
                  "免责声明", "责任编辑", "点击查看", "公众号", "转载"]
LICENSE_WORDS = ["Copyright", "Licensed under", "SPDX"]
CODE_FEATS = ["def ", "class ", "import ", "function ", "#include", "=>", "();",
              "};", "```", "<?php", "public static", "func ", "fn ", "SELECT "]

ZH_BUCKETS = {"new_zh", "new_zh_mnbvc", "new_zh_tech", "new_edu_zh", "new_law_zh",
              "new_bio_zh", "new_math_zh", "new_reason_zh", "new_dialogue_zh",
              "new_story_zh", "new_letter_zh", "new_fiction_zh", "new_oss_zh",
              "new_rpg_rules", "extra_zh_story", "new_encyclopedia", "new_subject",
              "new_k12", "new_letter", "new_instr_zh", "new_user_dialogue",
              "table_rag", "replay_zh"}
CODE_BUCKETS = {"code_add", "code_dl", "code_dl2", "code_gold", "new_project_code",
                "new_foreign_code", "replay_code"}
EN_BUCKETS = {"new_foreign_en", "replay_en", "new_foreign_math", "replay_math",
              "instr", "new_behavior"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_tokens(f, offset_tok, n_tok):
    with open(f, 'rb') as fh:
        fh.seek(offset_tok * 2)
        b = fh.read(n_tok * 2)
    return np.frombuffer(b, dtype='<u2').copy()


def split_docs(a, eos):
    idx = np.flatnonzero(a == eos)
    if idx.size == 0:
        return [(0, a.size)] if a.size else []
    starts = np.concatenate(([0], idx + 1))
    ends = np.concatenate((idx, [a.size]))
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e > s]


def han_count(s):
    c = 0
    for ch in s:
        o = ord(ch)
        if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF:
            c += 1
    return c


def doc_stats(text):
    s = text.strip()
    n = len(s)
    if n == 0:
        return None
    measure = s if n <= 3_000_000 else s[:3_000_000]
    nonws = sum(1 for ch in measure if not ch.isspace())
    han = han_count(measure)
    low = measure.lower()
    tpl = [w for w in TEMPLATE_WORDS if w in measure]
    lic = [w for w in LICENSE_WORDS if w in measure]
    code = any(w in measure for w in CODE_FEATS)
    return {"chars": n, "cjk": round(han / nonws, 4) if nonws else 0.0,
            "tpl": len(tpl) > 0, "tpl_words": tpl, "lic": len(lic) > 0,
            "code": bool(code), "has_http": "http" in low}


def doc_hash(seg):
    return hashlib.sha1(seg.astype('<u2').tobytes()).hexdigest()[:16]


def main():
    t_all = time.time()
    m = json.load(open(os.path.join(BASE, 'manifest.json')))
    EOS = int(m['eos'])
    vmap = {int(k): v for k, v in m.get('vocab_size', {}).items()} if isinstance(m.get('vocab_size'), dict) else {}
    tk = Tokenizer.from_file(m['tokenizer'])
    vocab_size = tk.get_vocab_size()
    log(f"manifest loaded: {len(m['profiles'])} profiles, eos={EOS}, vocab={vocab_size}")

    profiles = m['profiles']
    names = list(profiles.keys())
    only = None
    for i, a in enumerate(sys.argv):
        if a == '--only' and i + 1 < len(sys.argv):
            only = [x.strip() for x in sys.argv[i + 1].split(',') if x.strip()]
    if only:
        names = [n for n in names if n in only]
        log(f"--only filter -> {names}")

    # ---------- phase 1: stat ----------
    shard_info = {}
    for name in names:
        rows = []
        for s in profiles[name]['shards']:
            p = os.path.join(BASE, name, s['file'])
            row = {"file": s['file'], "declared": int(s['tokens'])}
            try:
                st = os.stat(p)
                row["actual"] = int(st.st_size) // 2
                row["bytes"] = int(st.st_size)
                row["target"] = os.path.realpath(p)
                row["is_link"] = os.path.islink(p)
            except FileNotFoundError:
                row["missing"] = True
                row["actual"] = 0
                row["bytes"] = 0
            rows.append(row)
        shard_info[name] = rows
    tot_actual = sum(r['actual'] for rows in shard_info.values() for r in rows)
    tot_bytes = sum(r['bytes'] for rows in shard_info.values() for r in rows)
    log(f"phase1 done: {sum(len(v) for v in shard_info.values())} shards, "
        f"actual tokens={tot_actual/1e9:.3f}B, bytes={tot_bytes/1e9:.2f}GB, "
        f"elapsed={time.time()-t_all:.1f}s")

    # shared targets across buckets
    target_map = {}
    for name, rows in shard_info.items():
        for r in rows:
            if r.get('target'):
                target_map.setdefault(r['target'], []).append(f"{name}/{r['file']}")

    # ---------- phase 2: full EOS scan ----------
    log("phase2: full-file EOS scan start")
    t2 = time.time()
    done_bytes = 0
    for name in names:
        for r in shard_info[name]:
            if r.get('missing') or r['bytes'] == 0:
                r['eos'] = 0
                r['last_tok'] = None
                continue
            p = os.path.join(BASE, name, r['file'])
            neos = 0
            last = None
            with open(p, 'rb') as fh:
                while True:
                    b = fh.read(SCAN_CHUNK_BYTES)
                    if not b:
                        break
                    a = np.frombuffer(b, dtype='<u2')
                    if a.size:
                        neos += int(np.count_nonzero(a == EOS))
                        last = int(a[-1])
                    done_bytes += len(b)
            r['eos'] = neos
            r['last_tok'] = last
            r['last_is_eos'] = (last == EOS)
        log(f"  {name}: bytes={sum(x['bytes'] for x in shard_info[name])/1e9:.2f}GB "
            f"done_total={done_bytes/1e9:.1f}GB elapsed={time.time()-t2:.1f}s")
    log(f"phase2 done in {time.time()-t2:.1f}s")

    # ---------- phase 3: per-bucket sampling ----------
    log("phase3: textual sampling")
    t3 = time.time()
    out = {}
    for name in names:
        t_b = time.time()
        rows = shard_info[name]
        avail = [r for r in rows if not r.get('missing') and r['actual'] > 0]
        avail.sort(key=lambda r: -r['actual'])
        rng = random.Random(1818 + zlib.crc32(name.encode()) % 9973)
        picks = avail[:1]
        if len(avail) > 1:
            picks.append(rng.choice(avail[1:]))
        actual_sum = sum(r['actual'] for r in rows)
        declared_sum = sum(r['declared'] for r in rows)
        eos_sum = sum(r.get('eos', 0) for r in rows)

        b = {"name": name, "n_shards": len(rows),
             "declared_tokens": declared_sum, "actual_tokens": actual_sum,
             "train_tokens": int(profiles[name]['train_tokens']),
             "sample_weight": float(profiles[name]['sample_weight']),
             "docs": eos_sum,
             "eos_per_200k": round(eos_sum / (actual_sum / 200_000), 2) if actual_sum else None,
             "shards_ending_eos": sum(1 for r in rows if r.get('last_is_eos')),
             "shards_missing": sum(1 for r in rows if r.get('missing')),
             "shard_end_eos_frac": round(sum(1 for r in rows if r.get('last_is_eos')) / len(rows), 3) if rows else None,
             "sampled_shards": []}

        doc_pool = []      # (shard_row, start_tok, end_tok)
        hash_pool = []
        for r in picks:
            p = os.path.join(BASE, name, r['file'])
            n = r['actual']
            htok = min(HEAD_TOK, n)
            head = read_tokens(p, 0, htok)
            docs = split_docs(head, EOS)
            truncated = htok < n
            if truncated and docs:
                docs = docs[:-1]  # last segment incomplete
            tail_off = max(0, n - min(TAIL_TOK, n))
            tail = read_tokens(p, tail_off, min(TAIL_TOK, n))
            tail_eos = int(np.count_nonzero(tail == EOS))
            srow = {"file": r['file'], "actual": n, "head_tokens": htok,
                    "head_docs": len(docs),
                    "head_eos_per_200k": round(len(docs) / (htok / 200_000), 2) if htok else None,
                    "tail_tokens": int(tail.size), "tail_eos": tail_eos,
                    "last_tok": r.get('last_tok'), "last_is_eos": r.get('last_is_eos')}
            b["sampled_shards"].append(srow)
            for (s0, e0) in docs:
                doc_pool.append((p, s0, e0))
                hash_pool.append(doc_hash(head[s0:e0]))

        # extra streaming to reach DEDUPE_DOCS hashes (only if head windows too sparse)
        if len(hash_pool) < DEDUPE_DOCS and picks:
            r = picks[0]
            p = os.path.join(BASE, name, r['file'])
            n = r['actual']
            off = min(HEAD_TOK, n)
            budget = DEDUPE_MAX_TOK
            while len(hash_pool) < DEDUPE_DOCS and off < n and budget >= 2_000_000:
                step = min(8_000_000, n - off, budget)
                a = read_tokens(p, off, step)
                segs = split_docs(a, EOS)
                for (s0, e0) in segs:
                    if e0 < a.size and a[e0] == EOS:
                        hash_pool.append(doc_hash(a[s0:e0]))
                off += step
                budget -= step

        b["docs_hashed"] = len(hash_pool)
        sel = rng.sample(hash_pool, min(DEDUPE_DOCS, len(hash_pool))) if hash_pool else []
        b["dedupe_hashes"] = sel
        b["within_dup_rate"] = round(1 - len(set(sel)) / len(sel), 4) if sel else None

        # quality: decode sample docs
        if doc_pool:
            k = min(20, len(doc_pool))
            chosen = rng.sample(doc_pool, k)
            stats = []
            for (p_, s0, e0) in chosen:
                seg = read_tokens(p_, s0, min(e0 - s0, 2_000_000))
                try:
                    txt = tk.decode(seg.tolist())
                except Exception as ex:  # pragma: no cover
                    continue
                st = doc_stats(txt)
                if st:
                    stats.append(st)
            if stats:
                med = lambda key: round(statistics.median([x[key] for x in stats]), 4)
                b["quality"] = {
                    "n_docs_sampled": len(stats),
                    "median_chars": med("chars"),
                    "median_cjk": med("cjk"),
                    "mean_cjk": round(statistics.mean([x['cjk'] for x in stats]), 4),
                    "code_rate": round(sum(x['code'] for x in stats) / len(stats), 4),
                    "tpl_rate": round(sum(x['tpl'] for x in stats) / len(stats), 4),
                    "lic_rate": round(sum(x['lic'] for x in stats) / len(stats), 4),
                    "http_rate": round(sum(x['has_http'] for x in stats) / len(stats), 4),
                    "min_chars": min(x['chars'] for x in stats),
                    "max_chars": max(x['chars'] for x in stats),
                    "tpl_word_hits": {w: sum(1 for x in stats if w in x['tpl_words']) for w in TEMPLATE_WORDS},
                }
        out[name] = b
        log(f"  {name}: shards={len(rows)} actual={actual_sum/1e9:.3f}B docs={eos_sum} "
            f"eos/200k={b['eos_per_200k']} q={b.get('quality', {}).get('median_chars')} "
            f"t={time.time()-t_b:.1f}s")
    log(f"phase3 done in {time.time()-t3:.1f}s")

    # ---------- phase 4: cross-bucket dup ----------
    log("phase4: cross-bucket dedupe")
    hmaps = {n: set(out[n]['dedupe_hashes']) for n in names}
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, c = names[i], names[j]
            inter = len(hmaps[a] & hmaps[c])
            if inter:
                denom = min(len(hmaps[a]), len(hmaps[c])) or 1
                pairs.append({"a": a, "b": c, "shared": inter,
                              "frac_of_min": round(inter / denom, 4)})
    pairs.sort(key=lambda x: (-x['shared'], -x['frac_of_min']))
    focus = {}
    for a, c in [("new_zh", "new_zh_mnbvc"), ("replay_code", "new_foreign_code"),
                 ("replay_en", "new_foreign_en")]:
        hit = [p for p in pairs if {p['a'], p['b']} == {a, c}]
        focus[f"{a}|{c}"] = hit[0] if hit else {"a": a, "b": c, "shared": 0, "frac_of_min": 0.0}

    # ---------- phase 5: flags ----------
    log("phase5: flags")
    flags = {}
    for n in names:
        b = out[n]
        fs = []
        if b['eos_per_200k'] is not None and b['eos_per_200k'] < 20:
            fs.append(f"EOS密度低 {b['eos_per_200k']}/200k (<20)")
        if b['shard_end_eos_frac'] is not None and b['shard_end_eos_frac'] < 1.0:
            fs.append(f"{b['n_shards']-b['shards_ending_eos']}/{b['n_shards']} shard 末尾非 EOS")
        q = b.get('quality') or {}
        cjk = q.get('median_cjk')
        if cjk is not None:
            if n in ZH_BUCKETS and cjk < 0.3:
                fs.append(f"CJK 异常低 median={cjk} (<0.3, 中文桶)")
            if n in (EN_BUCKETS | CODE_BUCKETS) and cjk > 0.2:
                fs.append(f"CJK 异常高 median={cjk} (>0.2, 英/代码桶)")
        if q.get('tpl_rate', 0) > 0.3:
            fs.append(f"样板词 {q['tpl_rate']:.0%} (>30%)")
        if q.get('lic_rate', 0) > 0.3:
            fs.append(f"license {q['lic_rate']:.0%} (>30%)")
        wd = b.get('within_dup_rate')
        if wd is not None and wd > 0.05:
            fs.append(f"桶内重复 {wd:.1%} (>5%)")
        d = b['declared_tokens'] or 1
        if b['actual_tokens'] and abs(b['actual_tokens'] - d) / d > 0.05:
            fs.append(f"实际/声明 tokens 差 {(b['actual_tokens']-d)/d:+.1%} (>5%)")
        t = b['train_tokens'] or 1
        if b['actual_tokens'] and abs(b['actual_tokens'] - t) / t > 0.05:
            fs.append(f"实际/train_tokens 差 {(b['actual_tokens']-t)/t:+.1%} (>5%)")
        xdup = [p for p in pairs if n in (p['a'], p['b']) and p['frac_of_min'] > 0.05]
        if xdup:
            top = max(xdup, key=lambda p: p['frac_of_min'])
            other = top['b'] if top['a'] == n else top['a']
            fs.append(f"跨桶重复 {top['frac_of_min']:.1%} with {other}")
        flags[n] = fs

    result = {
        "generated_at": time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        "corpus": BASE,
        "manifest": {k: m.get(k) for k in ('eos', 'tokenizer', 'corpus_version', 'total_train_tokens', 'total_sample_weight', 'notes')},
        "vocab_size_check": {"tokenizer_vocab": vocab_size},
        "totals": {"shards": sum(len(v) for v in shard_info.values()),
                   "actual_tokens": tot_actual, "bytes": tot_bytes,
                   "profiles": len(names)},
        "profiles": out,
        "shared_target_files": {k: v for k, v in target_map.items() if len(v) > 1},
        "cross_dup_top": pairs[:60],
        "focus_pairs": focus,
        "flags": flags,
        "elapsed_s": round(time.time() - t_all, 1),
    }
    with open(OUT, 'w', encoding='utf-8') as fh:
        json.dump(result, fh, ensure_ascii=False, indent=1)
    log(f"wrote {OUT} in {time.time()-t_all:.1f}s")


if __name__ == '__main__':
    main()
