# -*- coding: utf-8 -*-
"""Build test<->source paired code corpus from codeparrot-clean (2026-12-11).

Two stages:
  index  : scan shards -> {(repo,path): (shard,size)} + basename index + test list; resolve pairs
  build  : re-scan shards to fetch only needed content -> assemble docs -> tokenize -> uint16 bin

Pairing rules (priority order):
  a0  same dir      test_<name>.py / <name>_test.py  ->  <name>.py
  a1  tests dir     <dir>/tests[/...]/<X>           ->  <dir>/[<X>]
  b   repo-wide     basename <name>.py anywhere in the same repo (nearest by path suffix)

Filters: license contains gpl/agpl/lgpl -> drop; __init__.py as target -> drop;
         doc >200_000 chars -> drop; encoded doc <200 tokens -> drop.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import os
import pathlib
import pickle
import random
import time

import numpy as np
from tokenizers import Tokenizer

DL = "/root/autodl-tmp/_dl/codeparrot"
WORK = pathlib.Path("/root/autodl-tmp/_cp_work")
OUT = pathlib.Path("/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed2/code_pairs")
STATS = pathlib.Path("/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed2/_code_pairs_stats.json")
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"

EOS = 1
MAX_CHARS = 200_000
MIN_TOK = 200
TARGET_TOKENS = 200_000_000
PART_TOKENS = 50_000_000
EST_CPT = 3.6                     #: chars per token for code (measured ~3.6)
SEED = 20261211
TEST_DIRS = {"tests", "test", "testing"}


# ---------------------------------------------------------------- helpers
def shard_paths(limit: int | None = None) -> list[str]:
    fs = sorted(p for p in pathlib.Path(DL).glob("*.json.gz"))
    return fs[:limit] if limit else fs


def iter_docs(path: str):
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                yield None


def is_copyleft(lic: str | None) -> str | None:
    """Return 'agpl' / 'lgpl' / 'gpl' if the license is copyleft else None."""
    low = (lic or "").lower()
    if "agpl" in low:
        return "agpl"
    if "lgpl" in low:
        return "lgpl"
    if "gpl" in low:
        return "gpl"
    return None


def is_test_base(b: str) -> bool:
    return b.startswith("test_") or b.endswith("_test.py") or b == "test.py"


def is_test_path(path: str) -> bool:
    parts = path.split("/")
    b = parts[-1]
    if not b.endswith(".py") or b in ("__init__.py", "conftest.py"):
        return False
    if is_test_base(b):
        return True
    return any(p in TEST_DIRS for p in parts[:-1])


def _suffix_score(d1: str, d2: str) -> int:
    a = d1.split("/") if d1 else []
    b = d2.split("/") if d2 else []
    n = 0
    while n < min(len(a), len(b)) and a[-1 - n] == b[-1 - n]:
        n += 1
    return n


def resolve_pair(repo: str, tpath: str, files: dict, bns: dict):
    """files: path -> (shard,size); bns: basename -> [path]. Return (src_path, size, rank) or None."""
    parts = tpath.split("/")
    b = parts[-1]
    d = "/".join(parts[:-1])
    in_tests = any(p in TEST_DIRS for p in parts[:-1])

    def join(dd: str, nm: str) -> str:
        return (dd + "/" + nm) if dd else nm

    stem = None
    if b.startswith("test_") and b.endswith(".py") and len(b) > 8:
        stem = b[5:-3]
    elif b.endswith("_test.py") and len(b) > 8:
        s = b[:-8]
        if s and not s.startswith("test_"):
            stem = s

    ordered: list[tuple[int, str]] = []
    if stem:
        ordered.append((0, join(d, stem + ".py")))
        if in_tests:
            parent = d.rsplit("/", 1)[0] if "/" in d else ""
            ordered.append((1, join(parent, stem + ".py")))
    elif in_tests:
        parent = d.rsplit("/", 1)[0] if "/" in d else ""
        ordered.append((1, join(parent, b)))

    for rank, cand in ordered:
        if cand != tpath and cand in files and not is_test_path(cand):
            return cand, files[cand][1], rank

    # rule b: same basename anywhere in the repo, nearest by path suffix
    names = [stem + ".py"] if stem else ([b] if in_tests else [])
    best = None
    for nm in names:
        for cand in bns.get(nm, ()):
            if cand == tpath or is_test_path(cand) or cand not in files:
                continue
            cdir = cand.rsplit("/", 1)[0] if "/" in cand else ""
            key = (_suffix_score(d, cdir), -cand.count("/"))
            if best is None or key > best[0]:
                best = (key, cand)
    if best:
        return best[1], files[best[1]][1], 2
    return None


# ---------------------------------------------------------------- stage: index
def _scan_shard(sh: str):
    repo_files: dict[str, dict[str, tuple[int, int]]] = {}
    repo_bn: dict[str, dict[str, list[str]]] = {}
    tests: list[tuple[str, str]] = []
    st = collections.Counter()
    lic = collections.Counter()
    si = int(os.path.basename(sh).split("-")[-1].split(".")[0])

    for d in iter_docs(sh):
        if d is None:
            st["badjson"] += 1
            continue
        repo = d.get("repo_name") or ""
        path = d.get("path") or ""
        if not repo or not path:
            st["badmeta"] += 1
            continue
        st["docs"] += 1
        lic[(d.get("license") or "").lower() or "(none)"] += 1
        if d.get("autogenerated"):
            st["autogen"] += 1
        cl = len(d.get("content") or "")
        try:
            size = int(d.get("size") or cl)
        except Exception:
            size = cl
        st["chars"] += size

        cp = is_copyleft(d.get("license"))
        if cp:
            st["drop_copyleft"] += 1
            st["lic_" + cp] += 1
            continue
        if size <= 0 or size > MAX_CHARS:
            st["drop_size"] += 1
            continue
        if not path.endswith(".py"):
            st["drop_nonpy"] += 1
            continue

        repo_files.setdefault(repo, {})
        if path in repo_files[repo]:
            st["dup_path"] += 1
            continue
        repo_files[repo][path] = (si, size)
        bn = path.rsplit("/", 1)[-1]
        repo_bn.setdefault(repo, {}).setdefault(bn, []).append(path)
        if is_test_path(path):
            tests.append((repo, path))
    return repo_files, repo_bn, tests, st, lic


def _scan_shard_star(sh: str):
    return _scan_shard(sh)


def stage_index(limit: int | None, workers: int) -> None:
    import multiprocessing as mp

    WORK.mkdir(parents=True, exist_ok=True)
    shards = shard_paths(limit)
    print(f"[index] {len(shards)} shards, workers={workers}", flush=True)
    t0 = time.time()

    repo_files: dict[str, dict[str, tuple[int, int]]] = {}
    repo_bn: dict[str, dict[str, list[str]]] = {}
    tests: list[tuple[str, str]] = []
    st = collections.Counter()
    lic = collections.Counter()

    ctx = mp.get_context("fork")
    with ctx.Pool(workers) as pool:
        for i, (rf, rb, ts, s1, l1) in enumerate(pool.imap_unordered(_scan_shard_star, shards)):
            for repo, d1 in rf.items():
                dst = repo_files.setdefault(repo, {})
                for p, v in d1.items():
                    dst.setdefault(p, v)
            for repo, d1 in rb.items():
                dst = repo_bn.setdefault(repo, {})
                for bn, lst in d1.items():
                    dst.setdefault(bn, []).extend(lst)
            tests.extend(ts)
            st.update(s1)
            lic.update(l1)
            print(f"  [{i + 1}/{len(shards)}] repos={len(repo_files):,} "
                  f"files={sum(len(v) for v in repo_files.values()):,} "
                  f"tests={len(tests):,} elapsed={time.time() - t0:.0f}s", flush=True)

    n_files = sum(len(v) for v in repo_files.values())
    print(f"[index] scanned {st['docs']:,} docs · {st['chars'] / 1e9:.2f}G chars · "
          f"{len(repo_files):,} repos · {n_files:,} clean files · {len(tests):,} test files · "
          f"{time.time() - t0:.0f}s", flush=True)

    # ---- resolve pairs
    t1 = time.time()
    pairs = []
    no_src = 0
    by_rule = collections.Counter()
    for repo, tpath in tests:
        files = repo_files.get(repo)
        if not files:
            no_src += 1
            continue
        r = resolve_pair(repo, tpath, files, repo_bn.get(repo, {}))
        if r is None:
            no_src += 1
            continue
        spath, ssize, rank = r
        tsize = files[tpath][1]
        rule = "a" if rank <= 1 else "b"
        by_rule[rule] += 1
        est = (ssize + tsize + 60) / EST_CPT
        pairs.append({
            "repo": repo, "src": spath, "test": tpath, "rule": rule,
            "src_size": ssize, "test_size": tsize, "est_tok": est,
            "est_chars": ssize + tsize,
        })
    est_tok = sum(p["est_tok"] for p in pairs)
    print(f"[index] pairs={len(pairs):,} (a={by_rule['a']:,} b={by_rule['b']:,}) · "
          f"no_source={no_src:,} · est {est_tok / 1e6:.1f}M tok · {time.time() - t1:.0f}s", flush=True)

    meta = {
        "shards": [os.path.basename(s) for s in shards],
        "scan": dict(st),
        "license_hist": dict(lic.most_common(40)),
        "repos": len(repo_files),
        "files": n_files,
        "tests": len(tests),
        "no_source": no_src,
        "by_rule": dict(by_rule),
        "est_tok": est_tok,
        "secs": time.time() - t0,
    }
    with (WORK / "pairs.pkl").open("wb") as f:
        pickle.dump({"pairs": pairs, "meta": meta}, f, protocol=4)
    print(f"[index] saved {WORK / 'pairs.pkl'}", flush=True)


# ---------------------------------------------------------------- stage: build
_NEEDED: set = set()
_DL: str = DL


def _init_fetch(needed: set, dl: str) -> None:
    global _NEEDED, _DL
    _NEEDED = needed
    _DL = dl


def _fetch_shard(sh: str) -> dict:
    """Return {(repo,path): content} for docs in this shard that we need."""
    out = {}
    needed = _NEEDED
    for d in iter_docs(sh):
        if d is None:
            continue
        repo = d.get("repo_name") or ""
        path = d.get("path") or ""
        if (repo, path) in needed:
            c = d.get("content")
            if c:
                out[(repo, path)] = c
    return out


def _doc(repo: str, spath: str, test: str, src: str, tst: str) -> str:
    return f"# repo: {repo}\n# file: {spath}\n{src}\n# tests\n{tst}"


def stage_build(limit: int | None, workers: int, target: int) -> None:
    import multiprocessing as mp

    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("clean__part-*.bin"):
        old.unlink()

    with (WORK / "pairs.pkl").open("rb") as f:
        blob = pickle.load(f)
    pairs, meta = blob["pairs"], blob["meta"]
    print(f"[build] {len(pairs):,} pairs from index · est {meta['est_tok'] / 1e6:.1f}M tok", flush=True)

    # order: rule a first, then shortest pairs first (better signal/noise); shuffle within
    rng = random.Random(SEED)
    a = [p for p in pairs if p["rule"] == "a"]
    b = [p for p in pairs if p["rule"] == "b"]
    for lst in (a, b):
        rng.shuffle(lst)
        lst.sort(key=lambda p: p["est_chars"])       #: stable -> shuffled tie order
    ordered = a + b

    needed = set()
    for p in ordered:
        needed.add((p["repo"], p["src"]))
        needed.add((p["repo"], p["test"]))
    print(f"[build] fetching content for {len(needed):,} files on {limit or 'all'} shards", flush=True)

    t0 = time.time()
    content: dict[tuple[str, str], str] = {}
    shards = shard_paths(limit)
    ctx = mp.get_context("fork")
    with ctx.Pool(workers, initializer=_init_fetch, initargs=(needed, DL)) as pool:
        for i, part in enumerate(pool.imap_unordered(_fetch_shard, shards)):
            content.update(part)
            if (i + 1) % 4 == 0 or i + 1 == len(shards):
                print(f"  fetched {i + 1}/{len(shards)} shards · {len(content):,} files · "
                      f"{time.time() - t0:.0f}s", flush=True)
    print(f"[build] content for {len(content):,}/{len(needed):,} files · "
          f"{sum(len(v) for v in content.values()) / 1e9:.2f}G chars · {time.time() - t0:.0f}s", flush=True)

    tok = Tokenizer.from_file(TOK)
    tok.no_padding()
    tok.no_truncation()
    print(f"[build] tokenizer vocab={tok.get_vocab_size():,} · target={target / 1e6:.0f}M", flush=True)

    st = collections.Counter()
    by_rule = collections.Counter()
    by_ext = collections.Counter()
    repo_count = collections.Counter()
    parts_info = []
    samples_all: list[dict] = []
    seen_doc: set = set()
    seen_src: set = set()
    seen_test: set = set()

    part_idx = 0
    fo = None
    part_tokens = 0
    total_tokens = 0
    t1 = time.time()

    def open_part():
        nonlocal fo, part_tokens
        fo = (OUT / f"clean__part-{part_idx:03d}.bin").open("wb")
        part_tokens = 0

    open_part()
    for p in ordered:
        if total_tokens >= target:
            break
        key_s = (p["repo"], p["src"])
        key_t = (p["repo"], p["test"])
        src = content.get(key_s)
        tst = content.get(key_t)
        if not src or not tst:
            st["drop_missing"] += 1
            continue
        hs = hashlib.blake2b(src.encode("utf-8", "replace"), digest_size=16).digest()
        if hs in seen_src:
            st["drop_src_dup"] += 1
            continue
        ht = hashlib.blake2b(tst.encode("utf-8", "replace"), digest_size=16).digest()
        if ht in seen_test:
            st["drop_test_dup"] += 1
            continue
        text = _doc(p["repo"], p["src"], p["test"], src, tst)
        hd = hashlib.blake2b(text.encode("utf-8", "replace"), digest_size=16).digest()
        if hd in seen_doc:
            st["drop_doc_dup"] += 1
            continue
        ids = tok.encode(text, add_special_tokens=False).ids
        if len(ids) < MIN_TOK:
            st["drop_short"] += 1
            continue
        if max(ids) > 65535:
            st["drop_overflow"] += 1
            continue
        seen_src.add(hs)
        seen_test.add(ht)
        seen_doc.add(hd)

        arr = np.asarray(ids, dtype=np.uint16)
        fo.write(arr.tobytes())
        fo.write(np.asarray([EOS], dtype=np.uint16).tobytes())
        n = len(arr) + 1
        total_tokens += n
        part_tokens += n
        st["docs"] += 1
        st["tokens"] += n
        st["content_ids"] += len(arr)
        st["chars"] += len(text)
        by_rule[p["rule"]] += 1
        by_ext[p["src"].rsplit(".", 1)[-1]] += 1
        repo_count[p["repo"]] += 1
        samples_all.append({"repo": p["repo"], "source": p["src"], "test": p["test"],
                            "rule": p["rule"], "chars": len(text), "tokens": n,
                            "source_chars": len(src), "test_chars": len(tst)})
        if part_tokens >= PART_TOKENS and total_tokens < target:
            fo.close()
            parts_info.append({"file": f"clean__part-{part_idx:03d}.bin",
                               "tokens": part_tokens, "bytes": os.path.getsize(OUT / f"clean__part-{part_idx:03d}.bin")})
            part_idx += 1
            open_part()
            print(f"  part {part_idx - 1} closed · total {total_tokens / 1e6:.1f}M tok · "
                  f"{st['docs']:,} docs · {time.time() - t1:.0f}s", flush=True)
        if st["docs"] % 20000 == 0:
            print(f"  {st['docs']:,} docs · {total_tokens / 1e6:.1f}M tok · "
                  f"short={st['drop_short']:,} dup={st['drop_src_dup'] + st['drop_test_dup'] + st['drop_doc_dup']:,} · "
                  f"{total_tokens / max(1e-9, time.time() - t1) / 1e6:.1f}M tok/s", flush=True)
    fo.close()
    parts_info.append({"file": f"clean__part-{part_idx:03d}.bin", "tokens": part_tokens,
                       "bytes": os.path.getsize(OUT / f"clean__part-{part_idx:03d}.bin")})

    # verify size/2 == tokens+docs per part
    verify_ok = True
    for pi in parts_info:
        n_ids = os.path.getsize(OUT / pi["file"]) // 2
        pi["ids"] = n_ids
        if n_ids != pi["tokens"]:
            verify_ok = False
    total_ids = sum(pi["ids"] for pi in parts_info)
    docs = st["docs"]
    verify = bool(verify_ok and total_ids == st["content_ids"] + docs == total_tokens)

    samples = random.Random(SEED).sample(samples_all, min(20, len(samples_all)))
    result = {
        "source": "codeparrot/codeparrot-clean via https://hf-mirror.com",
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "shards_used": len(shard_paths(limit)),
        "shard_names": [os.path.basename(s) for s in shard_paths(limit)],
        "index": meta,
        "build": {
            "docs": docs,
            "tokens": total_tokens,
            "content_tokens": st["content_ids"],
            "eos_tokens": docs,
            "total_ids_on_disk": total_ids,
            "verify_size_half_eq_tokens_plus_docs": verify,
            "tokens_per_doc": total_tokens / max(1, docs),
            "chars_per_token": st["chars"] / max(1, total_tokens),
            "target_tokens": target,
            "parts": parts_info,
            "by_rule": dict(by_rule),
            "by_ext": dict(by_ext.most_common(10)),
            "top_repos": dict(repo_count.most_common(25)),
            "drops": {k: v for k, v in sorted(st.items()) if k.startswith("drop_")},
            "secs": time.time() - t1,
        },
        "samples": samples,
    }
    STATS.parent.mkdir(parents=True, exist_ok=True)
    STATS.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "state.json").write_text(json.dumps({
        "tokens": total_tokens, "docs": docs, "shards": [p["file"] for p in parts_info],
        "source": "codeparrot-clean test<->source pairs", "eos": EOS, "dtype": "uint16",
        "tokenizer": "tokenizer65k",
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: result["build"][k] for k in
                      ("docs", "tokens", "verify_size_half_eq_tokens_plus_docs", "tokens_per_doc",
                       "chars_per_token", "by_rule", "by_ext", "drops")},
                     ensure_ascii=False, indent=1), flush=True)
    print(f"[build] wrote {len(parts_info)} part(s) · {total_tokens / 1e6:.2f}M tok · "
          f"stats={STATS}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["index", "build", "both"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--target", type=int, default=TARGET_TOKENS)
    a = ap.parse_args()
    if a.stage in ("index", "both"):
        stage_index(a.limit, a.workers)
    if a.stage in ("build", "both"):
        stage_build(a.limit, a.workers, a.target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
