# -*- coding: utf-8 -*-
"""Clean & dedupe all generated fiction: shorts, novels, story collections, murder-mystery scripts."""
from __future__ import annotations

import hashlib
import json
import pathlib
import re

import numpy as np

BASE = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\.cache")
OUT = BASE / "fiction_pool"
SH, K, BANDS, JAC = 8, 64, 16, 0.80
PRIMES = np.array([2654435761, 40503, 2246822519, 3266489917, 374761393,
                   668265263, 1274126177, 2147483647], dtype=np.uint64)
PERMS = np.array([((j * 0x9E3779B97F4A7C15) & ((1 << 63) - 1)) for j in range(K)], dtype=np.uint64)


def norm_text(t):
    t = (t or "").replace("\r\n", "\n")
    t = re.sub(r"\n{4,}", "\n\n\n", t).strip()
    return t


def shingles(t, n=SH):
    t = re.sub(r"\s+", "", t)
    return {t[i:i + n] for i in range(0, max(0, len(t) - n + 1), 2)}


def sig(sh):
    if not sh:
        return np.full(K, 2**63 - 1, dtype=np.uint64)
    arr = np.array([int(hashlib.blake2b(s.encode(), digest_size=8).hexdigest(), 16) & ((1 << 63) - 1)
                    for s in sh], dtype=np.uint64)
    return np.min(arr[None, :] ^ PERMS[:, None], axis=1)


def load_sources():
    docs = []

    def add(text, kind, title=""):
        t = norm_text(text)
        if len(t) < 400:
            return
        docs.append({"kind": kind, "title": title, "text": t})

    p = BASE / "fiction_mix" / "fiction_mix.jsonl"
    if p.exists():
        for line in open(p, encoding="utf-8"):
            d = json.loads(line)
            if d.get("kind") == "novel":
                add("《" + d.get("title", "") + "》\n" + "\n\n".join(d.get("chapters") or []), "novel", d.get("title", ""))
            else:
                add(d.get("text", ""), "short", d.get("theme", ""))
    p = BASE / "story60" / "story60.jsonl"
    if p.exists():
        for line in open(p, encoding="utf-8"):
            d = json.loads(line)
            add("《" + d.get("title", "") + "》\n" + "\n\n".join(d.get("chapters") or []), "story60", d.get("title", ""))
    p = BASE / "story20" / "story20.jsonl"
    if p.exists():
        for line in open(p, encoding="utf-8"):
            d = json.loads(line)
            add(d.get("text", ""), "story20", d.get("topic", ""))
    p = BASE / "story_letter" / "story_letter.jsonl"
    if p.exists():
        for line in open(p, encoding="utf-8"):
            d = json.loads(line)
            if d.get("tag") == "story":
                add(d.get("answer", ""), "story_letter", d.get("tag", ""))
    for name in ["murdermystery20", "murdermystery20b"]:
        p = BASE / name / (name + ".jsonl")
        if p.exists():
            for line in open(p, encoding="utf-8"):
                d = json.loads(line)
                add((d.get("part1", "") + "\n\n" + d.get("part2", "")), "murdermystery", d.get("theme", ""))
    p = BASE / "shorts200" / "shorts200.jsonl"
    if p.exists():
        for line in open(p, encoding="utf-8"):
            d = json.loads(line)
            add(d.get("text", ""), "short200", d.get("theme", ""))
    return docs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    docs = load_sources()
    print("loaded", len(docs), "chars", sum(len(d["text"]) for d in docs), flush=True)
    # exact dedupe on first 300 chars
    seen, uniq = set(), []
    for d in docs:
        key = re.sub(r"\s+", "", d["text"][:300])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(d)
    print("exact dedupe", len(uniq), flush=True)
    # near-dup MinHash
    bands = {}
    keep = []
    dropped = 0
    for d in uniq:
        s = sig(shingles(d["text"]))
        dup = False
        for bi in range(BANDS):
            h = hashlib.sha1(s[bi * (K // BANDS):(bi + 1) * (K // BANDS)].tobytes()).hexdigest()
            for prev in bands.get((bi, h), []):
                if float(np.mean(s == prev)) >= JAC:
                    dup = True
                    break
            if dup:
                break
        if dup:
            dropped += 1
            continue
        for bi in range(BANDS):
            h = hashlib.sha1(s[bi * (K // BANDS):(bi + 1) * (K // BANDS)].tobytes()).hexdigest()
            bands.setdefault((bi, h), []).append(s)
        keep.append(d)
    print("near-dup dropped", dropped, "kept", len(keep), flush=True)
    with open(OUT / "fiction_clean.jsonl", "w", encoding="utf-8") as f:
        for d in keep:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    from collections import Counter
    print(Counter(d["kind"] for d in keep))
    print("TOTAL chars", sum(len(d["text"]) for d in keep))
    print("OUT", OUT / "fiction_clean.jsonl")


if __name__ == "__main__":
    main()
