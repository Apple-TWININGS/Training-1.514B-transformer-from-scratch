# -*- coding: utf-8 -*-
"""Independence check for docs/bench/bench_new_20261216.jsonl.

All comparisons use text after removing punctuation/whitespace (Unicode P/Z/C):

  exact   : normalized question == normalized reference question
  near    : char 6-gram Jaccard >= 0.5
  contain : any 8-gram of the eval question occurs in a reference question

References: the three 610 sets, docs/bench/open20_v2.jsonl, and the SFT corpus
.cache/mix_v7.dedup.jsonl (prompt field only, read-only).

For the 10 `tool` items the shared tool-list / output-format scaffolding is
allowed to be similar by the bench spec, so the primary check uses the task
body ("任务：" .. "作答要求：") for those items. Full-question scaffolding
hits are counted separately in `tool_fullq` for transparency.
"""
from __future__ import annotations

import collections
import json
import pathlib
import re
import unicodedata

ROOT = pathlib.Path(__file__).resolve().parents[2]
NEW = ROOT / "docs/bench/bench_new_20261216.jsonl"
CORPUS = ROOT / ".cache/mix_v7.dedup.jsonl"
REFS = [
    ("bench300-v3-1123", ROOT / "docs/bench/bench300-v3-1123.json"),
    ("tool_125", ROOT / "dist/20261122/bench/tool_125.json"),
    ("supp_200", ROOT / "dist/20261122/bench/supp_200.json"),
]
OPEN = ROOT / "docs/bench/open20_v2.jsonl"
OUT = ROOT / ".cache/bench_new_independence.json"


def norm(s: str) -> str:
    return "".join(ch for ch in s if not (ch.isspace() or unicodedata.category(ch)[0] in "PZC"))


def grams(t: str, n: int) -> set[str]:
    return {t[i:i + n] for i in range(len(t) - n + 1)} if len(t) >= n else set()


def load_refs():
    refs = []
    for name, p in REFS:
        for it in json.loads(p.read_text(encoding="utf-8")):
            refs.append((name, it.get("id"), it.get("q", "")))
    for line in OPEN.read_text(encoding="utf-8").splitlines():
        if line.strip():
            it = json.loads(line)
            refs.append(("open20_v2", it.get("id"), it.get("q", "")))
    return refs


def compare_q(q: str, refs):
    a = norm(q)
    ga, g8 = grams(a, 6), grams(a, 8)
    exact, near, contain = [], [], []
    best = (0.0, None)
    for name, rid, text in refs:
        b = norm(text)
        if a == b:
            exact.append((name, rid))
        gb = grams(b, 6)
        if ga or gb:
            j = len(ga & gb) / max(1, len(ga | gb))
            if j > best[0]:
                best = (j, (name, rid))
            if j >= 0.5:
                near.append((name, rid, round(j, 3)))
        if g8:
            common = g8 & grams(b, 8)
            if common:
                contain.append((name, rid, sorted(common)[:2]))
    return exact, near, contain, best


def tool_task(q: str) -> str:
    m = re.search(r"任务：(.*?)\n作答要求：", q, re.S)
    return m.group(1).strip() if m else q


def ref_tool_task(q: str) -> str:
    lines = q.split("\n")
    if lines and lines[0].startswith("可用工具"):
        body = []
        for ln in lines[1:]:
            if ln.startswith("只输出"):
                break
            body.append(ln)
        return "\n".join(body).strip()
    return q


def main() -> int:
    items = [json.loads(l) for l in NEW.read_text(encoding="utf-8").splitlines() if l.strip()]
    refs = load_refs()
    report = {"n": len(items), "dims": dict(collections.Counter(it["dim"] for it in items)),
              "refs": dict(collections.Counter(n for n, _, _ in refs)), "items": []}
    # check text: task body for tool items, full q otherwise
    texts = {}
    for it in items:
        texts[it["id"]] = tool_task(it["q"]) if it["dim"] == "tool" else it["q"]

    # ---- 610 + open20 ----
    tot = {"exact": 0, "near": 0, "contain": 0}
    tool_fullq = {"exact": 0, "near": 0, "contain": 0, "details": []}
    for it in items:
        exact, near, contain, best = compare_q(texts[it["id"]], refs)
        for k, v in (("exact", exact), ("near", near), ("contain", contain)):
            tot[k] += len(v)
        report["items"].append({"id": it["id"], "dim": it["dim"],
                                "exact": exact, "near": near, "contain": contain,
                                "max_j": round(best[0], 4), "max_j_ref": best[1]})
        if exact or near or contain:
            print(f"[REF] id={it['id']} {it['dim']} exact={exact} near={near} "
                  f"contain={[(a, b, c[:1]) for a, b, c in contain[:6]]}")
        if it["dim"] == "tool":
            e2, n2, c2, _ = compare_q(it["q"], refs)
            for k, v in (("exact", e2), ("near", n2), ("contain", c2)):
                tool_fullq[k] += len(v)
            if e2 or n2 or c2:
                tool_fullq["details"].append({"id": it["id"], "contain_n": len(c2),
                                              "gram": c2[0][2][0] if c2 else None})
    report["ref"] = tot
    report["tool_fullq_ref"] = tool_fullq
    print(f"refs: exact={tot['exact']} near={tot['near']} contain={tot['contain']} "
          f"| tool full-q scaffolding hits: exact={tool_fullq['exact']} near={tool_fullq['near']} "
          f"contain={tool_fullq['contain']}")

    # ---- corpus ----
    eval_norm = {norm(t): qid for qid, t in texts.items()}
    eval6 = set()
    eval8_owner = collections.defaultdict(list)
    for qid, t in texts.items():
        a = norm(t)
        eval6 |= grams(a, 6)
        for g in grams(a, 8):
            eval8_owner[g].append(qid)
    eval8 = set(eval8_owner)
    # auxiliary: full tool q 8-grams (for transparency)
    tool_full8_owner = collections.defaultdict(list)
    for it in items:
        if it["dim"] == "tool":
            for g in grams(norm(it["q"]), 8):
                tool_full8_owner[g].append(it["id"])
    tool_full8 = set(tool_full8_owner)

    post = {g: [] for g in eval6}
    corp_norm = []
    corpus_exact = []
    corpus_contain = collections.defaultdict(list)
    tool_full_contain = collections.defaultdict(set)
    n_lines = 0
    with CORPUS.open(encoding="utf-8") as f:
        for ln_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            n_lines += 1
            t = norm(json.loads(line).get("prompt") or "")
            idx = len(corp_norm)
            corp_norm.append(t)
            if t in eval_norm:
                corpus_exact.append((eval_norm[t], ln_no))
            g6 = grams(t, 6)
            for g in g6 & eval6:
                post[g].append(idx)
            g8 = grams(t, 8)
            hit = g8 & eval8
            if hit:
                for g in hit:
                    for qid in eval8_owner[g]:
                        corpus_contain[qid].append([ln_no, g])
            hit2 = g8 & tool_full8
            if hit2:
                for g in hit2:
                    for qid in tool_full8_owner[g]:
                        tool_full_contain[qid].add(g)
    print(f"corpus lines={n_lines}; exact={len(corpus_exact)}; contain_ids={len(corpus_contain)}; "
          f"tool-fullq-contain_ids={len(tool_full_contain)}")

    # near vs corpus (candidates = share >=1 6-gram, so exact)
    corpus_near, maxj = [], []
    gram_cache = {}
    for qid, t in texts.items():
        a = norm(t)
        ga = grams(a, 6)
        cand = set()
        for g in ga:
            if post.get(g):
                cand.update(post[g])
        best_j, best_idx = 0.0, None
        for idx in cand:
            gb = gram_cache.get(idx)
            if gb is None:
                gb = grams(corp_norm[idx], 6)
                if len(gram_cache) < 50000:
                    gram_cache[idx] = gb
            j = len(ga & gb) / max(1, len(ga | gb))
            if j > best_j:
                best_j, best_idx = j, idx
        maxj.append({"id": qid, "max_j": round(best_j, 4)})
        if best_j >= 0.5:
            corpus_near.append({"id": qid, "j": round(best_j, 4),
                                "prompt": corp_norm[best_idx][:100]})
    report["corpus"] = {
        "lines": n_lines,
        "exact": corpus_exact,
        "contain": {str(k): v[:40] for k, v in corpus_contain.items()},
        "contain_n": len(corpus_contain),
        "near": corpus_near,
        "near_n": len(corpus_near),
        "max_j_overall": max((x["max_j"] for x in maxj), default=0),
        "max_j_items": sorted(maxj, key=lambda x: -x["max_j"])[:5],
    }
    report["tool_fullq_corpus"] = {
        "contain_ids": len(tool_full_contain),
        "detail": {str(k): sorted(v)[:4] for k, v in tool_full_contain.items()},
    }
    print(f"corpus: exact={len(corpus_exact)} near={len(corpus_near)} contain_ids={len(corpus_contain)} "
          f"max_j={report['corpus']['max_j_overall']}")
    if corpus_exact:
        print("  corpus exact:", corpus_exact[:10])
    if corpus_contain:
        for k, v in list(corpus_contain.items()):
            print(f"  corpus contain id={k}: {v[:10]}")
    if corpus_near:
        print("  corpus near:", corpus_near[:10])
    if tool_full_contain:
        print("  tool full-q corpus contain (scaffolding, allowed):",
              {k: sorted(v)[:3] for k, v in list(tool_full_contain.items())[:10]})

    report["ok"] = (tot["exact"] == tot["near"] == tot["contain"] == 0
                    and not corpus_exact and not corpus_near and not corpus_contain)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("OK" if report["ok"] else "HITS FOUND", "->", OUT)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
