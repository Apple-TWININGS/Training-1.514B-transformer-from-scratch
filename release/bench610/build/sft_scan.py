# -*- coding: utf-8 -*-
"""给定 items/gold，扫描 v3 + v5 SFT 的 8-gram 交集（q / gold / check 三处）。

供 rewrite_sft.py 反复调用。扫描一遍约 2 分钟；用 ahocorasick 一次扫完。
"""
from __future__ import annotations

import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve()
PKG = HERE.parents[1]
V3 = Path(r"D:\from-laptop\_v3_195k.jsonl")
V5 = Path(r"D:\from-laptop\_v5_200k.jsonl")


def norm(t: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", (t or "").lower())


def grams(t: str, n: int = 8) -> set[str]:
    t = norm(t)
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def check_strings(obj, out=None):
    out = [] if out is None else out
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            check_strings(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            check_strings(v, out)
    return out


def fields_of(item, gold_text):
    return {"q": item["q"], "gold": gold_text,
            "check": "\n".join(check_strings(item.get("check") or {}))}


def scan(items, gold, paths=(V3, V5), verbose=True):
    """返回 {qid: {tag: {field: [grams]}}} 只含有命中的题。"""
    field_text = {}
    gram_map = defaultdict(list)
    for it in items:
        qid = int(it["id"])
        f = fields_of(it, gold[qid])
        field_text[qid] = f
        for name, text in f.items():
            for g in grams(text):
                gram_map[g].append((qid, name))
    if verbose:
        print(f"scan: {len(items)} items, {len(gram_map)} unique 8-grams", flush=True)
    import ahocorasick
    A = ahocorasick.Automaton()
    for g in gram_map:
        A.add_word(g, g)
    A.make_automaton()
    out = {str(it["id"]): {"v3": defaultdict(set), "v5": defaultdict(set)}
           for it in items}
    for tag, path in zip(("v3", "v5"), paths):
        t0 = time.time()
        n = 0
        with Path(path).open(encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except Exception:                               # noqa: BLE001
                    continue
                p = norm(obj.get("prompt") or "")
                if len(p) < 8:
                    continue
                n += 1
                for _end, g in A.iter(p):
                    for qid, name in gram_map[g]:
                        out[str(qid)][tag][name].add(g)
        if verbose:
            print(f"  {tag}: {n} prompts, {time.time() - t0:.0f}s", flush=True)
    result = {}
    for qid, d in out.items():
        rec = {tag: {k: sorted(v) for k, v in d[tag].items() if v}
               for tag in ("v3", "v5")}
        if rec["v3"] or rec["v5"]:
            result[qid] = rec
    return result


def summary(hits):
    v3 = sum(1 for q in hits if hits[q]["v3"])
    v5 = sum(1 for q in hits if hits[q]["v5"])
    by_field = defaultdict(int)
    for q, rec in hits.items():
        for tag in ("v3", "v5"):
            for name, gs in rec[tag].items():
                if gs:
                    by_field[(tag, name)] += 1
    return {"v3": v3, "v5": v5, "union": len(hits), "fields": dict(by_field)}
