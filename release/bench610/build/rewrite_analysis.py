# -*- coding: utf-8 -*-
"""定位 304 道题在 q / gold / check 三处与 v3、v5 SFT 的 8-gram 交集。

输出 build/rewrite_hits.json：
  {qid: {"v3": {"q": [grams], "gold": [...], "check": [...]},
          "v5": {...}}}
以及逐维/逐字段汇总。后续 rewrite_sft.py 用它做改写验收。
"""
from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve()
PKG = HERE.parents[1]
sys.path.insert(0, str(HERE))

V3 = Path(r"D:\from-laptop\_v3_195k.jsonl")
V5 = Path(r"D:\from-laptop\_v5_200k.jsonl")


def norm(t: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", (t or "").lower())


def grams(t: str, n: int = 8) -> set[str]:
    t = norm(t)
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def check_strings(obj, out=None):
    """递归收集 check 里所有字符串（含 dict 的 key，宁可多查）。"""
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


def load_jsonl(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> int:
    import ahocorasick
    items = load_jsonl(PKG / "items/610.jsonl")
    gold = {int(r["qid"]): r["gold"] for r in load_jsonl(PKG / "items/gold.jsonl")}
    fields = {}
    gram_map: dict[str, list] = defaultdict(list)
    for it in items:
        qid = int(it["id"])
        f = {"q": it["q"], "gold": gold[qid], "check": "\n".join(check_strings(it["check"]))}
        fields[qid] = f
        for name, text in f.items():
            for g in grams(text):
                gram_map[g].append((qid, name))
    print("items", len(items), "unique 8-grams", len(gram_map))
    A = ahocorasick.Automaton()
    for g in gram_map:
        A.add_word(g, g)
    A.make_automaton()

    result = {str(it["id"]): {"v3": defaultdict(set), "v5": defaultdict(set)} for it in items}
    for tag, path in (("v3", V3), ("v5", V5)):
        t0 = time.time()
        n = 0
        with path.open(encoding="utf-8") as f:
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
                        result[str(qid)][tag][name].add(g)
        print(tag, "prompts", n, "sec", round(time.time() - t0, 1))

    out = {}
    for qid, d in result.items():
        rec = {}
        for tag in ("v3", "v5"):
            rec[tag] = {k: sorted(v) for k, v in d[tag].items()}
        if rec["v3"] or rec["v5"]:
            out[qid] = rec
    (HERE.parent / "rewrite_hits.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                   encoding="utf-8")

    by_dim = Counter()
    both = Counter()
    for it in items:
        qid = str(it["id"])
        if qid not in out:
            continue
        by_dim[it["dim"]] += 1
        if out[qid]["v3"] and out[qid]["v5"]:
            both[it["dim"]] += 1
    v3n = sum(1 for q in out if out[q]["v3"])
    v5n = sum(1 for q in out if out[q]["v5"])
    print("hit v3:", v3n, " hit v5:", v5n, " union:", len(out))
    print("by_dim:", dict(by_dim))
    print("both:", dict(both))
    # 字段分布
    fcnt = Counter()
    for q, rec in out.items():
        for tag in ("v3", "v5"):
            for name, gs in rec[tag].items():
                if gs:
                    fcnt[(tag, name)] += 1
    print("field:", dict(fcnt))
    return 0


if __name__ == "__main__":
    sys.exit(main())
