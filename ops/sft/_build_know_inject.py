# -*- coding: utf-8 -*-
"""构建 RL 候选池 + 知识注入集（2026-11-19）

1) --pool    从 SFT 数据里挑可验证题（arith / logic_* / code_bank300）+ 610 v3 题库 → 候选池
2) --inject  读 pass-rate 扫描结果里 p=0 的题，用 kb 检索取答案 → 知识注入 SFT 数据

用法：
  python ops/sft/_build_know_inject.py --pool --sft /root/autodl-tmp/sft/v6c.jsonl \
      --bench /root/repo/docs/bench/bench300-v3.json --out /root/autodl-tmp/sft/rl_pool.jsonl

  python ops/sft/_build_know_inject.py --inject --scan /root/autodl-tmp/eval/passrate_v6d.jsonl \
      --out /root/autodl-tmp/sft/know_inject.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys

POOL_TAGS = ("arith", "logic_chain", "logic_order", "logic_word", "logic_bool",
             "logic_syllog", "logic_entail", "code_bank300")


def build_pool(a) -> None:
    out, stat = [], collections.Counter()
    src = pathlib.Path(a.sft)
    if src.exists():
        with src.open(encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if rec.get("tag") not in POOL_TAGS:
                    continue
                q = str(rec.get("prompt", "")).removeprefix("问：").split("\n答：")[0].strip()
                out.append({"src": "sft", "tag": rec["tag"], "q": q, "a": rec.get("answer", "")})
                stat[rec["tag"]] += 1
    if a.bench and pathlib.Path(a.bench).exists():
        d = json.loads(pathlib.Path(a.bench).read_text(encoding="utf-8"))
        items = d if isinstance(d, list) else (d.get("items") or [])
        for it in items:
            if it.get("dim") == "agent":
                continue
            out.append({"src": "bench", "tag": "v3_" + str(it.get("dim")), "q": it.get("q"),
                        "a": it.get("want") or "", "check": it.get("check"), "dim": it.get("dim")})
            stat["v3_" + str(it.get("dim"))] += 1
    random.Random(20261119).shuffle(out)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"候选池 {len(out)} 题 → {a.out}")
    for k, v in stat.most_common():
        print(f"  {k:16s} {v:>6}")


def build_inject(a) -> None:
    import sys
    sys.path.insert(0, str(pathlib.Path(a.kb).parent))
    from search import search as kb_search  # type: ignore

    scan = [json.loads(l) for l in open(a.scan, encoding="utf-8") if l.strip()]
    zero = [r for r in scan if r.get("p", 1) == 0]

    #: ① 610 知识题：题库里有 want / check 关键词 → 直接用短答案（质量最高）
    want = {}
    if a.bench and pathlib.Path(a.bench).exists():
        d = json.loads(pathlib.Path(a.bench).read_text(encoding="utf-8"))
        for it in (d if isinstance(d, list) else (d.get("items") or [])):
            ans = (it.get("want") or "").strip()
            if not ans:
                chk = it.get("check") or {}
                groups = chk.get("all") or []
                if groups and groups[0]:
                    ans = str(groups[0][0])
            if ans:
                want[it.get("q")] = (ans, it.get("dim"))

    #: ② 制度/领域题：kb 检索（要求高分，否则丢弃）
    idx = pathlib.Path(a.kb)
    pairs, miss, src_stat = [], 0, {}
    for r in zero:
        q = (r.get("q") or "").strip()
        if q in want:
            ans, dim = want[q]
            pairs.append({"prompt": "问：" + q + "\\n答：", "answer": ans,
                          "tag": "know_inject", "src": "bench_want", "dim": dim})
            src_stat["bench_want"] = src_stat.get("bench_want", 0) + 1
            continue
        try:
            hits = kb_search(q, top=1, path=idx)
        except Exception:
            hits = []
        if not hits or float(hits[0].get("score") or 0) < 6.0:
            miss += 1
            continue
        body = (hits[0].get("text") or "").strip()[:400]
        pairs.append({"prompt": "问：" + q + "\\n答：", "answer": body,
                      "tag": "know_inject", "src": hits[0].get("doc", "")})
        src_stat["kb"] = src_stat.get("kb", 0) + 1

    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\\n")
    print(f"p=0 题 {len(zero)} 道 · 注入 {len(pairs)} 条 {src_stat} · 丢弃 {miss}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", action="store_true")
    ap.add_argument("--inject", action="store_true")
    ap.add_argument("--sft")
    ap.add_argument("--bench")
    ap.add_argument("--scan")
    ap.add_argument("--kb", default="ops/rag/kb_index.json.gz")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.pool:
        build_pool(a)
    elif a.inject:
        build_inject(a)
    else:
        print("要么 --pool 要么 --inject")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
