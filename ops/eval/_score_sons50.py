#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""对 `sons50` 给两套口径：**严判**（判据器原样）与**宽判**（人读时会给分的那种）。

为什么需要宽判
--------------
`sons50` 的 50 题是我按「必须有这几个要点」写的，严判要求**所有关键词组都命中 + 长度达标**。
但人读一段回答时，只要答到点子上就会给分，哪怕措辞不同、少说一句。
所以同一批答案要同时看两个数，否则会把"答对了但说法不一样"算成 0。

宽判规则：`check.all` 里**任意一组**命中 + 长度 ≥40 即算过。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, ".")
from research.bench_judge import judge_item  # noqa: E402


def norm_ck(ck: dict) -> dict:
    if not isinstance(ck, dict):
        return ck
    out = {k: v for k, v in ck.items() if k != "len_min"}
    return out


def lenient(it: dict, text: str) -> bool:
    t = str(text or "")
    if len(t) < 40:
        return False
    ck = it.get("check") or {}
    groups = ck.get("all") or []
    if groups:
        return any(any(str(w) in t for w in g) for g in groups)
    if ck.get("json_any_seq"):
        seq = ck["json_any_seq"]
        return all(any(str(tool) in t for tool in accepts) for accepts in seq)
    return bool(judge_item(it, t).get("ok"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    items = {x["id"]: x for x in json.loads(pathlib.Path(args.bench).read_text(encoding="utf-8"))}
    dims = sorted({x["dim"] for x in items.values()})
    print(f"{'模型':<14}{'严判':>7}{'宽判':>7}  " + " ".join(f"{d[:8]:>9}" for d in dims))
    for path in sorted(args.runs):
        rows = [json.loads(l) for l in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
        strict = lenientn = tot = 0
        by_dim: dict[str, list[int]] = {d: [0, 0] for d in dims}
        for r in rows:
            it = items.get(r.get("qid"))
            if not it:
                continue
            txt = str(r.get("text") or "")
            s = bool(judge_item({**it, "check": norm_ck(it.get("check") or {})}, txt).get("ok"))
            w = lenient(it, txt)
            strict += s
            lenientn += w
            tot += 1
            by_dim[it["dim"]][0] += w
            by_dim[it["dim"]][1] += 1
        cells = " ".join(f"{by_dim[d][0]:>4}/{by_dim[d][1]:<4}" for d in dims)
        print(f"{pathlib.Path(path).stem:<14}{strict / max(tot,1):>7.1%}{lenientn / max(tot,1):>7.1%}  {cells}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
