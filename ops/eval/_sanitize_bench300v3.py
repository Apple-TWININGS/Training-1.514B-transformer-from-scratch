#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""把 `bench300-v3` 的判据彻底洗成判据器认的形状（最后一道）。

判据器的硬要求（research/bench_judge.py）
----------------------------------------
* `any`  : list[str]
* `all`  : list[list[str]]（每组至少命中一个）
* `json` : dict，必须有 `tool` 与 `args` 两个键；形状不对会 `AttributeError`
* 其它键 : num / regex / not / len_min / len_max / lines_min / points_min / reqs / not_name

生成器常写错的三处 → 本脚本统一修：
1. `any=[[同义组],…]` → 迁到 `all`；
2. `all` 里混了字符串 → 包成 `[str]`；
3. `json` 不是 `{"tool","args"}` 形状 → 丢掉该键，若没有别的判据就整题删掉。
"""
from __future__ import annotations

import json
import pathlib

P = pathlib.Path("docs/bench/bench300-v3.json")
ALLOWED = {"num", "any", "all", "all2", "regex", "not", "len_min", "len_max",
           "lines_min", "points_min", "reqs", "not_name", "json", "json_any_seq"}


def clean_ck(ck) -> dict | None:
    if not isinstance(ck, dict):
        return None
    out: dict = {}
    groups: list[list[str]] = []
    any_ = ck.get("any")
    if isinstance(any_, list):
        flat = []
        for g in any_:
            if isinstance(g, list):
                groups.append([str(x) for x in g])
            else:
                flat.append(str(g))
        if flat:
            out["any"] = flat
    for key in ("all", "all2"):
        for g in ck.get(key) or []:
            groups.append([str(x) for x in g] if isinstance(g, list) else [str(g)])
    if groups:
        seen, uniq = set(), []
        for g in groups:
            k = tuple(sorted(g))
            if k not in seen:
                seen.add(k)
                uniq.append(g)
        out["all"] = uniq
    if isinstance(ck.get("json"), dict) and "tool" in ck["json"]:
        j = ck["json"]
        if isinstance(j.get("args"), dict):
            out["json"] = {"tool": j["tool"], "args": j["args"]}
    if isinstance(ck.get("json_any_seq"), list):
        out["json_any_seq"] = ck["json_any_seq"]
    for k in ("num", "regex", "not", "reqs", "len_min", "len_max",
              "lines_min", "points_min", "not_name"):
        if k in ck:
            out[k] = ck[k]
    for k in ("num", "len_min", "len_max", "lines_min", "points_min"):
        if k in out:
            try:
                out[k] = int(out[k])
            except (TypeError, ValueError):
                out.pop(k)
    if "not" in out and not isinstance(out["not"], list):
        out["not"] = [str(out["not"])]
    return out or None


def main() -> int:
    items = json.loads(P.read_text(encoding="utf-8"))
    kept, dropped = [], 0
    fixed = 0
    for it in items:
        ck = clean_ck(it.get("check"))
        if not ck:
            dropped += 1
            continue
        if json.dumps(ck, sort_keys=True, ensure_ascii=False) != json.dumps(
                it.get("check"), sort_keys=True, ensure_ascii=False):
            fixed += 1
        kept.append({**it, "check": ck})
    for i, it in enumerate(kept, 1):
        it["id"] = i
    P.write_text(json.dumps(kept, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    print(f"清洗 {len(items)} → {len(kept)}（删 {dropped} 无有效判据，改 {fixed}）")
    print(dict(Counter(x["dim"] for x in kept)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
