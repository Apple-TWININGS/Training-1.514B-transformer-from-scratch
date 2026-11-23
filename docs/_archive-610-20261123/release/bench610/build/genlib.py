# -*- coding: utf-8 -*-
"""扩样生成器的公共件：去重、自测、写盘。

每个 `gen_<dim>.py` 只负责「出题 + gold + 1~2 个故意错答」，本模块负责：
  * 8-gram containment 去重（阈值 0.8，对 base610 也去重）；
  * 同一模板最多 8 题；
  * selftest：gold 必须 pass，wrong 必须 fail；
  * 写 `items/gen_<dim>.jsonl`（id 先留 0，由 merge_all.py 统一从 90001 编号）。

用法（被各生成器 import）：
    from genlib import emit, dedupe
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
PKG = HERE.parents[1]
sys.path.insert(0, str(PKG))
import judge  # noqa: E402


def norm(t: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", (t or "").lower())


def task_text(q: str) -> str:
    q = (q or "").strip()
    if q.startswith("可用工具：") and "\n" in q:
        q = q.split("\n", 1)[1]
    lines = [ln.strip() for ln in q.splitlines() if ln.strip()]
    lines = [ln for ln in lines
             if not re.match(r"^(只输出|只回答|不要解释|只给|仅输出)", ln)]
    return "\n".join(lines)


def grams(t: str, n: int = 8) -> set[str]:
    t = norm(t)
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def max_overlap(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def base_grams() -> list[set[str]]:
    p = PKG / "items/base610.jsonl"
    out = []
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(grams(task_text(json.loads(line)["q"])))
    return out


def _key(it):
    """去重看「题目内容」，不看所有题共用的格式后缀。"""
    return it.get("key") or it["q"]


def _quoted(t: str) -> str:
    m = re.search(r"「(.+?)」|“(.+?)”|\"(.+?)\"", t or "")
    if not m:
        return (t or "")
    return next(g for g in m.groups() if g)


def _dedupe_key(it) -> str:
    return _quoted(_key(it))


def dedupe(items, base=None, threshold=0.8, per_template=8):
    """就地过滤：返回 (kept, dropped)。items 每项需有 q / template。"""
    base = base if base is not None else base_grams()
    base_keys = set()
    p = PKG / "items/base610.jsonl"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                base_keys.add(_dedupe_key(json.loads(line)))
    kept, dropped = [], []
    seen = list(base)
    seen_keys = set(base_keys)
    cnt: dict[str, int] = {}
    for it in items:
        g = grams(task_text(_key(it)))
        key = _dedupe_key(it)
        if cnt.get(it.get("template", ""), 0) >= per_template:
            dropped.append((it, f'模板 {it.get("template")} 超过 {per_template} 题'))
            continue
        if not g:
            # 内容短到没有 8-gram（如 4 字短语）：按「原文完全相同」去重
            if key in seen_keys:
                dropped.append((it, "短内容完全重复"))
                continue
            kept.append(it)
            seen_keys.add(key)
            cnt[it.get("template", "")] = cnt.get(it.get("template", ""), 0) + 1
            continue
        hit = max((max_overlap(g, x) for x in seen), default=0.0)
        if hit >= threshold:
            dropped.append((it, f"8-gram 重叠 {hit:.3f}"))
            continue
        if key in seen_keys:
            dropped.append((it, "内容完全重复"))
            continue
        kept.append(it)
        seen.append(g)
        seen_keys.add(key)
        cnt[it.get("template", "")] = cnt.get(it.get("template", ""), 0) + 1
    return kept, dropped


def selftest(items, dim=None):
    """gold 必须过；每条 wrong 必须不过。返回失败列表。"""
    fails = []
    for it in items:
        probe = {**it, "dim": dim or it.get("dim") or ""}
        v = judge.judge_item(probe, it.get("gold", ""))
        if not v["ok"]:
            fails.append((it.get("q", "")[:40], "gold 未通过", v.get("why", "")))
        for w in it.get("wrong") or []:
            v = judge.judge_item(probe, w)
            if v["ok"]:
                fails.append((it.get("q", "")[:40], "错答被放行", w[:50]))
    return fails


def emit(dim, items, threshold=0.8, target=None):
    kept, dropped = dedupe(items, threshold=threshold)
    if target is not None and len(kept) > target:
        dropped.extend((it, "超出目标数，截断") for it in kept[target:])
        kept = kept[:target]
    fails = selftest(kept, dim)
    out = PKG / "items" / f"gen_{dim}.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for it in kept:
            rec = {"id": 0, "dim": dim, "cls": it["cls"], "q": it["q"],
                   "want": it["want"], "check": it["check"],
                   "max_tok": it.get("max_tok", 128),
                   "template": it.get("template", ""), "key": it.get("key", ""),
                   "gold": it["gold"], "wrong": it.get("wrong") or []}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[{dim}] kept={len(kept)} dropped={len(dropped)} fails={len(fails)} -> {out}")
    for it, why in dropped[:10]:
        print("  drop:", why, "|", it["q"][:50])
    for q, kind, why in fails[:20]:
        print("  FAIL:", kind, "|", q, "|", why)
    if fails:
        raise SystemExit(1)
    return kept
