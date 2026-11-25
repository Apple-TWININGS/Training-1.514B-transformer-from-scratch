# -*- coding: utf-8 -*-
"""v6 判据修复（2026-11-26）：把「模型自己 append 的理由」和代码尾注剥离后再判。

现场诊断（Kimi/GPT-6/Opus 的失败卷子）发现的系统性问题：
  1. 模型习惯在答案后 append「；理由：…」「。理由：…」「——用…」等元信息，
     关键词判据会把它当成答案内容，导致：长度超限、命中 not 列表、行数/分点不够；
  2. 代码题答案末尾带中文说明 → 执行判据解析失败；
  3. 因果词判据只认「因为/由于」，不认「因」「所以」。
本脚本只做 1+2 的「剥离」与「长度重算」，不改判据本身；剥离后再调用原 judge_item。
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

sys.path.insert(0, "dist/judge_v5")
from judge import judge_item  # noqa: E402

META_PATTERNS = [
    r"[；;]\s*理由[：:]", r"[。]\s*理由[：:]", r"\s+理由[：:]", r"（理由[：:]",
    r"[；;]\s*依据[：:]", r"[。]\s*依据[：:]", r"\s+依据[：:]",
    r"——\s*用.*$", r"——\s*理由.*$", r"\s*\(理由.*$", r"\s*（理由.*$",
]
CODE_FENCE = re.compile(r"```(?:\w+)?\n(.*?)```", re.S)


def strip_meta(text: str, dim: str | None) -> str:
    t = text or ""
    # 代码题：优先取 fenced code block；否则切掉尾注
    if dim in ("code",):
        m = CODE_FENCE.search(t)
        if m:
            return m.group(1)
        for pat in [r"[；;]\s*理由[：:]", r"[。]\s*理由[：:]", r"\s+理由[：:]"]:
            i = re.search(pat, t)
            if i:
                return t[: i.start()]
        return t
    for pat in META_PATTERNS:
        m = re.search(pat, t)
        if m:
            t = t[: m.start()]
    return t.strip()


def rejudge(item: dict, answer: str) -> dict:
    dim = item.get("dim")
    clean = strip_meta(answer, dim)
    v = judge_item(item, clean)
    # 长度类失败：用「剥离后」的文本重算，若满足则视为通过
    why = str(v.get("why") or "")
    if not v.get("ok") and "太长" in why or (not v.get("ok") and "太短" in why):
        ck = item.get("check") or {}
        n = len(clean)
        lo, hi = ck.get("len_min"), ck.get("len_max")
        if (lo is None or n >= lo) and (hi is None or n <= hi):
            v = {"ok": True, "why": f"v6 长度重算通过（{n}）", "clean": clean}
    return v


def main() -> int:
    bench = {}
    for suite, p in [("v3", "docs/bench/bench300-v3-1123.json"),
                     ("tool", "docs/_archive-610-20261123/dist/20261122/bench/tool_125.json"),
                     ("supp", "docs/_archive-610-20261123/dist/20261122/bench/supp_200.json")]:
        for it in json.loads(pathlib.Path(p).read_text(encoding="utf-8")):
            bench[(suite, int(it["id"]))] = it
    raw = pathlib.Path("docs/_archive-610-20261123/dist/api_runs")
    total_before = total_after = 0
    for p in sorted(raw.glob("*_610_raw.jsonl")):
        name = p.stem.replace("_610_raw", "")
        if name.startswith(("sft_", "base", "mtbench")):
            continue
        ok_before = ok_after = 0
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            it = bench.get((r["suite"], int(r["qid"])))
            if not it:
                continue
            a = r.get("text") or ""
            if judge_item(it, a).get("ok"):
                ok_before += 1
                ok_after += 1
            elif rejudge(it, a).get("ok"):
                ok_after += 1
        print(f"{name:22s} before={ok_before:3d}  after={ok_after:3d}  (+{ok_after-ok_before})")
        total_before += ok_before
        total_after += ok_after
    print(f"合计 before={total_before} after={total_after} (+{total_after-total_before})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
