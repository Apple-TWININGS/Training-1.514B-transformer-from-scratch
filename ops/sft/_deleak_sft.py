# -*- coding: utf-8 -*-
"""SFT 语料去泄漏：删除与评测集重复/近重复的问题（2026-12-15）

评测集：610（non-tool / tool 分开）、fact227、open20、open20_v2。
规则：
  - exact：去标点/空白后完全相同 → 删；
  - near：non-tool 评测题 char 6-gram Jaccard ≥0.5 → 删；
  - contain：non-tool 评测题（≥8 字）是语料问题的子串 → 删；
  - tool 评测题只按 exact 删（工具公共前缀模板不做 near，避免误删）。
用法：
  python ops/sft/_deleak_sft.py --corpus /root/autodl-tmp/mix_v7.dedup.jsonl \
      --out /root/autodl-tmp/mix_v7_deleak.jsonl --report /root/_deleak_report.md
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
PUNCT = re.compile(r"[\s，。！？、；：,.!?;:'\"“”‘’（）()《》【】\[\]…\-—·]+")


def norm(t: str) -> str:
    return PUNCT.sub("", str(t or "")).lower()


def grams(t: str, n: int = 6) -> set:
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def q_of(r: dict) -> str:
    pr = str(r.get("prompt") or r.get("q") or r.get("question") or "")
    if pr.startswith("问：") and "\n答：" in pr:
        pr = pr[2:].split("\n答：", 1)[0]
    return pr


def load_evals() -> dict:
    v3p = REPO / "docs/bench/bench300-v3-1123.json"
    toolp = REPO / "dist/20261122/bench/tool_125.json"
    suppp = REPO / "dist/20261122/bench/supp_200.json"
    v3 = json.loads(v3p.read_text(encoding="utf-8"))
    tool = json.loads(toolp.read_text(encoding="utf-8"))
    supp = json.loads(suppp.read_text(encoding="utf-8"))
    out = collections.defaultdict(list)
    for it in v3:
        if it.get("dim") != "agent":
            out["610_non_tool"].append(it["q"])
        if it.get("dim") == "knowledge":
            out["fact227"].append(it["q"])
    for it in tool:
        out["610_tool"].append(it["q"])
    for it in supp:
        out["610_non_tool"].append(it["q"])
        if it.get("dim") == "domain":
            out["fact227"].append(it["q"])
    op = REPO / ".cache/open20_sft224500_v7.jsonl"
    if op.is_file():
        out["open20"] = [json.loads(l)["q"] for l in op.open(encoding="utf-8") if l.strip()]
    v2 = REPO / "docs/bench/open20_v2.jsonl"
    if v2.is_file():
        out["open20_v2"] = [json.loads(l)["q"] for l in v2.open(encoding="utf-8") if l.strip()]
    return {k: sorted(set(v)) for k, v in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default="")
    ap.add_argument("--dropped-out", default="")
    ap.add_argument("--near", type=float, default=0.5)
    a = ap.parse_args()

    evs = load_evals()
    items = []       # (orig, norm, grams, set)
    exact_map = {}   # norm -> set
    inv = collections.defaultdict(list)
    for s, qs in evs.items():
        for q in qs:
            nq = norm(q)
            if not nq:
                continue
            g = grams(nq)
            idx = len(items)
            items.append((q, nq, g, s))
            exact_map.setdefault(nq, s)
            for gm in g:
                inv[gm].append(idx)
    tool_sets = {"610_tool"}

    kept = dropped = 0
    reasons = collections.Counter()
    sets_drop = collections.Counter()
    examples = collections.defaultdict(list)
    dropped_rows = []
    cp = pathlib.Path(a.corpus)
    outp = pathlib.Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with cp.open(encoding="utf-8", errors="ignore") as fi, outp.open("w", encoding="utf-8") as fo:
        for line in fi:
            if not line.strip():
                continue
            r = json.loads(line)
            q = q_of(r)
            nq = norm(q)
            why = None
            if nq:
                if nq in exact_map:
                    why = "exact:" + exact_map[nq]
                else:
                    g = grams(nq)
                    cand = set()
                    for gm in g:
                        cand.update(inv.get(gm, ()))
                    for idx in cand:
                        oq, onq, og, s = items[idx]
                        if s in tool_sets:
                            continue
                        if not g or not og:
                            continue
                        j = len(g & og) / len(g | og)
                        if j >= a.near:
                            why = f"near{j:.2f}:{s}"
                            break
                        if len(onq) >= 8 and onq in nq:
                            why = "contain:" + s
                            break
            if why:
                dropped += 1
                reasons[why.split(":")[0]] += 1
                sets_drop[why.split(":", 1)[1] if ":" in why else "?"] += 1
                if len(examples[why.split(":")[0]]) < 8:
                    examples[why.split(":")[0]].append((q[:90], why))
                if a.dropped_out:
                    dropped_rows.append({"prompt": r.get("prompt"), "tag": r.get("tag"), "why": why})
                continue
            kept += 1
            fo.write(line)
    if a.dropped_out:
        with open(a.dropped_out, "w", encoding="utf-8") as f:
            for r in dropped_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lines = [f"# 去泄漏报告：{cp.name}\n",
             f"- 原始 {kept + dropped} 行 → 保留 **{kept}** 行，删除 **{dropped}** 行",
             f"- 删除原因：{dict(reasons)}",
             f"- 命中评测集：{dict(sets_drop)}", ""]
    for k, vs in examples.items():
        lines.append(f"## {k}")
        for q, why in vs:
            lines.append(f"- [{why}] {q}")
        lines.append("")
    txt = "\n".join(lines) + "\n"
    if a.report:
        pathlib.Path(a.report).write_text(txt, encoding="utf-8")
    print(txt[:3000])
    print(f"OUT {outp} kept={kept} dropped={dropped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
