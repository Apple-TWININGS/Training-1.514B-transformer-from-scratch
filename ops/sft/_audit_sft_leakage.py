# -*- coding: utf-8 -*-
"""SFT 语料与评测集泄漏审计（2026-12-15）

对每个 SFT 语料文件，检查其问题与 610 / 事实 227 / open20 / open20-v2 的
完全重复与近重复（char 6-gram Jaccard、包含关系）；输出报告和样本。
用法：
  python ops/sft/_audit_sft_leakage.py \
      --corpus docs/sft/fact_fix-20261215.jsonl \
      --corpus docs/sft/心理哲学-20261122.jsonl \
      --report .cache/audit/sft_leakage_20261215.md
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


def jac(a: str, b: str) -> float:
    ga, gb = grams(a), grams(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def load_questions(path: pathlib.Path) -> list[str]:
    txt = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not txt:
        return []
    if txt[0] in "[{":
        try:
            d = json.loads(txt)
            its = d if isinstance(d, list) else (d.get("items") or d.get("questions") or [])
            return [str(it.get("q") or it.get("question") or "") for it in its if it]
        except json.JSONDecodeError:
            pass
    out = []
    for line in txt.splitlines():
        if line.strip():
            r = json.loads(line)
            out.append(str(r.get("q") or r.get("question") or ""))
    return out


def eval_sets() -> dict:
    v3 = json.loads((REPO / "docs/bench/bench300-v3-1123.json").read_text(encoding="utf-8"))
    tool = json.loads((REPO / "dist/20261122/bench/tool_125.json").read_text(encoding="utf-8"))
    supp = json.loads((REPO / "dist/20261122/bench/supp_200.json").read_text(encoding="utf-8"))
    bench = {str(it.get("q") or "") for it in (v3 + tool + supp)
             if it.get("q") and not (it.get("dim") == "agent" and it in v3)}
    facts = {str(it.get("q") or "") for it in (v3 + supp)
             if it.get("q") and it.get("dim") in ("knowledge", "domain")}
    out = {"610": sorted(bench), "fact227": sorted(facts)}
    op = REPO / ".cache/open20_sft224500_v7.jsonl"
    if op.is_file():
        out["open20"] = load_questions(op)
    v2 = REPO / "docs/bench/open20_v2.jsonl"
    if v2.is_file():
        out["open20_v2"] = load_questions(v2)
    return {k: [q for q in v if q] for k, v in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", action="append", default=[])
    ap.add_argument("--report", default=str(REPO / ".cache/audit/sft_leakage_20261215.md"))
    a = ap.parse_args()
    corpora = a.corpus or [
        str(REPO / "docs/sft/fact_fix-20261215.jsonl"),
        str(REPO / "docs/sft/心理哲学-20261122.jsonl"),
        str(REPO / ".cache/021_assets/open_chat.jsonl"),
    ]
    evs = eval_sets()
    evn = {k: [(q, norm(q), grams(norm(q))) for q in v if norm(q)] for k, v in evs.items()}
    lines = ["# SFT 语料泄漏审计（2026-12-15）\n",
             "口径：问题文本去标点/空白后，完全重复，或 char 6-gram Jaccard≥0.5；"
             "另记包含（评测问题长度≥8 且出现在语料问题中）。\n"]
    for cp in corpora:
        p = pathlib.Path(cp)
        if not p.is_file():
            lines.append(f"## {cp}\n- 跳过：文件不存在\n")
            continue
        rows = [json.loads(l) for l in p.open(encoding="utf-8", errors="ignore") if l.strip()]
        qs = []
        for r in rows:
            pr = str(r.get("prompt") or r.get("q") or r.get("question") or "")
            if pr.startswith("问：") and "\n答：" in pr:
                pr = pr[2:].split("\n答：", 1)[0]
            qs.append(pr)
        nq = [norm(q) for q in qs]
        lines.append(f"## {p.name}\n- 行数：{len(rows)}")
        for ename, items in evn.items():
            exact = near = contain = 0
            samples = []
            evmap = {nq_: (orig, g) for orig, nq_, g in items}
            inv = {}
            for ei, (orig, nqe, ge) in enumerate(items):
                for gm in ge:
                    inv.setdefault(gm, []).append(ei)
            do_contain = len(rows) <= 5000
            for q, nqn, g in zip(qs, nq, (grams(x) for x in nq)):
                if not nqn:
                    continue
                if nqn in evmap:
                    exact += 1
                    samples.append(("exact", q, evmap[nqn][0]))
                    continue
                cand = set()
                for gm in g:
                    cand.update(inv.get(gm, ()))
                best = (0.0, "")
                for ei in cand:
                    orig, nqe, ge = items[ei]
                    j = len(g & ge) / len(g | ge) if g else 0.0
                    if j > best[0]:
                        best = (j, orig)
                    if do_contain and len(nqe) >= 8 and nqe in nqn:
                        contain += 1
                        samples.append(("contain", q, orig))
                        break
                if best[0] >= 0.5:
                    near += 1
                    samples.append((f"near{best[0]:.2f}", q, best[1]))
            n_eval = len({x[1] for x in items if norm(x[0])})
            lines.append(f"- 对 {ename}（{n_eval} 题）：exact={exact} near={near} contain={contain}")
            for tag, q, oq in samples[:3]:
                lines.append(f"  - [{tag}] 语料: {q[:70]} ｜ 评测: {oq[:70]}")
        lines.append("")
    rp = pathlib.Path(a.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
