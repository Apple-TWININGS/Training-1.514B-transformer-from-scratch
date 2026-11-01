"""Re-derive which exam questions are contaminated by the training corpus.

    python research/results/persona-line/check_contamination.py \
        --corpus "D:/My Works/小模型语料/out/sft-qa5.json"

Why this exists
---------------
The persona line quotes a 300-question exam as its headline ruler. Measured on
2026-10-12: **55 of its 171 graded items have their question in the training
corpus**, and 45 of those have the corpus answer equal to the exam's expected
answer — i.e. they are directly memorisable. The remaining 116 respond so
strongly to extra training (+21 for v3 → v3e60) while a content-held-out ruler
does not (+1) that they are probably corpus-learnable too, just not verbatim.

So `/171` is not a capability reading on its own. This script produces the
split, and `grade.py` reports both halves. Nothing here is a verdict about the
corpus — it is a measurement of the ruler.

Levels
------
A  the question appears verbatim as a corpus prompt
B  it matches after punctuation is stripped
C  character-overlap ratio >= 0.80 against the closest corpus prompt

C is a *candidate* screen, not a verdict: short Chinese questions sharing a
template (`X是什么？`) score high without sharing a fact. `grade.py` therefore
only counts a C hit as contamination when the corpus answer also satisfies the
exam's `must`; `check_contamination.py` reports both the candidate count and the
confirmed count so the distinction survives.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from collections import defaultdict
from difflib import SequenceMatcher

PUNCT = re.compile(r"[\s，。、！？：；「」『』（）《》【】·—…～,.!?:\"'`()\[\]<>|｜]")
CJK = re.compile(r"[\u4e00-\u9fff]")
RATIO_MIN = 0.80
HERE = pathlib.Path(__file__).resolve().parent


def norm(s: str) -> str:
    return PUNCT.sub("", s or "")


def grams(s: str, k: int = 3) -> set[str]:
    c = CJK.findall(s)
    return {"".join(c[i:i + k]) for i in range(len(c) - k + 1)} if len(c) >= k else set()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="the oversampled SFT corpus json")
    ap.add_argument("--exams", default=str(HERE / "exams.json"))
    ap.add_argument("--out", default=str(HERE / "contamination.json"))
    a = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    d = json.loads(pathlib.Path(a.corpus).read_text(encoding="utf-8"))["sft"]
    weight: dict[str, int] = defaultdict(int)
    answer_of: dict[str, str] = {}
    for x in d:
        weight[x["prompt"]] += 1
        answer_of.setdefault(x["prompt"], x["answer"])
    uniq = list(weight)
    print(f"corpus {len(d):,} weighted rows, {len(uniq):,} distinct prompts")

    # The oracle answer must be the *whole* answer to a verbatim prompt, so the
    # contamination test is: corpus has this exact question, and its answer
    # satisfies the exam's must.
    key_of = {p: norm(p.replace("\n答：", "").replace("\n续写：", "")
                       .replace("\n填空：", "").rstrip("\n")) for p in uniq}
    index: dict[str, set[int]] = defaultdict(set)
    for i, p in enumerate(uniq):
        for g in grams(key_of[p]):
            index[g].add(i)
    print(f"3-gram index over {len(index):,} grams")

    exam = json.loads(pathlib.Path(a.exams).read_text(encoding="utf-8"))
    qs = exam["questions"]
    rows = []
    for e in qs:
        q, must = e["q"], e.get("must") or []
        nq = norm(q)
        lvl = hit = None
        for form in (f"问：{q}\n答：", f"问：{q}", f"{q}\n续写：", f"{q}\n"):
            if form in weight:
                lvl, hit = "A", form
                break
        cand = []
        if lvl is None:
            cand = [uniq[i] for g in grams(nq) for i in index[g]]
            best = (0.0, None)
            for p in cand:
                r = SequenceMatcher(None, nq, key_of[p]).ratio()
                if r > best[0]:
                    best = (r, p)
            if best[0] >= RATIO_MIN:
                lvl, hit = "C", best[1]
        if lvl is None:
            continue
        ca = answer_of.get(hit)
        teaches = bool(must) and ca is not None and any(m in ca for m in must)
        rows.append({
            "level": lvl, "group": e.get("group"), "graded": bool(must),
            "q": q, "corpus_prompt": hit, "corpus_answer": ca,
            "corpus_weight": weight.get(hit, 0), "must": must,
            "teaches_the_answer": teaches,
        })

    graded = [r for r in rows if r["graded"]]
    confirmed = [r for r in graded if r["teaches_the_answer"]]
    print(f"\n  candidates            {len(rows):>4} / {len(qs)}")
    print(f"  graded (in the /171)  {len(graded):>4} / 171")
    print(f"  confirmed memorisable {len(confirmed):>4} / 171")
    print(f"  ⇒ clean graded items  {171 - len(graded):>4}")
    for r in sorted(confirmed, key=lambda x: -(x["corpus_weight"] or 0))[:12]:
        print(f"     w={r['corpus_weight']:>3} [{r['group']}] {r['q'][:44]}")
        print(f"          corpus says {str(r['corpus_answer'])[:50]!r}  must={r['must']}")

    payload = {
        "note": ("Exam questions whose question text is present in the training corpus. "
                 "`teaches_the_answer` is the hard criterion (the corpus answer satisfies "
                 "the exam's must); level C alone is a candidate screen that fires on shared "
                 "question templates. grade.py excludes the graded+teaches rows from the "
                 "headline score and reports them separately."),
        "corpus": str(a.corpus),
        "n_questions": len(qs),
        "n_graded": 171,
        "n_candidates": len(rows),
        "n_graded_contaminated": len(graded),
        "n_graded_confirmed": len(confirmed),
        "rows": rows,
    }
    out = pathlib.Path(a.out)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                   encoding="utf-8", newline="\n")
    print(f"\n→ {out}  ({out.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
