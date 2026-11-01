"""Re-derive every persona-line number from the committed `exams.json`.

    python research/results/persona-line/grade.py

Pure standard library — no torch, no GPU, no network, no checkpoints. That is the
point: the persona line's headline numbers used to live only on a rented A800 and
in a local `XL_STATUS.md`, which meant a reader could not check any of them. Now
the raw per-question output of every arm is committed and this script recomputes
the scores, then **asserts** they equal the values the training harness recorded.

If an assertion fails, the artifact is wrong, not the score.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
EXAMS = HERE / "exams.json"

# ── grading rule, byte-identical to `_score_exam.py` ────────────────────────
# Arithmetic answers are graded by a *different* rule than everything else, and
# getting it wrong cost this project a wrong conclusion once (see the comment in
# the original `hit_number`): the ladder writes `…所以是105。`, so a whole-string
# match marks a CORRECT column addition wrong. Search `所以是 N` first.
_ARITH_STRIP = re.compile(r"^\s*(?:等于|是|答[:：]?)?\s*")
_ARITH_TAIL = re.compile(r"\s*[。．.！!？?～~]?\s*$")
_ARITH_FINAL = re.compile(r"所以是\s*(-?\d+)")

#: question-text normaliser for the contamination join. Must match the one in
#: ``check_contamination.py`` or the two files would disagree about which items
#: are in the corpus.
_PUNCT = re.compile(r"[\s，。、！？：；「」『』（）《》【】·—…～,.!?:\"'`()\[\]<>|｜]")


def norm(s: str) -> str:
    return _PUNCT.sub("", s or "")


def hit_number(text: str, num: str) -> bool:
    t = (text or "").strip()
    m = _ARITH_FINAL.search(t)
    if m:
        return m.group(1) == num
    t = _ARITH_TAIL.sub("", _ARITH_STRIP.sub("", t))
    return t == num


def grade(questions, outs, skip_diag):
    """`must` is graded with OR (`any(...)`), case-SENSITIVE.

    Writing this as AND silently cost 7 points per arm before. It is OR.
    """
    groups: dict[str, list[int]] = {}
    diag = {"算术·分级", "算术·表外"}
    for q, out in zip(questions, outs):
        must = q.get("must")
        if not must:
            continue
        grp = q.get("group")
        if skip_diag and grp in diag:
            continue
        cell = groups.setdefault(grp, [0, 0])
        cell[1] += 1
        if grp.startswith("算术"):
            cell[0] += int(hit_number(out, must[0]))
        else:
            cell[0] += int(any(x in out for x in must))
    total = [sum(v[0] for v in groups.values()), sum(v[1] for v in groups.values())]
    return {k: v for k, v in groups.items() if v[1]}, total


def main() -> int:
    # Windows consoles are GBK here; printing ⚠ without this raises mid-report,
    # which looks exactly like a scoring failure.
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    raw = EXAMS.read_bytes()
    print(f"exams.json  {len(raw):,} B  md5={hashlib.md5(raw).hexdigest()}")
    data = json.loads(raw.decode("utf-8"))
    questions = data["questions"]
    print(f"questions={len(questions)}  gradable={data['n_gradable']}  "
          f"arms={len(data['arms'])}  canonical_sig={data['canonical_signature'][:12]}\n")

    failures: list[str] = []
    rows = []
    for arm, body in data["arms"].items():
        outs = body["outs"]
        assert len(outs) == len(questions), f"{arm}: {len(outs)} outs vs {len(questions)} questions"
        g_all, t_all = grade(questions, outs, skip_diag=False)
        g_main, t_main = grade(questions, outs, skip_diag=True)
        s = body["summary"]
        claim = (s.get("correct"), s.get("graded"))
        got = (t_all[0], t_all[1])
        if claim != got:
            failures.append(f"{arm}: summary says {claim}, regrade gives {got}")
        rows.append((arm, got, t_main, body["val_bpb"]))

    # ── the table ───────────────────────────────────────────────────────────
    print(f"{'arm':<10}{'all-groups':>12}{'/171':>6}{'main-only':>12}{'/57':>5}   val_bpb")
    print("-" * 58)
    for arm, t_all, t_main, bpb in sorted(rows, key=lambda r: -r[1][0]):
        b = "     —" if bpb is None else f"{bpb:.4f}"
        print(f"{arm:<10}{t_all[0]:>12}{t_all[1]:>6}{t_main[0]:>12}{t_main[1]:>5}   {b}")

    # ── the two conventions do NOT agree on the ranking, and that is a finding ──
    by_all = max(rows, key=lambda r: r[1][0])[0]
    by_main = max(rows, key=lambda r: r[2][0])[0]
    print(f"\nbest by all-groups : {by_all}")
    print(f"best by main-only  : {by_main}")
    if by_all != by_main:
        print("  ⇒ the two conventions DISAGREE. `all-groups` includes the two diagnostic")
        print("    arithmetic ladders (算术·分级 104 + 算术·表外 10); `main-only` drops them,")
        print("    which is what `_score_exam.py` reports. Quote which one you mean.")

    # ── contaminination split: /171 is NOT a capability ruler on its own ─────
    # Measured 2026-10-12: 55 of the 171 graded questions have their question
    # text in the training corpus, and 53 of those have the corpus answer equal
    # to the exam's `must` — i.e. they are directly memorisable. Quoting `/171`
    # as a single number mixes "can it do this" with "does it remember this".
    #
    # The split matters more than it looks: of the 116 clean items, 106 are the
    # arithmetic ladders. So the non-arithmetic half of this exam is almost
    # entirely memorisable, and the safe reading is
    #     arithmetic ladders  -> can it compute
    #     memorisable block   -> does it recall the persona
    #     school benchmark    -> does it generalise (content held out)
    CONTAM = HERE / "contamination.json"
    if CONTAM.is_file():
        cd = json.loads(CONTAM.read_text(encoding="utf-8"))
        bad = {norm(r["q"]) for r in cd["rows"] if r.get("graded")}
        clean_i, dirty_i = [], []
        for i, q in enumerate(questions):
            if not q.get("must"):
                continue
            (dirty_i if norm(q["q"]) in bad else clean_i).append(i)
        assert len(clean_i) + len(dirty_i) == 171, (len(clean_i), len(dirty_i))
        print(f"\n{'='*74}")
        print(f"  contamination split — {len(bad)} distinct question texts "
              f"({cd['n_graded_contaminated']} graded rows) are in the corpus")
        print(f"  ({cd['n_graded_confirmed']} of them have the corpus answer satisfying `must`)")
        if cd['n_graded_contaminated'] != len(bad):
            print(f"  note: {cd['n_graded_contaminated']} rows collapse to {len(bad)} texts — "
                  f"the exam repeats at least one question")
        print(f"{'='*74}")
        crows = []
        for arm, body in data["arms"].items():
            outs = body["outs"]
            gc, tc = grade([questions[i] for i in clean_i],
                           [outs[i] for i in clean_i], skip_diag=False)
            gd, td = grade([questions[i] for i in dirty_i],
                           [outs[i] for i in dirty_i], skip_diag=False)
            crows.append((arm, tc, td))
        print(f"{'arm':<10}{'clean':>12}{'corpus-text':>14}   note")
        print("-" * 62)
        for arm, tc, td in sorted(crows, key=lambda r: -r[1][0]):
            print(f"{arm:<10}{f'{tc[0]}/{tc[1]}':>12}{f'{td[0]}/{td[1]}':>14}")
        cbest = max(crows, key=lambda r: r[1][0])[0]
        dbest = max(crows, key=lambda r: r[2][0])[0]
        print(f"\n  best on clean : {cbest}")
        print(f"  best on corpus-text : {dbest}")
        if cbest != dbest:
            print("  ⇒ the two halves DISAGREE. A model can win on recall and lose on")
            print("    computation. Quote the half you mean; `/171` alone hides this.")
    else:
        print(f"\n⚠️ {CONTAM.name} missing — cannot split /171. Treat every /171 figure")
        print("   as mixing recall with computation.")

    # ── school benchmark ────────────────────────────────────────────────────
    sch = data.get("school") or {}
    if sch.get("arms"):
        print(f"\nschool benchmark — {len(sch['items'])} items, "
              f"graded `any(m.lower() in out.lower())`")
        print(f"{'arm':<10}{'control':>10}{'held-out':>11}")
        print("-" * 31)
        for arm, b in sorted(sch["arms"].items()):
            print(f"{arm:<10}{b['ctrl'][0]:>5}/{b['ctrl'][1]:<4}"
                  f"{b['heldout'][0]:>6}/{b['heldout'][1]:<4}")
        # the control 21 are TAUGHT verbatim in the corpus: they validate the ruler,
        # they are not a score. A model that fails them means the ruler or the load
        # is broken, not that the model is bad.
        for arm, b in sch["arms"].items():
            if b["ctrl"][0] < 15:
                failures.append(f"school/{arm}: only {b['ctrl'][0]}/21 controls — ruler suspect")

    if failures:
        print("\n❌ FAILED")
        for f in failures:
            print("   ", f)
        return 1
    print(f"\n✅ every arm's score re-derived from the committed raw output "
          f"({len(rows)}/{len(rows)} arms, {len(questions)} questions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
