#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V35 algebra/geometry arm: Chinese Reasoning v1 holdout evaluation.

Data
----
``docs/bench/chinese_reasoning_holdout_v34.jsonl`` (built by
``ops/sft/_build_v34_math_data.py``) has 500 rows / 402 unique questions:
``{id, q, answer, category, difficulty, gold}`` where ``q`` is the bare
question (the evaluator wraps it as ``问：{q}\\n答：``), ``answer`` is the full
verified solution and ``gold`` is the extracted final answer.

The same script also accepts the older ``{q, want, kind}`` holdout shape
(e.g. ``math_extra_holdout_v31.jsonl``): ``q`` is already wrapped and ``want``
is the gold.

Protocol
--------
* model: ``ops/eval/_eval610.py``'s ``build`` / ``gen`` (greedy, KV cache,
  EOS=1), prompt ``问：{q}\\n答：``, ``--max-new 512`` (adjustable), ``--ban 3``
  by default (same as the 610 board; pass ``--ban 0`` to disable).
* extraction: take the text after the last ``答案：`` (``最终答案：`` also
  accepted). When the marker is missing, fall back to the last non-empty line,
  stripping ``所以 / 结论：/ 因此`` prefixes; a trailing pair of ``x = ..`` /
  ``y = ..`` solution lines is joined. This is the same function used to
  derive ``gold`` from the reference solution.
* grading: split the final answer into components (``，；、或和``); every gold
  component must be matched by a distinct model component. Within a component
  numbers are compared numerically: fractions (``5/13`` -> 0.3846), percentages
  (``38.5%`` -> 38.5 or 0.385), surds (``√149`` / ``2√3``), decimals and
  tolerances; units are ignored (``20米`` == ``20``); subscripts/labels
  (``a_9=``, ``x₁=``) are stripped before number extraction. Chinese numerals
  (``二十``, ``三分之一``, ``百分之三十八点五``) are converted. Non-numeric gold
  answers (e.g. ``好事是甲做的`` -> content ``甲``) are matched by content
  characters. Extra numeric model components are rejected.
* metrics: **the primary metric is by unique question** (402 unique prompts;
  duplicate rows of the same prompt are collapsed and count only if every row
  of that prompt is correct). Row-level numbers are also reported. Several
  categories have very few unique questions (逻辑推理 1, 概率 10, 几何 61);
  treat those per-category numbers as diagnostic only.

Usage (on 002)
--------------
    PY=/root/miniconda3/bin/python
    TOK=/root/autodl-tmp/tokenizer65k/tokenizer.json
    HOLD=/root/autodl-tmp/eval/chinese_reasoning_holdout_v34.jsonl

    # 0) validate extraction/grading on the reference answers (no model)
    $PY ops/eval/_eval_chinese_reasoning.py --gold-only --data $HOLD \\
        --out /root/autodl-tmp/eval/v35_math_cn_gold_only.json

    # 1) real model evaluation
    $PY ops/eval/_eval_chinese_reasoning.py --ckpt <CKPT> --tok $TOK \\
        --data $HOLD --out /root/autodl-tmp/eval/v35_math_cn_<arm>.json \\
        --name v35_math_cn --max-new 512 --ban 3
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import math
import os
import pathlib
import re
import sys

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

REPO = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO / "docs/bench/chinese_reasoning_holdout_v34.jsonl"
DEFAULT_TOK = pathlib.Path(os.environ.get("CKPT_DIR", "/root/autodl-tmp")) / "tokenizer65k" / "tokenizer.json"

# --------------------------------------------------------------------------
# normalization / extraction
# --------------------------------------------------------------------------
_FULL = str.maketrans(
    "０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ"
    "ａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ．＋－％／",
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.+-%/",
)
_SUBSCRIPTS = re.compile(r"[\u2080-\u209c]+")
_SUPERSCRIPTS = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+")
_LATEX_SUB = re.compile(r"([a-zA-Zα-ω])_?\{?\d+\}?")


def norm_text(s: str) -> str:
    """Normalize an extracted answer for comparison (keeps numeric meaning)."""
    t = str(s or "").translate(_FULL)
    t = t.replace("$", "")
    t = re.sub(r"\\left|\\right", "", t)
    t = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"\1/\2", t)
    t = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"√\1", t)
    t = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", t)
    t = re.sub(r"\\[,;! ]", "", t)
    t = t.replace("\\times", "*").replace("\\cdot", "*").replace("\\div", "/")
    t = t.replace("\\geq", ">=").replace("\\ge", ">=").replace("\\leq", "<=").replace("\\le", "<=")
    t = t.replace("\\gt", ">").replace("\\lt", "<")
    t = t.replace("×", "*").replace("·", "*").replace("÷", "/")
    t = (t.replace("（", "(").replace("）", ")").replace("，", ",")
         .replace("、", ",").replace("；", ";").replace("：", ":")
         .replace("．", ".").replace("＝", "=").replace("＞", ">")
         .replace("＜", "<").replace("≥", ">=").replace("≤", "<=")
         .replace("⩾", ">=").replace("⩽", "<="))
    t = t.replace("²", "^2").replace("³", "^3")   # keep exponent meaning before stripping
    t = re.sub(r"\s+", "", t)
    t = _SUPERSCRIPTS.sub("", t)
    t = _SUBSCRIPTS.sub("", t)
    t = t.lower()
    t = _LATEX_SUB.sub(r"\1", t)
    # x^2 / x**2 -> x (exponents are not answer numbers)
    t = re.sub(r"\^\d+", "", t)
    return t


_ANS_MARK = re.compile(r"(?:最终)?答案\s*[：:]")
_CONCLUSION_PREFIX = re.compile(
    r"^(?:所以|因此|故|结论|综上(?:所述)?|答|最终答案|答案)\s*[：:，,]?\s*")
_ASSIGN_LINE = re.compile(r"^[xy]\s*=")


def extract_final_answer(text: str) -> str:
    """Extract the final answer from a reference solution or a generation."""
    s = str(text or "").strip()
    if not s:
        return ""
    marks = list(_ANS_MARK.finditer(s))
    if marks:
        tail = s[marks[-1].end():]
        for line in tail.splitlines():
            if line.strip():
                out = re.sub(r"^[\s：:]+", "", line.strip())
                out = out.rstrip("。．.；;，, \t")
                if out:
                    return out
        tail_clean = re.sub(r"^[\s：:]+", "", tail.strip()).rstrip("。．.；;，, \t")
        if tail_clean:
            return tail_clean
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if not lines:
        return ""
    last = _CONCLUSION_PREFIX.sub("", lines[-1]).rstrip("。．.；;，, \t")
    # "方程组的解为：\n x = ..\n y = .." -> join the last two assignment lines
    if _ASSIGN_LINE.match(last) and len(lines) >= 2:
        prev = _CONCLUSION_PREFIX.sub("", lines[-2]).rstrip("。．.；;，, \t")
        if _ASSIGN_LINE.match(prev):
            last = prev + "，" + last
    return last


# --------------------------------------------------------------------------
# Chinese numerals
# --------------------------------------------------------------------------
_CN_VAL = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
           "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNIT = {"十": 10, "百": 100, "千": 1000}
_CN_RUN = re.compile(r"[零〇一二两三四五六七八九十百千万亿]+(?:点[零〇一二两三四五六七八九]+)?")
_CN_FRAC = re.compile(
    r"([零〇一二两三四五六七八九十百千万亿点]+)分之([零〇一二两三四五六七八九十百千万亿点]+)")
_CN_PCT = re.compile(r"百分之([零〇一二两三四五六七八九十百千万亿点]+)")


def _cn_small(s: str) -> float:
    """Convert a Chinese numeral without 万/亿 (e.g. 三十八点五 -> 38.5)."""
    if "点" in s:
        a, b = s.split("点", 1)
        whole = _cn_small(a) if a else 0.0
        frac = "".join(str(_CN_VAL.get(ch, 0)) for ch in b if ch in _CN_VAL)
        return float(f"{int(whole)}.{frac}") if frac else float(whole)
    total, cur, num = 0, 0, 0
    for ch in s:
        if ch in _CN_VAL:
            num = _CN_VAL[ch]
        elif ch in _CN_UNIT:
            cur += (num or 1) * _CN_UNIT[ch]
            num = 0
    return float(cur + num)


def cn_to_number(s: str) -> float:
    s = s.replace("〇", "零")
    for unit, mult in (("亿", 100000000), ("万", 10000)):
        if unit in s:
            a, b = s.split(unit, 1)
            return (cn_to_number(a) if a else 1.0) * mult + (cn_to_number(b) if b else 0.0)
    return _cn_small(s)


def _fmt_num(v: float) -> str:
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return ("%.10f" % v).rstrip("0").rstrip(".")


def replace_cn(text: str) -> str:
    """Convert Chinese numerals / percentages / fractions to Arabic forms."""

    def pct(m):
        try:
            return _fmt_num(cn_to_number(m.group(1))) + "%"
        except Exception:
            return m.group(0)

    def frac(m):
        try:
            # A分之B = B/A  (三分之一 -> 1/3)
            den = cn_to_number(m.group(1))
            num = cn_to_number(m.group(2))
            if den:
                return f"{_fmt_num(num)}/{_fmt_num(den)}"
        except Exception:
            pass
        return m.group(0)

    t = _CN_PCT.sub(pct, text)
    t = _CN_FRAC.sub(frac, t)

    def rep(m):
        try:
            return _fmt_num(cn_to_number(m.group(0)))
        except Exception:
            return m.group(0)

    return _CN_RUN.sub(rep, t)


# --------------------------------------------------------------------------
# numeric extraction / component matching
# --------------------------------------------------------------------------
_SURD = re.compile(r"(\d+(?:\.\d+)?)?\*?√\(?(\d+(?:\.\d+)?)\)?")
_NUM = re.compile(r"(?<![\d.])-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?%?")
#: split on , ; 或 和, but keep thousands separators such as "1,000" intact
_SPLIT = re.compile(r"(?<!\d)[,;]|[,;](?!\d{3}(?!\d))|或|和")


def numbers_in(text: str) -> list[float]:
    """All numeric values in a short answer component (labels stripped)."""
    t = norm_text(text)
    t = replace_cn(t)
    vals: list[float] = []

    def srep(m):
        coef = float(m.group(1)) if m.group(1) else 1.0
        rad = float(m.group(2))
        vals.append(coef * math.sqrt(rad))
        return " "

    rest = _SURD.sub(srep, t)
    for m in _NUM.finditer(rest):
        tok = m.group(0)
        neg = tok.startswith("-")
        body = tok[1:] if neg else tok
        is_pct = body.endswith("%")
        if is_pct:
            body = body[:-1]
        try:
            if "/" in body:
                a, b = body.split("/", 1)
                v = float(a) / float(b)
            else:
                v = float(body)
        except (ValueError, ZeroDivisionError):
            continue
        if neg:
            v = -v
        vals.append(v)
        if is_pct:
            vals.append(v / 100.0)
    return vals


def split_components(text: str) -> list[str]:
    # normalize Chinese punctuation/digits first so ，、； are treated like , ; 
    t = norm_text(text)
    parts = [p.strip() for p in _SPLIT.split(t) if p.strip()]
    return parts or ([t.strip()] if t.strip() else [])


_STOP_CHARS = set("的是了为做好事结论所以答即得有")
_NEGATION = re.compile(r"不是|并非|不能|无法|没有|无解|不一定")
_INEQ = re.compile(r"<=|>=|<|>")
_LABEL = re.compile(r"^([a-z][a-z0-9]*)\s*=")


def _num_close(a: float, b: float, tol: float) -> bool:
    if a == b:
        return True
    return abs(a - b) <= max(1e-9, tol * max(abs(a), abs(b)))


def _content(s: str) -> str:
    t = re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", norm_text(s))
    return "".join(ch for ch in t if ch not in _STOP_CHARS)


def _ineq_ops(s: str) -> list[str]:
    return sorted(_INEQ.findall(norm_text(s)))


def _label(s: str) -> str:
    m = _LABEL.match(norm_text(s))
    return m.group(1) if m else ""


def component_match(gold_comp: str, model_comp: str, tol: float = 5e-3) -> bool:
    # An x > 3.5 vs x < 3.5 (or x = 3) mismatch must not pass on numbers alone.
    if _ineq_ops(gold_comp) != _ineq_ops(model_comp):
        return False
    # Labelled assignments (x = 7 / y = 4, a_9 = 17 / S_9 = 81) must keep labels
    # when the model also writes labels; an unlabelled model answer stays lenient.
    gl, ml = _label(gold_comp), _label(model_comp)
    if gl and ml and gl != ml:
        return False
    gn = numbers_in(gold_comp)
    mn = numbers_in(model_comp)
    if gn:
        if mn and any(_num_close(g, m, tol) for g in gn for m in mn):
            return True
        return norm_text(gold_comp) == norm_text(model_comp)
    if _NEGATION.search(model_comp):
        return False
    gs, ms = norm_text(gold_comp), norm_text(model_comp)
    if gs and (gs == ms or (len(gs) >= 2 and gs in ms)):
        return True
    gc, mc = _content(gold_comp), _content(model_comp)
    if gc:
        return gc in mc or (len(mc) >= 2 and mc in gc)
    return bool(ms) and bool(gs) and (gs in ms or ms in gs)


def grade(gold_answer: str, got_text: str, tol: float = 5e-3) -> tuple[bool, str, str]:
    """Return ``(ok, extracted_answer, why)``."""
    got = extract_final_answer(got_text)
    if not got:
        return False, "", "no_answer"
    gcomps = split_components(gold_answer)
    mcomps = split_components(got)
    if not gcomps:
        return False, got, "empty_gold"
    if not mcomps:
        return False, got, "empty_model"
    used = [False] * len(mcomps)
    missing = []
    for gc in gcomps:
        hit = False
        for j, mc in enumerate(mcomps):
            if used[j]:
                continue
            if component_match(gc, mc, tol):
                used[j] = True
                hit = True
                break
        if not hit:
            missing.append(gc)
    if missing:
        return False, got, "missing:" + "|".join(missing)[:200]
    extra_numeric = [mc for j, mc in enumerate(mcomps) if not used[j] and numbers_in(mc)]
    if extra_numeric:
        return False, got, "extra:" + "|".join(extra_numeric)[:200]
    return True, got, ""


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def _norm_q(s: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", str(s or "").lower())


_WRAPPED = re.compile(r"^\s*问[：:].*答[：:]\s*$", re.S)


def row_prompt(r: dict) -> str:
    q = str(r.get("q") or r.get("prompt") or r.get("question") or "")
    if _WRAPPED.match(q):
        return q
    return f"问：{q}\n答："


def row_gold(r: dict) -> str:
    if r.get("gold") not in (None, ""):
        return str(r["gold"])
    if r.get("want") not in (None, ""):
        return str(r["want"])
    return extract_final_answer(r.get("answer") or r.get("response") or "")


def load_rows(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _load_ev610():
    spec = importlib.util.spec_from_file_location("ev610", REPO / "ops/eval/_eval610.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    return ev


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="", help="checkpoint .pt (not needed with --gold-only)")
    ap.add_argument("--tok", default=str(DEFAULT_TOK))
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--out", default="", help="result JSON (default <data>.eval.json)")
    ap.add_argument("--raw-out", default="", help="optional JSONL with raw generations")
    ap.add_argument("--name", default="model")
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--ban", type=int, default=3, help="n-gram repeat ban passed to _eval610.gen (0=off)")
    ap.add_argument("--limit", type=int, default=0, help="first N rows only (0 = all)")
    ap.add_argument("--tol", type=float, default=5e-3, help="relative numeric tolerance")
    ap.add_argument("--gold-only", action="store_true",
                    help="grade reference answers (no model); expects 100%")
    a = ap.parse_args(argv)

    rows = load_rows(a.data)
    if a.limit and a.limit > 0:
        rows = rows[:a.limit]
    if not rows:
        raise SystemExit(f"no rows in {a.data}")

    tok = model = ev = None
    if not a.gold_only:
        if not a.ckpt:
            raise SystemExit("--ckpt is required unless --gold-only")
        import torch  # noqa: F401  (ev610 needs torch)
        from tokenizers import Tokenizer
        ev = _load_ev610()
        tok = Tokenizer.from_file(a.tok)
        model = ev.build(a.ckpt)
        print(f"[v35] model={pathlib.Path(a.ckpt).name} rows={len(rows)} max_new={a.max_new} ban={a.ban}", flush=True)

    records = []
    n_ok = 0
    for i, r in enumerate(rows, 1):
        q = str(r.get("q") or r.get("prompt") or r.get("question") or "")
        gold = row_gold(r)
        if a.gold_only:
            raw = str(r.get("answer") or r.get("response") or gold)
            if not raw.strip():
                raw = gold
        else:
            raw = ev.gen(model, tok, row_prompt(r), max_new=a.max_new, ban=a.ban)
        ok, got, why = grade(gold, raw, a.tol)
        n_ok += int(ok)
        records.append({
            "i": i,
            "id": r.get("id", r.get("qid", i)),
            "category": str(r.get("category") or r.get("kind") or r.get("dim") or "?"),
            "difficulty": str(r.get("difficulty") or ""),
            "q": q,
            "prompt": row_prompt(r),
            "gold": gold,
            "got": got,
            "ok": bool(ok),
            "why": why,
            "raw": raw,
        })
        if i % 20 == 0 or i == len(rows):
            print(f"[{i}/{len(rows)}] ok={n_ok} ({n_ok / i:.1%})", flush=True)

    # ---- row-level and unique-question metrics ---------------------------
    by_cat_rows: dict[str, list[int]] = {}
    groups: dict[tuple[str, str], list[dict]] = collections.OrderedDict()
    for rec in records:
        cat = rec["category"]
        by_cat_rows.setdefault(cat, [0, 0])
        by_cat_rows[cat][0] += int(rec["ok"])
        by_cat_rows[cat][1] += 1
        groups.setdefault((cat, _norm_q(rec["q"])), []).append(rec)

    by_cat_u: dict[str, list[int]] = {}
    for (cat, _k), rs in groups.items():
        by_cat_u.setdefault(cat, [0, 0])
        by_cat_u[cat][0] += int(all(r["ok"] for r in rs))
        by_cat_u[cat][1] += 1

    by_category = {}
    for cat in sorted(by_cat_rows):
        okr, nr = by_cat_rows[cat]
        oku, nu = by_cat_u.get(cat, [0, 0])
        by_category[cat] = {
            "n_unique": nu, "ok_unique": oku, "rate_unique": oku / max(1, nu),
            "n_rows": nr, "ok_rows": okr, "rate_rows": okr / max(1, nr),
        }
    n_rows, ok_rows = len(records), sum(int(r["ok"]) for r in records)
    g_all = list(groups.values())
    n_unique = len(g_all)
    ok_unique = sum(int(all(r["ok"] for r in rs)) for rs in g_all)

    out = {
        "name": a.name,
        "data": str(a.data),
        "mode": "gold_only" if a.gold_only else "model",
        "max_new": a.max_new,
        "ban": a.ban,
        "tol": a.tol,
        "n_rows": n_rows, "ok_rows": ok_rows, "rate_rows": ok_rows / max(1, n_rows),
        "n_unique": n_unique, "ok_unique": ok_unique, "rate_unique": ok_unique / max(1, n_unique),
        "by_category": by_category,
        "records": records,
    }
    out_path = pathlib.Path(a.out) if a.out else pathlib.Path(str(a.data) + ".eval.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    if a.raw_out:
        rp = pathlib.Path(a.raw_out)
        rp.parent.mkdir(parents=True, exist_ok=True)
        with rp.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps({
                    "i": rec["i"], "id": rec["id"], "category": rec["category"],
                    "q": rec["q"], "gold": rec["gold"], "got": rec["got"],
                    "ok": rec["ok"], "why": rec["why"], "raw": rec["raw"],
                }, ensure_ascii=False) + "\n")

    print("\n=== V35 Chinese Reasoning (primary = unique question) ===")
    print(f"  unique {ok_unique}/{n_unique} = {ok_unique / max(1, n_unique):.1%}   "
          f"rows {ok_rows}/{n_rows} = {ok_rows / max(1, n_rows):.1%}")
    for cat, v in by_category.items():
        print(f"  {cat:<6} unique {v['ok_unique']:>3}/{v['n_unique']:<3} {v['rate_unique']:>6.1%}   "
              f"rows {v['ok_rows']:>3}/{v['n_rows']:<3} {v['rate_rows']:>6.1%}")
    if a.gold_only and n_ok != n_rows:
        bad = [r for r in records if not r["ok"]]
        print(f"\n[gold self-test] FAILED rows={len(bad)}; first few:")
        for r in bad[:10]:
            print(f"  {r['id']} gold={r['gold']!r} got={r['got']!r} why={r['why']}")
        return 1
    if a.gold_only:
        print("\n[gold self-test] all reference answers extracted+graded as correct")
    print(f"\n[v35] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
