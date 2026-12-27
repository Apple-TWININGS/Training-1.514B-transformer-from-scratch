#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage-1 quality gate for the new MLP-only expert datasets.

The gate is deterministic and auditable: it never drops a row silently, every
drop carries a `hard_fail` reason, and every surviving row carries soft flags
plus a rule score. Stage 2 (`_expert_teacher_score.py`) adds a teacher-model
rubric score on the rows that pass here.

Design notes
------------
* Row-level, JSONL in / JSONL out. The input schema is usually
  ``prompt/answer/tag``; the Code-CN GSM8K train file uses ``q/steps/ans`` and
  is normalised to ``prompt/answer`` (eval files must never be passed here).
* Profiles describe the *shape* of a good answer, not a domain label:
  ``zh_reasoning``, ``gsm8k_zh``, ``hard_numeric``, ``translation``,
  ``english_explain`` and ``english_qa``. A threshold that is right for a
  300-char maths derivation would wrongly kill a one-line table result, so the
  rules are profile-specific.
* The rules are deliberately conservative. Anything uncertain is a soft flag
  and is left for the teacher/rubric stage and the audit sample; only clear
  defects are hard failures.
* No third-party imports: this file must stay importable in CI on a laptop.

Usage (002)
-----------
    python ops/sft/_expert_quality_gate.py \
        --src /root/autodl-tmp/e_api/math_phys_cs.jsonl \
        --profile auto --out /root/autodl-tmp/quality_new_experts/reasoning/math_phys_cs.gated.jsonl
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import re
import statistics
import sys
from typing import Any

# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

CJK = re.compile(r"[\u4e00-\u9fff]")
ASCII_LETTER = re.compile(r"[A-Za-z]")
#: C0/C1 controls except \n, \t, \r
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
PRIVATE_USE = re.compile(r"[\ue000-\uf8ff]")
#: obvious repeated 10+ char block three or more times in a row
REPEAT_BLOCK = re.compile(r"(.{10,}?)\1{2,}", re.S)
#: same character 40+ times (covers `----------`, `aaaaaaaa...`)
REPEAT_CHAR = re.compile(r"(.)\1{39,}", re.S)
#: braces placeholders only when the brace contains a known placeholder word
PLACEHOLDER = re.compile(
    r"(\{(?:question|prompt|answer|name|time|city|place)\}|"
    r"\{(?:问题|题目|答案|姓名|时间|地点)\}|"
    # NB: do not add `NaN` here. English-case-insensitive matching of "nan"
    # hits maintenance / finance / Nancy / Fernando, and NaN is legitimate
    # content in numerical-stability answers.
    r"\bTODO\b|\bTBD\b|\bundefined\b|lorem ipsum|此处省略|待补充|待填写)",
    re.I,
)
#: assistant refusal at the very start of an answer (only hard for short answers)
REFUSAL = re.compile(
    r"^\s*(抱歉|对不起|很抱歉|不好意思|我无法|我不能|作为一个(?:AI|人工智能|语言模型)?|"
    r"I(?:'m| am) sorry|I cannot|I can't|As an AI)",
    re.I,
)
PLACEHOLDER_ANSWER = re.compile(r"^\s*(N/?A|n/?a|无|暂无|不知道|不清楚|未知|-+|—+)\s*$")

NUMBER_ANSWER = re.compile(r"^[-+]?\d[\d,]*(?:\.\d+)?%?$")

FINAL_TERMINATORS = "。！？.!?）)】」』\"”`"


def _nospace(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _ratio(pattern: re.Pattern[str], text: str) -> float:
    return len(pattern.findall(text)) / max(1, len(text))


def _uniq_ngrams(text: str, n: int) -> float:
    t = _nospace(text)
    if len(t) < n + 1:
        return 1.0
    grams = [t[i:i + n] for i in range(len(t) - n + 1)]
    return len(set(grams)) / len(grams)


def _shared_ngrams(query: str, answer: str, n: int = 8) -> float:
    """Fraction of query n-grams that also appear in the answer."""
    q = _nospace(query)
    a = _nospace(answer)
    if len(q) < n + 1:
        return 0.0
    qg = {q[i:i + n] for i in range(len(q) - n + 1)}
    ag = {a[i:i + n] for i in range(len(a) - n + 1)}
    return len(qg & ag) / len(qg)


def _direction(prompt: str) -> str:
    p = prompt.lower()
    if ("译成英文" in prompt or "翻译成英文" in prompt or "译为英文" in prompt
            or "translate into english" in p or "translate to english" in p
            or "translate into english" in p):
        return "to_en"
    if ("译成中文" in prompt or "翻译成中文" in prompt or "译为中文" in prompt
            or "translate into chinese" in p or "translate to chinese" in p):
        return "to_zh"
    return "unknown"


def _cjk_ratio(text: str) -> float:
    t = _nospace(text)
    return len(CJK.findall(t)) / max(1, len(t))


def _ascii_ratio(text: str) -> float:
    t = _nospace(text)
    return len(ASCII_LETTER.findall(t)) / max(1, len(t))


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------

#: answer length bounds (hard_min, soft_min, soft_max, hard_max) in characters
PROFILES: dict[str, dict[str, Any]] = {
    "zh_reasoning": {"hard_min": 20, "soft_min": 100, "soft_max": 4000, "hard_max": 12000},
    "gsm8k_zh": {"hard_min": 25, "soft_min": 80, "soft_max": 4000, "hard_max": 12000},
    "gsm8k_en": {"hard_min": 25, "soft_min": 80, "soft_max": 4000, "hard_max": 12000},
    "hard_numeric": {"hard_min": 1, "soft_min": 1, "soft_max": 12, "hard_max": 16},
    "translation": {"hard_min": 15, "soft_min": 40, "soft_max": 3000, "hard_max": 8000},
    "english_explain": {"hard_min": 30, "soft_min": 100, "soft_max": 4000, "hard_max": 12000},
    "english_qa": {"hard_min": 5, "soft_min": 20, "soft_max": 2000, "hard_max": 8000},
}

TAG_PROFILE = {
    "math_phys_cs": "zh_reasoning",
    "cot_zh": "zh_reasoning",
    "tsinghua": "zh_reasoning",
    "cs408": "zh_reasoning",
    "gsm8k_cn_train": "gsm8k_zh",
    "gsm8k_zh": "gsm8k_zh",
    "gsm8k_train": "gsm8k_en",
    "gsm8k_en": "gsm8k_en",
    "hard_arith_strict": "hard_numeric",
    "hard_table_strict": "hard_numeric",
    "translation": "translation",
    "english_vocab": "english_explain",
    "english_grammar": "english_explain",
    "english_qa": "english_qa",
    # API-generated short arithmetic (sft_arith_25k.jsonl); the answers are
    # short step-by-step derivations, so they share the zh reasoning rules.
    "arith_add": "zh_reasoning",
    "arith_sub": "zh_reasoning",
    "arith_div": "zh_reasoning",
    "arith_mul": "zh_reasoning",
    "arith_multi": "zh_reasoning",
    "arith_word": "zh_reasoning",
    "arith_vertical": "zh_reasoning",
    "arith_vertical_v2": "zh_reasoning",
}

ARITH_TAGS = {"arith_add", "arith_sub", "arith_div", "arith_mul", "arith_multi", "arith_word",
              "arith_vertical", "arith_vertical_v2"}

FILENAME_PROFILE = {
    "math_phys_cs.jsonl": "zh_reasoning",
    "cot_zh.jsonl": "zh_reasoning",
    "tsinghua.jsonl": "zh_reasoning",
    "cs408.jsonl": "zh_reasoning",
    "gsm8k_cn_train.jsonl": "gsm8k_zh",
    "sft7_gsm8k.jsonl": "gsm8k_en",
    "translation.jsonl": "translation",
    "english_vocab.jsonl": "english_explain",
    "english_grammar.jsonl": "english_explain",
    "english_qa.jsonl": "english_qa",
    "sft_arith_25k.jsonl": "zh_reasoning",
    "scratch_vertical.jsonl": "zh_reasoning",
    "scratch_vertical_v2.jsonl": "zh_reasoning",
}


def infer_profile(tag: str, src_name: str) -> str:
    if tag in TAG_PROFILE:
        return TAG_PROFILE[tag]
    if src_name in FILENAME_PROFILE:
        return FILENAME_PROFILE[src_name]
    if "gsm8k" in src_name.lower():
        return "gsm8k_zh"
    raise ValueError(f"cannot infer profile for tag={tag!r} src={src_name!r}; pass --profile")


# ---------------------------------------------------------------------------
# Row assessment
# ---------------------------------------------------------------------------

SOFT_PENALTY = {
    "short_answer": 0.15,
    "long_answer": 0.10,
    "truncated_ending": 0.10,
    "unbalanced_code_fence": 0.05,
    "low_uniq4": 0.15,
    "repetition_soft": 0.25,
    "placeholder_soft": 0.15,
    "refusal_soft": 0.20,
    "prompt_short": 0.05,
    "prompt_low_cjk": 0.10,
    "prompt_placeholders": 0.10,
    "answer_low_cjk": 0.15,
    "answer_copies_prompt": 0.25,
    "language_soft": 0.15,
    "direction_unknown": 0.10,
    "numeric_answer_noisy": 0.10,
}


def assess(prompt: str, answer: str, profile: str, tag: str = "") -> dict[str, Any]:
    """Return flags, features and a rule score for one (prompt, answer) row."""
    if profile not in PROFILES:
        raise ValueError(f"unknown profile: {profile}")
    p = str(prompt or "")
    a = str(answer or "")
    ps = p.strip()
    as_ = a.strip()
    hard: list[str] = []
    soft: list[str] = []

    # --- shared hard failures -------------------------------------------------
    if not ps:
        hard.append("empty_prompt")
    if not as_:
        hard.append("empty_answer")
    if len(ps) < 4:
        hard.append("prompt_too_short")
    elif len(ps) < 8:
        soft.append("prompt_short")

    bad_p = ("\ufffd" in p) or bool(CONTROL.search(p)) or bool(PRIVATE_USE.search(p))
    bad_a = ("\ufffd" in a) or bool(CONTROL.search(a)) or bool(PRIVATE_USE.search(a))
    if bad_p:
        hard.append("prompt_bad_char")
    if bad_a:
        hard.append("answer_bad_char")

    if PLACEHOLDER_ANSWER.match(as_):
        hard.append("placeholder_answer")

    # copy / leakage
    if ps and as_:
        np, na = _nospace(ps), _nospace(as_)
        if np == na:
            hard.append("answer_equals_prompt")
        elif len(np) >= 15 and np in na:
            hard.append("answer_contains_prompt")
        elif len(np) >= 20 and _shared_ngrams(ps, as_) >= 0.90:
            soft.append("answer_copies_prompt")

    # repetition / garbage
    if REPEAT_CHAR.search(a):
        hard.append("repeated_char_run")
    elif REPEAT_BLOCK.search(a):
        soft.append("repetition_soft")
    uniq4 = _uniq_ngrams(a, 4) if len(as_) >= 60 else 1.0
    if len(as_) >= 120 and uniq4 < 0.50:
        if "repetition_soft" not in soft:
            soft.append("low_uniq4")

    # placeholders in the answer
    if as_ and PLACEHOLDER.search(a):
        if PLACEHOLDER.search(a[:200]):
            hard.append("placeholder_residue")
        else:
            soft.append("placeholder_soft")

    # refusal: only a hard fail for short answers; long refusals go to the teacher.
    # Translation answers may legitimately start with "不好意思" / "Sorry" as the
    # translated text (e.g. "Sorry I missed your call"), so never hard-fail those.
    if as_ and profile != "translation" and REFUSAL.search(a):
        if len(as_) < 400:
            hard.append("refusal")
        else:
            soft.append("refusal_soft")

    # truncation / format signals (soft)
    if len(as_) >= 80:
        if as_[-1] in "，,；;：:、—(-（【[「『":
            soft.append("truncated_ending")
        elif as_[-1] not in FINAL_TERMINATORS and not re.search(r"[\dA-Za-z)\]`]$", as_):
            soft.append("truncated_ending")
    if a.count("```") % 2 == 1:
        soft.append("unbalanced_code_fence")
    if PLACEHOLDER.search(p):
        soft.append("prompt_placeholders")

    # --- profile rules ---------------------------------------------------------
    bounds = PROFILES[profile]
    la = len(as_)
    if la < bounds["hard_min"]:
        hard.append("answer_too_short")
    elif la < bounds["soft_min"]:
        soft.append("short_answer")
    if la > bounds["hard_max"]:
        hard.append("answer_too_long")
    elif la > bounds["soft_max"]:
        soft.append("long_answer")

    cjk_a = _cjk_ratio(a)
    ascii_a = _ascii_ratio(a)

    if profile in ("zh_reasoning", "gsm8k_zh"):
        if cjk_a < 0.04:
            hard.append("answer_low_cjk")
        if _cjk_ratio(p) < 0.04:
            soft.append("prompt_low_cjk")
        if profile == "gsm8k_zh":
            # the normalised row appends `答案：<gold>`; require a non-empty tail
            if not re.search(r"答案[：:]\s*\S+", a):
                hard.append("missing_gold_answer")
    elif profile == "gsm8k_en":
        # English GSM8K: English prompt + English CoT ending with `#### N`.
        if ascii_a < 0.35:
            hard.append("answer_low_ascii")
        if cjk_a > 0.05:
            hard.append("answer_has_cjk")
        if _cjk_ratio(p) > 0.10:
            hard.append("prompt_low_ascii")
        if not re.search(r"(?:####|\\boxed|answer)\s*[:：]?\s*[-+]?\d", a, re.I):
            soft.append("no_final_answer_marker")
    elif profile == "hard_numeric":
        if not NUMBER_ANSWER.match(as_):
            hard.append("not_numeric_answer")
        if len(as_) > 8 or "," in as_:
            soft.append("numeric_answer_noisy")
    elif profile == "translation":
        direction = _direction(p)
        if direction == "to_en":
            if ascii_a < 0.30:
                hard.append("wrong_language_for_direction")
            elif ascii_a < 0.45:
                soft.append("language_soft")
        elif direction == "to_zh":
            if cjk_a < 0.25:
                hard.append("wrong_language_for_direction")
            elif cjk_a < 0.35:
                soft.append("language_soft")
        else:
            soft.append("direction_unknown")
    elif profile == "english_explain":
        if cjk_a < 0.05:
            hard.append("answer_low_cjk")
        elif cjk_a < 0.12 or ascii_a < 0.15:
            soft.append("language_soft")
    elif profile == "english_qa":
        if cjk_a > 0.10:
            hard.append("answer_has_cjk")
        elif cjk_a > 0.02:
            soft.append("language_soft")
        if ascii_a < 0.35:
            hard.append("answer_low_ascii")
        elif ascii_a < 0.50:
            soft.append("language_soft")
        if _cjk_ratio(p) > 0.05:
            soft.append("prompt_low_ascii")

    # dedupe soft flags while preserving order
    soft = list(dict.fromkeys(soft))
    hard = list(dict.fromkeys(hard))

    if hard:
        rule_score = 0.0
    else:
        rule_score = max(0.0, 1.0 - sum(SOFT_PENALTY.get(f, 0.05) for f in soft))
        rule_score = round(rule_score, 3)

    return {
        "profile": profile,
        "hard_fail": bool(hard),
        "fail_reasons": hard,
        "soft_flags": soft,
        "rule_score": rule_score,
        "features": {
            "prompt_chars": len(p),
            "answer_chars": len(a),
            "cjk_ratio": round(cjk_a, 4),
            "ascii_ratio": round(ascii_a, 4),
            "uniq4": round(uniq4, 4),
            "shared8_with_prompt": round(_shared_ngrams(p, a), 4),
        },
    }


# ---------------------------------------------------------------------------
# Normalisation / driver
# ---------------------------------------------------------------------------

def normalise_row(row: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Return (row with prompt/answer/tag, tag). Accepts the GSM8K train schema."""
    if "prompt" in row and "answer" in row:
        r = dict(row)
        tag = str(r.get("tag", "") or "")
        if tag == "gsm8k_train" or tag in ARITH_TAGS:
            # SFT-7 stored English GSM8K with 问：…\n答：; SFT-10.2 uses bare
            # questions (as our e_math_phys_cs/e_cot_zh rows do), so strip it.
            # The older API arithmetic pack uses the same wrapper.
            q = str(r["prompt"])
            q = re.sub(r"^\s*问[：:]\s*", "", q)
            q = re.sub(r"\s*答[：:]\s*$", "", q)
            r["prompt"] = q.strip()
    elif "q" in row and "steps" in row:
        r = dict(row)
        # SFT-10.2's e_math_phys_cs / e_cot_zh rows use bare questions (no
        # 问：…答： wrapper), so keep the same prompt convention here.
        r["prompt"] = str(row["q"])
        gold = str(row.get("ans", "") or "").strip()
        r["answer"] = f"{row['steps']}\n答案：{gold}" if gold else str(row["steps"])
        tag = "gsm8k_cn_train"
        r["tag"] = tag
        r["normalized_from"] = "q/steps/ans"
    else:
        raise ValueError(f"unrecognised schema: {sorted(row)}")
    r["prompt"] = str(r.get("prompt", ""))
    r["answer"] = str(r.get("answer", ""))
    return r, tag


def _pct(values: list[int], q: float) -> int:
    if not values:
        return 0
    vals = sorted(values)
    return int(vals[int(q * (len(vals) - 1))])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="input JSONL")
    ap.add_argument("--profile", default="auto",
                    help="auto or one of: " + ", ".join(PROFILES))
    ap.add_argument("--profile-tag", default="", help="with --profile=auto, force a profile for this file")
    ap.add_argument("--tags", default="", help="comma-separated tag allow-list (e.g. hard_arith_strict,hard_table_strict)")
    ap.add_argument("--out", required=True, help="output gated JSONL")
    ap.add_argument("--report", default="", help="optional JSON report path (default: <out>.report.json)")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--hash-prompts", action="store_true",
                    help="flag repeated prompts within this file (soft flag duplicate_prompt)")
    a = ap.parse_args(argv)

    src = pathlib.Path(a.src)
    out = pathlib.Path(a.out)
    report_path = pathlib.Path(a.report) if a.report else pathlib.Path(str(out) + ".report.json")
    allow = {t.strip() for t in a.tags.split(",") if t.strip()}

    out.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    counts = collections.Counter()
    tag_counts = collections.Counter()
    fail_reasons = collections.Counter()
    soft_flags = collections.Counter()
    by_profile: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    answer_lens: list[int] = []
    prompt_lens: list[int] = []
    cjk_ratios: list[float] = []
    rule_scores: list[float] = []
    fail_examples: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    kept = dropped = 0
    reported = 0

    src_name = src.name
    with src.open("r", encoding="utf-8") as fi, out.open("w", encoding="utf-8") as fo:
        for lineno, line in enumerate(fi, 1):
            if not line.strip():
                continue
            counts["input_lines"] += 1
            if a.max_rows and counts["input_lines"] > a.max_rows:
                break
            try:
                raw = json.loads(line)
                row, tag = normalise_row(raw)
            except Exception as exc:  # malformed JSON/schema: record, never hide
                counts["malformed"] += 1
                if reported < 5:
                    fail_examples.append({"line": lineno, "error": f"{type(exc).__name__}: {exc}"})
                    reported += 1
                continue
            if allow and tag not in allow:
                counts["filtered_by_tag"] += 1
                continue

            profile = a.profile if a.profile != "auto" else infer_profile(tag, src_name)
            if a.profile_tag:
                profile = a.profile_tag
            q = assess(row.get("prompt", ""), row.get("answer", ""), profile, tag)
            if a.hash_prompts:
                key = hashlib.sha1(_nospace(row.get("prompt", "")).encode("utf-8")).hexdigest()
                if key in seen_prompts:
                    if not q["hard_fail"]:
                        q["soft_flags"].append("duplicate_prompt")
                        q["rule_score"] = round(max(0.0, q["rule_score"] - 0.10), 3)
                else:
                    seen_prompts.add(key)

            tag_counts[tag or "(no tag)"] += 1
            by_profile[profile]["n"] += 1
            answer_lens.append(q["features"]["answer_chars"])
            prompt_lens.append(q["features"]["prompt_chars"])
            cjk_ratios.append(q["features"]["cjk_ratio"])
            rule_scores.append(q["rule_score"])
            for f in q["fail_reasons"]:
                fail_reasons[f] += 1
                by_profile[profile]["fail:" + f] += 1
            for f in q["soft_flags"]:
                soft_flags[f] += 1
                by_profile[profile]["soft:" + f] += 1

            rec = dict(row)
            rec["_src"] = src_name
            rec["_line"] = lineno
            rec["_q"] = q
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")

            if q["hard_fail"]:
                dropped += 1
                if len(fail_examples) < 12:
                    fail_examples.append({
                        "line": lineno,
                        "tag": tag,
                        "reasons": q["fail_reasons"],
                        "prompt": row.get("prompt", "")[:160],
                        "answer": row.get("answer", "")[:160],
                    })
            else:
                kept += 1

    n = counts["input_lines"] - counts["filtered_by_tag"] - counts["malformed"]
    report = {
        "src": str(src),
        "out": str(out),
        "n_scored": n,
        "kept_after_hard_gate": kept,
        "dropped_after_hard_gate": dropped,
        "keep_rate": round(kept / n, 4) if n else 0.0,
        "counts": dict(counts),
        "tags": dict(tag_counts),
        "fail_reasons": dict(fail_reasons.most_common()),
        "soft_flags": dict(soft_flags.most_common()),
        "by_profile": {k: dict(v) for k, v in by_profile.items()},
        "answer_chars": {"p10": _pct(answer_lens, 0.10), "p50": _pct(answer_lens, 0.50),
                         "p90": _pct(answer_lens, 0.90), "max": max(answer_lens) if answer_lens else 0},
        "prompt_chars": {"p10": _pct(prompt_lens, 0.10), "p50": _pct(prompt_lens, 0.50),
                         "p90": _pct(prompt_lens, 0.90)},
        "cjk_ratio": {"p10": round(sorted(cjk_ratios)[int(0.10 * (len(cjk_ratios) - 1))], 4) if cjk_ratios else 0,
                      "p50": round(statistics.median(cjk_ratios), 4) if cjk_ratios else 0},
        "rule_score": {"mean": round(statistics.mean(rule_scores), 4) if rule_scores else 0,
                       "p10": round(sorted(rule_scores)[int(0.10 * (len(rule_scores) - 1))], 4) if rule_scores else 0},
        "fail_examples": fail_examples,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[gate] {src_name}: input={counts['input_lines']} scored={n} kept={kept} dropped={dropped} "
          f"keep_rate={report['keep_rate']:.1%}")
    if fail_reasons:
        print("[gate]   hard:", ", ".join(f"{k}={v}" for k, v in fail_reasons.most_common(12)))
    if soft_flags:
        print("[gate]   soft:", ", ".join(f"{k}={v}" for k, v in soft_flags.most_common(12)))
    print(f"[gate]   answer chars p10/p50/p90/max = "
          f"{report['answer_chars']['p10']}/{report['answer_chars']['p50']}/"
          f"{report['answer_chars']['p90']}/{report['answer_chars']['max']}")
    print(f"[gate] report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
