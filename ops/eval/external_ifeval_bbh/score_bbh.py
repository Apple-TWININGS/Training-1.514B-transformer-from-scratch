#!/usr/bin/env python
"""Deterministic BBH scorer for the fixed 27x20 V15 subset.

Two scoring views are saved for transparency:
  * official : close replication of lm-eval-harness BBH zeroshot flexible-extract
  * format   : our headline answer-format extractor (extends official flexible
               extraction to bare leading option letters / Option A forms, and
               uses the final numeric answer for the two numeric tasks)
No LLM judge is used.
"""
from __future__ import annotations

import collections
import json
import math
import re
import string
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUBSET = ROOT / "data/bbh/subset_manifest.json"
RAW = ROOT / "results/bbh_v15_subset540.jsonl"
OUT_SCORED = ROOT / "results/bbh_v15_subset540_scored.jsonl"
OUT_SUMMARY = ROOT / "results/bbh_v15_scores.json"


def norm_punct_lower(s: str) -> str:
    s = s.lower()
    tbl = dict.fromkeys(i for i in range(sys.maxunicode) if unicodedata.category(chr(i)).startswith("P"))
    return s.translate(tbl)


def norm_exact(s: str) -> str:
    for pat in [r"\.$", ",", "\n", r"\\", '"']:
        s = re.sub(pat, "", s)
    return s.strip().lower()


def options_from_input(text: str) -> list[tuple[str, str]]:
    """[(letter, choice_text_after_label), ...] from lines starting (A)."""
    out = []
    for m in re.finditer(r"\(([A-Z])\)([^\n^\(]*)", text):
        out.append((m.group(1), m.group(2).strip()))
    return out


def regex_first(response: str, pattern: str) -> str:
    matches = re.findall(pattern, response)
    if not matches:
        return ""
    m = matches[0]
    if isinstance(m, tuple):
        non_empty = [x for x in m if x]
        if not non_empty:
            return ""
        m = non_empty[0]
    return m.strip()


def mc_official(response: str, choices: list[tuple[str, str]]) -> str:
    # MultiChoiceRegexFilter: first regex match (X), then choice text, then ": X"
    m = regex_first(response, r"(\([A-Z]\))")
    if m:
        return m
    normalized_resp = norm_punct_lower(response)
    # longest choice first, mirroring the harness fallback
    for letter, text in sorted(choices, key=lambda x: len(norm_punct_lower(x[1])), reverse=True):
        key = norm_punct_lower(text)
        if key and key in normalized_resp:
            return f"({letter})"
    return ""


def mc_extended(response: str, choices: list[tuple[str, str]]) -> str:
    m = regex_first(response, r"(\([A-Z]\))")
    if m:
        return m
    valid = {letter for letter, _ in choices}
    # explicit answer / option cue
    m2 = re.search(r"(?i)\b(?:answer|option|choice)\b\s*(?:is|:|=)?\s*[\(\[]?\s*([A-Z])(?![A-Za-z])", response)
    if m2 and m2.group(1).upper() in valid:
        return f"({m2.group(1).upper()})"
    # bare leading option letter, e.g. "D" or "D."
    m3 = re.match(r"^\s*[\(\[\*`'\" ]*([A-Z])(?:[\)\].:,*`'\" ]|$)", response)
    if m3 and m3.group(1) in valid:
        return f"({m3.group(1)})"
    # official choice-text / : letter fallbacks
    normalized_resp = norm_punct_lower(response)
    for letter, text in sorted(choices, key=lambda x: len(norm_punct_lower(x[1])), reverse=True):
        key = norm_punct_lower(text)
        if key and key in normalized_resp:
            return f"({letter})"
    m4 = re.search(r":\s*([A-Z])(?![A-Za-z])", response)
    if m4 and m4.group(1) in valid:
        return f"({m4.group(1)})"
    return ""


NUM_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}


def first_number(response: str) -> str:
    matches = re.findall(r"([-0-9]+)", response)
    if matches:
        return matches[0].strip()
    m = re.search(r"\b(" + "|".join(NUM_WORDS) + r")\b", response.lower())
    if m:
        return str(NUM_WORDS[m.group(1)])
    return ""


def last_number(response: str) -> str:
    matches = re.findall(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?", response.replace("−", "-"))
    if matches:
        return matches[-1].replace(",", "").strip()
    words = re.findall(r"\b(" + "|".join(NUM_WORDS) + r")\b", response.lower())
    if words:
        return str(NUM_WORDS[words[-1]])
    return ""


def word_sort_official(response: str, input_text: str) -> str:
    words = input_text.split("List:")[1].strip().split()
    regex = re.compile("|".join([rf"\b{re.escape(w)}\b" for w in words]))
    matches = regex.findall(response)
    ordered_words = reversed(dict.fromkeys(reversed(matches)))
    return " ".join(ordered_words)


def word_sort_tokens(response: str, input_text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", response.lower())


def dyck_extract(response: str) -> str:
    # literal flexible-extract regex from the lm-eval task YAML
    pattern = r'(?<= )([\" \[\(<{}\>\)\]]+)|([\" \[\(<{}\>\)\]]+)'
    return regex_first(response, pattern)


def official_extract(task: str, response: str, item: dict) -> str:
    choices = options_from_input(item["input"])
    mc_tasks = {
        "date_understanding", "disambiguation_qa", "geometric_shapes", "hyperbaton",
        "logical_deduction_five_objects", "logical_deduction_seven_objects",
        "logical_deduction_three_objects", "movie_recommendation", "penguins_in_a_table",
        "reasoning_about_colored_objects", "ruin_names", "salient_translation_error_detection",
        "snarks", "temporal_sequences", "tracking_shuffled_objects_five_objects",
        "tracking_shuffled_objects_seven_objects", "tracking_shuffled_objects_three_objects",
    }
    if task in mc_tasks:
        return mc_official(response, choices)
    if task == "boolean_expressions":
        return regex_first(response, r"\b(True|False)\b")
    if task == "causal_judgement":
        return regex_first(response, r"\b(Yes|No|yes|no)\b")
    if task == "formal_fallacies":
        return regex_first(response, r"\b(valid|invalid)\b")
    if task == "navigate":
        return regex_first(response, r"\b(Yes|No|yes|no)\b")
    if task == "sports_understanding":
        return map_regex_first(response, [
            (r"\b(no|not plausible)\b", "no"), (r"\b(yes|plausible)\b", "yes")])
    if task == "web_of_lies":
        return map_regex_first(response, [
            (r"\b(no|does not tell the truth|is not telling the truth)\b", "no"),
            (r"\b(yes|tells the truth|is telling the truth)\b", "yes")])
    if task in ("multistep_arithmetic_two", "object_counting"):
        return first_number(response)
    if task == "dyck_languages":
        return dyck_extract(response)
    if task == "word_sorting":
        return word_sort_official(response, item["input"])
    raise KeyError(task)


def map_regex_first(response: str, patterns: list[tuple[str, str]]) -> str:
    best = None
    for pat, value in patterns:
        m = re.search(pat, response, flags=re.IGNORECASE)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), value)
    return best[1] if best else ""


def extended_extract(task: str, response: str, item: dict) -> str:
    choices = options_from_input(item["input"])
    mc_tasks = {
        "date_understanding", "disambiguation_qa", "geometric_shapes", "hyperbaton",
        "logical_deduction_five_objects", "logical_deduction_seven_objects",
        "logical_deduction_three_objects", "movie_recommendation", "penguins_in_a_table",
        "reasoning_about_colored_objects", "ruin_names", "salient_translation_error_detection",
        "snarks", "temporal_sequences", "tracking_shuffled_objects_five_objects",
        "tracking_shuffled_objects_seven_objects", "tracking_shuffled_objects_three_objects",
    }
    if task in mc_tasks:
        return mc_extended(response, choices)
    if task == "formal_fallacies":
        v = regex_first(response, r"\b(valid|invalid)\b")
        if v:
            return v.lower()
        m = re.search(r"(?i)\b(?:option|answer|choice)\b\s*(?:is|:|=)?\s*([A-Z])\b", response)
        if not m:
            m = re.match(r"^\s*([A-Z])(?:[\.\): ]|$)", response)
        if m and m.group(1).upper() in ("A", "B"):
            return "valid" if m.group(1).upper() == "A" else "invalid"
        return ""
    if task == "navigate":
        v = regex_first(response, r"\b(Yes|No|yes|no)\b")
        if v:
            return v.title()
        m = re.search(r"(?i)\b(?:option|answer|choice)\b\s*(?:is|:|=)?\s*([A-Z])\b", response)
        if not m:
            m = re.match(r"^\s*([A-Z])(?:[\.\): ]|$)", response)
        if m and m.group(1).upper() in ("A", "B"):
            return "Yes" if m.group(1).upper() == "A" else "No"
        return ""
    if task in ("multistep_arithmetic_two", "object_counting"):
        return last_number(response)
    return official_extract(task, response, item)


def canonical(task: str, value: str, item: dict):
    if task == "word_sorting":
        return norm_exact(value)
    if task in ("multistep_arithmetic_two", "object_counting"):
        try:
            f = float(str(value).replace(",", "").strip())
            return int(f) if f.is_integer() else f
        except Exception:
            return str(value).strip()
    if task == "dyck_languages":
        # whitespace is not semantically relevant in the bracket sequence
        return re.sub(r"\s+", "", str(value))
    return norm_exact(str(value))


def wilson(k: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def main():
    manifest = json.loads(SUBSET.read_text(encoding="utf-8"))
    raw_rows = [json.loads(l) for l in RAW.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Re-create the exact sampled inputs/targets from official files + manifest indices
    sample_manifest = json.loads((ROOT / "data/bbh/subset_manifest.json").read_text(encoding="utf-8"))
    items = []
    for t in manifest["tasks"]:
        task = t["task"]
        examples = json.loads((ROOT / f"data/bbh/{task}.json").read_text(encoding="utf-8"))["examples"]
        for idx in t["indices"]:
            ex = examples[idx]
            items.append({"id": f"{task}:{idx}", "task": task, "index": idx, "input": ex["input"], "target": ex["target"]})
    by_id = {it["id"]: it for it in items}
    assert len(raw_rows) == len(items) == 540, (len(raw_rows), len(items))
    assert {r["id"] for r in raw_rows} == set(by_id), "id set mismatch"
    scored = []
    for r in raw_rows:
        it = by_id[r["id"]]
        target = it["target"]
        raw_o = official_extract(it["task"], r["response"], it)
        raw_e = extended_extract(it["task"], r["response"], it)
        correct_o = canonical(it["task"], raw_o, it) == canonical(it["task"], target, it)
        correct_e = canonical(it["task"], raw_e, it) == canonical(it["task"], target, it)
        scored.append({
            "id": r["id"], "task": it["task"], "index": it["index"], "target": target,
            "response": r["response"], "finish_reason": r["finish_reason"],
            "n_new_tokens": r["n_new_tokens"],
            "extracted_official": raw_o, "correct_official": bool(correct_o),
            "extracted_format": raw_e, "correct_format": bool(correct_e),
        })
    OUT_SCORED.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in scored) + "\n", encoding="utf-8")

    def summarize(key):
        ok = sum(int(x[key]) for x in scored)
        n = len(scored)
        per_task = collections.defaultdict(lambda: [0, 0])
        per_cat = collections.defaultdict(lambda: [0, 0])
        for x in scored:
            per_task[x["task"]][0] += int(x[key]); per_task[x["task"]][1] += 1
            cat = task_category(x["task"])
            per_cat[cat][0] += int(x[key]); per_cat[cat][1] += 1
        return {
            "correct": ok, "total": n, "accuracy": round(ok / n, 6),
            "accuracy_pct": round(100 * ok / n, 2),
            "wilson95": wilson(ok, n),
            "per_task": {t: {"correct": v[0], "total": v[1], "accuracy": round(v[0] / v[1], 4)} for t, v in sorted(per_task.items())},
            "per_task_accuracy": {t: round(v[0] / v[1], 6) for t, v in sorted(per_task.items())},
            "macro_task_accuracy": round(sum(v[0] / v[1] for v in per_task.values()) / len(per_task), 6),
            "by_category": {c: {"correct": v[0], "total": v[1], "accuracy": round(v[0] / v[1], 4)} for c, v in sorted(per_cat.items())},
        }

    s_o = summarize("correct_official")
    s_f = summarize("correct_format")
    finish = dict(collections.Counter(x["finish_reason"] for x in scored))
    lens = [x["n_new_tokens"] for x in scored]
    summary = {
        "model": "V15 ckpt_sft_233000_v15_cmmlu.pt",
        "benchmark": "BBH (BIG-Bench-Hard official 27 tasks)",
        "protocol": "fixed stratified subset: 20/task, seed=20261221, SHA256-index ranking; NOT full BBH",
        "seed": 20261221,
        "n_tasks": len(manifest["tasks"]),
        "n_total": len(scored),
        "full_bbh_total": 6511,
        "prompt_suffix": "\nAnswer:",
        "decoding": "greedy, bf16, max_new=512, EOS stop",
        "finish_reasons": finish,
        "generated_tokens_total": sum(lens),
        "generated_tokens_median": sorted(lens)[len(lens) // 2],
        "headline_method": "extended deterministic answer-format extraction",
        "headline": s_f,
        "official_lm_eval_flexible": s_o,
        "official_vs_format_disagreements": sum(int(a["correct_official"] != a["correct_format"]) for a in scored),
    }
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"HEADLINE format : {s_f['correct']}/{s_f['total']} = {s_f['accuracy_pct']:.2f}%  Wilson95 {s_f['wilson95']}  macro={s_f['macro_task_accuracy']*100:.2f}%")
    print(f"OFFICIAL flex   : {s_o['correct']}/{s_o['total']} = {s_o['accuracy_pct']:.2f}%  Wilson95 {s_o['wilson95']}  macro={s_o['macro_task_accuracy']*100:.2f}%")
    print(f"disagreements = {summary['official_vs_format_disagreements']}")
    print("task                         official        format")
    for t in sorted(s_f["per_task"]):
        o = s_o["per_task"][t]; f = s_f["per_task"][t]
        print(f"{t:28s} {o['correct']:2d}/{o['total']} {o['accuracy']*100:5.1f}%  {f['correct']:2d}/{f['total']} {f['accuracy']*100:5.1f}%")
    print("by category (format):", s_f["by_category"])


def task_category(task: str) -> str:
    if task in ("multistep_arithmetic_two", "object_counting"):
        return "numeric"
    if task in ("boolean_expressions", "dyck_languages", "word_sorting"):
        return "symbolic/free-form"
    if task in ("causal_judgement", "formal_fallacies", "navigate", "sports_understanding", "web_of_lies"):
        return "binary/logical"
    return "multiple-choice"


if __name__ == "__main__":
    main()
