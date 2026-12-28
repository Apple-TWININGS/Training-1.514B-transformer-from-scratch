#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V31 format / instruction-following domain data builder.

This script is standalone: it does not import or modify any shared mixer or
existing generator.  It builds the V31 "fmt arm" domain data:

  * new synthetic rows with deterministic constraint validation
    (tag=fmt_v31_gen, skill in len_lines/json_struct/table/list/markdown/
     charset_case/start_end/word_ops/multi_constraint/rewrite/extract/
     short_fact/en_fmt/refuse_clarify);
  * re-screened replay of the old fmt_halluc_clean rows (tag=fmt_v31_replay,
    skill=fmt_replay:*/halluc_*);
  * the tag=ifeval rows from sft10_2_full_mix_v1.jsonl, re-verified against
    their own format constraints (tag=ifeval);
  * the tag=e_quote_instruct rows (tag=e_quote_instruct; meta-commentary
    rewrites dropped).

Every generated/fmt-replay/ifeval row is checked against its own prompt
constraints by `validate_answer`.  All prompts (including prompts from the
reused sources) are normalised and screened against the six required 610-v2
eval files plus a supplementary set of newer probes: exact match, or 8-gram
shingle containment >= 0.68 in either direction (eval-in-candidate or
candidate-in-eval) is dropped.  The 0.68 cut is stricter than the requested
0.70 tier and the 0.90-only default in `_build_expert_mix_v23.EvalScreen`; the
builder reports the final max similarity and zero rows at >= 0.70 / >= 0.90.

Rows are gated-style JSONL: {"prompt", "answer", "tag", "skill"} (UTF-8).
Run:
  python ops/sft/_build_v31_fmt_data.py --out-dir .cache/new_expert_work/fmt_v31
The output should be mixed into the V31 domain mix (~75% domain / ~25% SFT-10.2).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import pathlib
import random
import re
import sys
import unicodedata
from typing import Any, Iterable

ROOT = pathlib.Path(__file__).resolve().parents[2]
SEED = 20261231
# 0.68 is deliberately stricter than the requested 0.70 / 0.90 tiers: the 0.70
# boundary left old `《X资源开发管理法》` replay rows at 0.692 similarity to
# the 610 fictional-law item.
NEAR_THRESHOLD = 0.68
NEAR_STRICT = 0.90
RAW_DIR = ROOT / ".cache/new_expert_work/fmt_v31_raw"
OUT_DIR = ROOT / ".cache/new_expert_work/fmt_v31"
TOKENIZER_PATH = ROOT / "tokenizer65k/tokenizer.json"
REMOTE_SFT20 = pathlib.Path("/root/autodl-tmp/sft_v20")
REMOTE_TOKENIZER = pathlib.Path("/root/autodl-tmp/tokenizer65k/tokenizer.json")
REMOTE_OUT_DIR = pathlib.Path("/root/autodl-tmp/quality_new_experts/fmt_v31")
TAG_GEN = "fmt_v31_gen"
TAG_REPLAY = "fmt_v31_replay"
TAG_IFEVAL = "ifeval"
TAG_QUOTE = "e_quote_instruct"
FIELDS = ("prompt", "answer", "tag", "skill")

# The six evaluation files required by the task.  Other newer probes are
# screened as a supplementary guard (reported separately).
PRIMARY_EVAL = [
    "docs/bench/expert_probes_v26/all.jsonl",
    "docs/bench/expert_suite_v23.jsonl",
    "docs/bench/general140_v24.jsonl",
    "docs/bench/bench300-v3-1123.json",
    "dist/20261122/bench/tool_125.json",
    "dist/20261122/bench/supp_200.json",
]
EXTRA_EVAL_GLOBS = [
    "docs/bench/expert_probes_v*/*.jsonl",
    "docs/bench/bench300-v3.json",
    "docs/bench/false-premise50-20261224.jsonl",
    "docs/bench/hard50-20261224.jsonl",
    "docs/bench/long-open100-20261224.jsonl",
    "docs/bench/fact_probe_120.jsonl",
    "docs/bench/fact_probe_control_20.jsonl",
    "docs/bench/open20_v2.jsonl",
    "docs/bench/bench_new_20261216.jsonl",
    "docs/bench/math_extra_holdout_v31.jsonl",
]

# ---------------------------------------------------------------------------
# Normalisation / shingles / eval screen
# ---------------------------------------------------------------------------
NON_WORD = re.compile(r"[^0-9a-z\u4e00-\u9fff]+")
WS_RE = re.compile(r"\s+")


def norm_prompt(text: str) -> str:
    return NON_WORD.sub("", str(text or "").lower())


def _shingles(norm: str, n: int = 8) -> set[str]:
    if len(norm) < n:
        return set()
    return {norm[i:i + n] for i in range(len(norm) - n + 1)}


def _read_eval_rows(path: pathlib.Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    else:
        data = json.loads(raw)
        if isinstance(data, dict):
            data = data.get("items") or data.get("data") or data.get("questions") or list(data.values())[0]
        rows = data if isinstance(data, list) else []
    return [r for r in rows if isinstance(r, dict)]


def load_eval_prompts(root: pathlib.Path = ROOT) -> list[tuple[str, str]]:
    """Return [(source_name, prompt)] from primary + supplementary eval files."""
    out: list[tuple[str, str]] = []
    seen_files: set[pathlib.Path] = set()
    files: list[tuple[str, pathlib.Path]] = []
    for rel in PRIMARY_EVAL:
        p = root / rel
        if p.is_file():
            files.append(("primary", p))
    extra: list[pathlib.Path] = []
    for pattern in EXTRA_EVAL_GLOBS:
        matches = sorted(root.glob(pattern)) if any(ch in pattern for ch in "*?[") else [root / pattern]
        for p in matches:
            if p.is_file() and p.suffix in (".json", ".jsonl"):
                extra.append(p)
    for p in extra:
        files.append(("extra", p))
    for kind, p in files:
        if p in seen_files:
            continue
        seen_files.add(p)
        try:
            rows = _read_eval_rows(p)
        except Exception as exc:  # pragma: no cover - defensive for local eval drift
            print(f"[eval] unreadable {p}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        for r in rows:
            q = r.get("q") or r.get("prompt") or r.get("question") or ""
            if not q:
                continue
            q = re.sub(r"^\s*问[：:]\s*", "", str(q))
            q = re.sub(r"\s*答[：:]\s*$", "", q)
            out.append((f"{kind}:{p.name}", q.strip()))
    return out


class EvalScreen:
    """Exact + 8-gram shingle containment screen.

    Rejects if the normalised prompt is exactly an eval prompt, or if
    containment in either direction is >= `near` (default 0.70); `near`
    catches the >=0.70 tier requested for V31, while 0.90 is reported as the
    older EvalScreen default.
    """

    def __init__(self, prompts: list[tuple[str, str]], near: float = NEAR_THRESHOLD):
        self.near = near
        self.exact: dict[str, tuple[str, str]] = {}
        self.items: list[tuple[str, str, str, set[str]]] = []
        self.index: dict[str, list[int]] = collections.defaultdict(list)
        for source, q in prompts:
            n = norm_prompt(q)
            if not n:
                continue
            if n in self.exact:
                continue
            self.exact[n] = (source, q)
            sh = _shingles(n)
            if not sh:
                continue
            idx = len(self.items)
            self.items.append((source, q, n, sh))
            for g in sh:
                self.index[g].append(idx)

    def check(self, prompt: str) -> tuple[str | None, float, tuple[str, str] | None]:
        """Return (reason, similarity, (source, eval_prompt))."""
        n = norm_prompt(prompt)
        if not n:
            return None, 0.0, None
        if n in self.exact:
            return "eval_exact", 1.0, self.exact[n]
        sh = _shingles(n)
        if not sh:
            return None, 0.0, None
        cand: set[int] = set()
        for g in sh:
            hit = self.index.get(g)
            if hit:
                cand.update(hit)
        if not cand:
            return None, 0.0, None
        best = 0.0
        best_item: tuple[str, str] | None = None
        for i in cand:
            source, q, _en, es = self.items[i]
            inter = len(sh & es)
            if not inter:
                continue
            sim = max(inter / len(es), inter / len(sh))
            if sim > best:
                best = sim
                best_item = (source, q)
                if best >= 1.0:
                    break
        if best >= self.near:
            return "eval_near", best, best_item
        return None, best, best_item


# ---------------------------------------------------------------------------
# Constraint validation
# ---------------------------------------------------------------------------
DECOR_RE = re.compile(r"[*`#>_\[\]（）()「」“”\"'’‘\s]")
JUDGE_REASON_RE = re.compile(r"[；;，,、／/—–-]{0,4}\s*(?:理由|说明|解释|解析|原因)\s*[:：]")
JUDGE_PREFIX_RE = re.compile(r"(?m)^\s*(?:[一二三四五六七八九十]+、|\d+[.、)]|[-*·])\s*")
MARKER_RE = re.compile(r"(?m)^\s*(?:[一二三四五六七八九十]+、|\d+[.、)]|[-*·])\s*")
MARKER_FULL_RE = re.compile(r"^\s*(?:[一二三四五六七八九十]+、|\d+[.、)]|[-*·])\s*")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
DIGIT_RE = re.compile(r"[0-9]")


def judge_body_len(answer: str) -> int:
    """Replicate the body-length rule of research/bench_judge.py (610 judge)."""
    pre = re.sub(r"\*\*|__|`|#+", "", answer)
    ans_only = JUDGE_REASON_RE.split(pre)[0]
    ans_only = re.sub(r"[（(]\s*共?\s*\d+\s*字\s*[)）]", "", ans_only)
    ans_only = re.sub(r"(?m)^\s*\**(?:结论|答案|答)\**\s*[:：]\s*", "", ans_only)
    body = JUDGE_PREFIX_RE.sub("", ans_only)
    body = DECOR_RE.sub("", body)
    return len(body)


def _nonempty_lines(answer: str) -> list[str]:
    return [x for x in answer.splitlines() if x.strip()]


def _fail(msg: str, failures: list[str]) -> None:
    failures.append(msg)


def _check_json_type(value: Any, spec: dict, path: str, failures: list[str]) -> None:
    typ = spec.get("type")
    if "in" in spec and value not in spec["in"]:
        _fail(f"{path}: value not in allowed list", failures)
    if "equals" in spec and value != spec["equals"]:
        _fail(f"{path}: value != {spec['equals']!r}", failures)
    if typ == "str":
        if not isinstance(value, str):
            _fail(f"{path}: expected str", failures)
        else:
            if "contains" in spec and spec["contains"] not in value:
                _fail(f"{path}: missing {spec['contains']!r}", failures)
            for w in spec.get("contains_all") or []:
                if w not in value:
                    _fail(f"{path}: missing {w!r}", failures)
            if "contains_any" in spec and not any(w in value for w in spec["contains_any"]):
                _fail(f"{path}: missing any of {spec['contains_any']!r}", failures)
            if "in" in spec and value not in spec["in"]:
                _fail(f"{path}: not in allowed set", failures)
            if "not_in" in spec and value in spec["not_in"]:
                _fail(f"{path}: forbidden value {value!r}", failures)
            if "min_len" in spec and len(value) < spec["min_len"]:
                _fail(f"{path}: too short", failures)
            if "max_len" in spec and len(value) > spec["max_len"]:
                _fail(f"{path}: too long", failures)
    elif typ == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            _fail(f"{path}: expected int", failures)
        else:
            lo, hi = spec.get("range", (None, None))
            if lo is not None and value < lo:
                _fail(f"{path}: below range", failures)
            if hi is not None and value > hi:
                _fail(f"{path}: above range", failures)
            if "in" in spec and value not in spec["in"]:
                _fail(f"{path}: not in allowed values", failures)
    elif typ == "bool":
        if not isinstance(value, bool):
            _fail(f"{path}: expected bool", failures)
        elif "equals" in spec and value != spec["equals"]:
            _fail(f"{path}: expected {spec['equals']}", failures)
    elif typ == "null":
        if value is not None:
            _fail(f"{path}: expected null", failures)
    elif typ == "num":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            _fail(f"{path}: expected number", failures)
    elif typ == "object":
        if not isinstance(value, dict):
            _fail(f"{path}: expected object", failures)
            return
        keys = spec.get("keys", {})
        if spec.get("exact_keys", True):
            if set(value.keys()) != set(keys.keys()):
                _fail(f"{path}: keys {sorted(value.keys())} != {sorted(keys.keys())}", failures)
        for k, sub in keys.items():
            if k not in value:
                _fail(f"{path}: missing key {k!r}", failures)
                continue
            _check_json_type(value[k], sub, f"{path}.{k}", failures)
    elif typ == "array":
        if not isinstance(value, list):
            _fail(f"{path}: expected array", failures)
            return
        if "length" in spec and len(value) != spec["length"]:
            _fail(f"{path}: len {len(value)} != {spec['length']}", failures)
        if "min_len" in spec and len(value) < spec["min_len"]:
            _fail(f"{path}: too few items", failures)
        if "max_len" in spec and len(value) > spec["max_len"]:
            _fail(f"{path}: too many items", failures)
        item_spec = spec.get("items")
        if item_spec is not None:
            for i, item in enumerate(value):
                _check_json_type(item, item_spec, f"{path}[{i}]", failures)
        if "in" in spec:
            for item in value:
                if item not in spec["in"]:
                    _fail(f"{path}: item {item!r} not allowed", failures)
    else:
        if value != spec.get("equals"):
            _fail(f"{path}: value mismatch", failures)


def _parse_table(answer: str) -> tuple[list[list[str]], list[str]]:
    lines = [ln.strip() for ln in answer.strip().splitlines() if ln.strip()]
    fails: list[str] = []
    if len(lines) < 3:
        return [], ["table: fewer than 3 lines"]
    rows: list[list[str]] = []
    for ln in lines:
        if not (ln.startswith("|") and ln.endswith("|")):
            fails.append(f"table: line not pipe-delimited: {ln!r}")
            continue
        cells = [c.strip() for c in ln.strip("|").split("|")]
        rows.append(cells)
    return rows, fails


def validate_answer(answer: str, check: dict) -> list[str]:
    """Validate an answer against a declarative constraint dict.

    The checks are intentionally *stricter* than research/bench_judge.py:
    length limits are enforced on raw characters (including numbering
    prefixes, punctuation and newlines), and the 610 judge body length is also
    enforced for len_min.  If a row passes here it passes the evaluator under
    both counting conventions.
    """
    failures: list[str] = []
    if not isinstance(answer, str) or not answer.strip():
        return ["empty answer"]
    ans = answer
    stripped = ans.strip()

    # -- length (chars) -----------------------------------------------------
    if "len_max" in check:
        lim = int(check["len_max"])
        if check.get("per_line"):
            lines = _nonempty_lines(ans)
            if not lines:
                _fail("len_max: no lines", failures)
            for ln in lines:
                if len(ln) > lim:
                    _fail(f"len_max(per_line): {len(ln)} > {lim} ({ln!r})", failures)
            if judge_body_len(ans) > lim * max(1, len(lines)):
                _fail("len_max: judge body exceeds per-line budget", failures)
        else:
            if len(ans) > lim:
                _fail(f"len_max: raw {len(ans)} > {lim}", failures)
            if judge_body_len(ans) > lim:
                _fail(f"len_max: judge {judge_body_len(ans)} > {lim}", failures)
    if "len_min" in check:
        lim = int(check["len_min"])
        ws = len(re.sub(r"\s+", "", ans))
        jb = judge_body_len(ans)
        if ws < lim:
            _fail(f"len_min: non-space {ws} < {lim}", failures)
        if jb < lim:
            _fail(f"len_min: judge {jb} < {lim}", failures)
    if "per_line_len_max" in check:
        lim = int(check["per_line_len_max"])
        for ln in _nonempty_lines(ans):
            if len(ln) > lim:
                _fail(f"per_line_len_max: {len(ln)} > {lim} ({ln!r})", failures)
    if "per_line_len_min" in check:
        lim = int(check["per_line_len_min"])
        for ln in _nonempty_lines(ans):
            it = MARKER_FULL_RE.sub("", ln).strip()
            if len(it) < lim:
                _fail(f"per_line_len_min: {len(it)} < {lim} ({ln!r})", failures)
    if "total_len_max" in check:
        lim = int(check["total_len_max"])
        if len(ans) > lim:
            _fail(f"total_len_max: raw {len(ans)} > {lim}", failures)
        if judge_body_len(ans) > lim:
            _fail(f"total_len_max: judge {judge_body_len(ans)} > {lim}", failures)
    if "len_exact_ws" in check:
        ws = len(re.sub(r"\s+", "", ans))
        if ws != int(check["len_exact_ws"]):
            _fail(f"len_exact_ws: {ws} != {check['len_exact_ws']}", failures)
    if "cjk_exact" in check:
        n = len(CJK_RE.findall(ans))
        if n != int(check["cjk_exact"]):
            _fail(f"cjk_exact: {n} != {check['cjk_exact']}", failures)
        if check.get("only_cjk") and re.sub(r"[\u4e00-\u9fff]", "", ans) != "":
            _fail("only_cjk: non-CJK chars present", failures)
    if "ws_max" in check and len(re.sub(r"\s+", "", ans)) > int(check["ws_max"]):
        _fail("ws_max exceeded", failures)

    # -- line / point counts ------------------------------------------------
    lines = _nonempty_lines(ans)
    if "lines_min" in check and len(lines) < int(check["lines_min"]):
        _fail(f"lines_min: {len(lines)} < {check['lines_min']}", failures)
    if "lines_max" in check and len(lines) > int(check["lines_max"]):
        _fail(f"lines_max: {len(lines)} > {check['lines_max']}", failures)
    if "lines_exact" in check and len(lines) != int(check["lines_exact"]):
        _fail(f"lines_exact: {len(lines)} != {check['lines_exact']}", failures)
    markers = MARKER_RE.findall(ans)
    if "points_min" in check and len(markers) < int(check["points_min"]):
        _fail(f"points_min: {len(markers)} < {check['points_min']}", failures)
    if "marker_style" in check:
        style = check["marker_style"]
        if style == "arabic_dot":
            pat = re.compile(r"^\d+\. .+")
        elif style == "arabic_dot_tight":
            pat = re.compile(r"^\d+\.\S.*")
        elif style == "bullet":
            pat = re.compile(r"^- .+")
        elif style == "chinese":
            pat = re.compile(r"^[一二三四五六七八九十]+、.+")
        else:
            raise ValueError(f"unknown marker_style {style}")
        for ln in lines:
            if not pat.match(ln):
                _fail(f"marker_style {style}: bad line {ln!r}", failures)
    if check.get("plain_lines"):
        for ln in lines:
            if MARKER_FULL_RE.match(ln):
                _fail(f"plain_lines: marker present in {ln!r}", failures)
    if "lines_start" in check:
        need = check["lines_start"]
        if len(lines) != len(need):
            _fail(f"lines_start: {len(lines)} lines, expected {len(need)}", failures)
        else:
            for i, (ln, pre) in enumerate(zip(lines, need)):
                if not ln.startswith(pre):
                    _fail(f"lines_start[{i}]: {ln!r} not starts with {pre!r}", failures)
    if "line_items_allowed" in check:
        allowed = set(check["line_items_allowed"])
        got_items = []
        for ln in lines:
            it = MARKER_FULL_RE.sub("", ln).strip()
            got_items.append(it)
            if it not in allowed:
                _fail(f"line_items_allowed: {it!r} not allowed", failures)
        if check.get("line_items_unique") and len(set(got_items)) != len(got_items):
            _fail("line_items_unique: duplicate", failures)
    if "line_item_regex" in check:
        for ln in lines:
            it = MARKER_FULL_RE.sub("", ln).strip()
            if re.fullmatch(check["line_item_regex"], it) is None:
                _fail(f"line_item_regex: {it!r} !~ {check['line_item_regex']}", failures)
    if "line_ends" in check:
        for ln in lines:
            if not ln.strip().endswith(check["line_ends"]):
                _fail(f"line_ends: {ln!r} does not end with {check['line_ends']!r}", failures)
    if "bullets_exact" in check:
        bullets = [ln for ln in lines if ln.startswith("- ")]
        if len(bullets) != int(check["bullets_exact"]):
            _fail(f"bullets_exact: {len(bullets)} != {check['bullets_exact']}", failures)
        if "bullet_items_allowed" in check:
            allowed = set(check["bullet_items_allowed"])
            for ln in bullets:
                it = ln[2:].strip()
                if it not in allowed:
                    _fail(f"bullet_items_allowed: {it!r} not allowed", failures)
        if "bullet_item_regex" in check:
            for ln in bullets:
                if re.fullmatch(check["bullet_item_regex"], ln[2:].strip()) is None:
                    _fail(f"bullet_item_regex: {ln!r}", failures)
    for txt in check.get("contains_text") or []:
        if txt not in ans:
            _fail(f"contains_text: missing {txt!r}", failures)

    # -- words / chars / punctuation ---------------------------------------
    for w in check.get("not_any") or []:
        if w in ans:
            _fail(f"not_any: found {w!r}", failures)
    for w in check.get("not_regex") or []:
        if re.search(w, ans):
            _fail(f"not_regex: {w!r} matched", failures)
    for w in check.get("forbid_chars") or []:
        if w in ans:
            _fail(f"forbid_chars: found {w!r}", failures)
    if "all" in check:
        for grp in check["all"]:
            if not any(w in ans for w in grp):
                _fail(f"all: none of {grp!r} present", failures)
    if "all_each" in check:
        for w in check["all_each"]:
            if w not in ans:
                _fail(f"all_each: missing {w!r}", failures)
    if "startswith" in check and not stripped.startswith(check["startswith"]):
        _fail(f"startswith: {stripped[:20]!r} != {check['startswith']!r}", failures)
    if "endswith" in check and not stripped.endswith(check["endswith"]):
        _fail(f"endswith: {stripped[-20:]!r} != {check['endswith']!r}", failures)
    if "regex" in check and re.fullmatch(check["regex"], ans) is None:
        _fail(f"regex: {ans!r} !~ {check['regex']}", failures)
    if check.get("has_cjk") and not CJK_RE.search(ans):
        _fail("has_cjk: no CJK", failures)
    if check.get("no_cjk") and CJK_RE.search(ans):
        _fail("no_cjk: CJK present", failures)
    if check.get("ascii_only") and any(ord(c) > 127 for c in ans):
        _fail("ascii_only: non-ASCII present", failures)
    if check.get("no_digits") and DIGIT_RE.search(ans):
        _fail("no_digits: digit present", failures)
    if check.get("upper_only"):
        if not re.search(r"[A-Za-z]", ans) or re.search(r"[a-z]", ans):
            _fail("upper_only: lowercase or no letters", failures)
    if check.get("lower_only"):
        if not re.search(r"[A-Za-z]", ans) or re.search(r"[A-Z]", ans):
            _fail("lower_only: uppercase or no letters", failures)
    if "words_max" in check:
        n = len(ans.split())
        if n > int(check["words_max"]):
            _fail(f"words_max: {n} > {check['words_max']}", failures)
    if "words_min" in check:
        n = len(ans.split())
        if n < int(check["words_min"]):
            _fail(f"words_min: {n} < {check['words_min']}", failures)
    if "forbid_letters" in check:
        for ch in check["forbid_letters"]:
            if ch.lower() in ans.lower():
                _fail(f"forbid_letters: {ch!r} present", failures)
    if "whole_word" in check:
        w = check["whole_word"]
        if not re.search(rf"(?<![A-Za-z]){re.escape(w)}(?![A-Za-z])", ans):
            _fail(f"whole_word: {w!r} missing", failures)
    if "sentences_exact" in check:
        n = int(check["sentences_exact"])
        end = check.get("sentence_end", "。")
        if ans.count(end) != n:
            _fail(f"sentences_exact: {ans.count(end)} != {n}", failures)
        if not ans.strip().endswith(end):
            _fail("sentences_exact: does not end with sentence end", failures)
        for bad in check.get("sentence_forbid") or []:
            if bad in ans:
                _fail(f"sentences_exact: forbidden {bad!r}", failures)
    if "paragraphs_exact" in check:
        n = int(check["paragraphs_exact"])
        paras = [p for p in re.split(r"\n\s*\n", ans.strip()) if p.strip()]
        if len(paras) != n:
            _fail(f"paragraphs_exact: {len(paras)} != {n}", failures)
        if check.get("para_no_list"):
            for p in paras:
                for ln in _nonempty_lines(p):
                    if MARKER_FULL_RE.match(ln):
                        _fail(f"para_no_list: marked line {ln!r}", failures)
    if "items_exact" in check:
        sep = check.get("sep", "、")
        items = [x.strip() for x in ans.strip().split(sep)]
        if any(not x for x in items):
            _fail("items_exact: empty item", failures)
        if len(items) != int(check["items_exact"]):
            _fail(f"items_exact: {len(items)} != {check['items_exact']}", failures)
        if check.get("unique_items") and len(set(items)) != len(items):
            _fail("items_exact: duplicate items", failures)
        allowed = check.get("allowed_items")
        if allowed is not None:
            allowed_set = set(allowed)
            for it in items:
                if it not in allowed_set:
                    _fail(f"items_exact: {it!r} not in allowed", failures)
        if "ordered_items" in check:
            if items != list(check["ordered_items"]):
                _fail(f"items_exact: order/content mismatch {items!r}", failures)
        for it in items:
            if "item_len_max" in check and len(it) > int(check["item_len_max"]):
                _fail(f"item_len_max: {it!r} > {check['item_len_max']}", failures)
    if "items" in check and ans != check["items"]:
        _fail("items: exact mismatch", failures)
    if "differs_from" in check and stripped == str(check["differs_from"]).strip():
        _fail("differs_from: unchanged", failures)

    # -- JSON ---------------------------------------------------------------
    if "json_schema" in check:
        try:
            obj = json.loads(ans)
        except Exception as exc:
            _fail(f"json: parse error {exc}", failures)
        else:
            if check.get("json_no_space") and " " in ans:
                _fail("json_no_space: space present", failures)
            if check.get("json_compact") and ans != json.dumps(obj, ensure_ascii=False, separators=(",", ":")):
                _fail("json_compact: not compact serialisation", failures)
            _check_json_type(obj, check["json_schema"], "$", failures)
            if "json_days" in check:
                plan_key = check.get("json_plan_key", "plan")
                plan = obj.get(plan_key) if isinstance(obj, dict) else None
                got = [o.get("day") for o in plan] if isinstance(plan, list) and all(isinstance(o, dict) for o in plan) else None
                if got != list(check["json_days"]):
                    _fail(f"json_days: {got!r} != {check['json_days']!r}", failures)
    if "json_equal" in check:
        try:
            obj = json.loads(ans)
        except Exception as exc:
            _fail(f"json_equal: parse error {exc}", failures)
        else:
            if obj != check["json_equal"]:
                _fail(f"json_equal: {obj!r} != {check['json_equal']!r}", failures)

    # -- Markdown / tables ---------------------------------------------------
    if "heading" in check:
        level, text = check["heading"]
        first = lines[0] if lines else ""
        if first != "#" * int(level) + " " + text:
            _fail(f"heading: {first!r} != {'#' * int(level)} {text}", failures)
    for w in check.get("bold_words") or []:
        if f"**{w}**" not in ans:
            _fail(f"bold: {w!r} not bold", failures)
    if "table" in check:
        tspec = check["table"]
        rows, tf = _parse_table(ans)
        failures.extend(tf)
        if rows:
            header = [str(x) for x in tspec["header"]]
            if rows[0] != header:
                _fail(f"table: header {rows[0]!r} != {header!r}", failures)
            if len(rows) < 2 or not all(re.fullmatch(r":?-{3,}:?", c) for c in rows[1]):
                _fail("table: missing/invalid separator row", failures)
            data = rows[2:]
            if "n_rows" in tspec and len(data) != int(tspec["n_rows"]):
                _fail(f"table: {len(data)} rows != {tspec['n_rows']}", failures)
            for r in data:
                if len(r) != len(header):
                    _fail(f"table: row width {len(r)} != {len(header)}", failures)
            if "allowed" in tspec:
                allowed = {tuple(x) for x in tspec["allowed"]}
                for r in data:
                    if tuple(r) not in allowed:
                        _fail(f"table: row {r!r} not allowed", failures)
                if len({tuple(r) for r in data}) != len(data):
                    _fail("table: duplicate rows", failures)
            if "exact_rows" in tspec:
                want = [list(x) for x in tspec["exact_rows"]]
                if data != want:
                    _fail(f"table: rows {data!r} != {want!r}", failures)
            if "data_in_order" in tspec:
                if data != [list(x) for x in tspec["data_in_order"]]:
                    _fail("table: rows not in prompt order", failures)
    if "code_block_lang" in check:
        m = re.fullmatch(r"```([A-Za-z0-9_+-]*)\n(.*?)\n```", ans, flags=re.S)
        if not m or m.group(1) != check["code_block_lang"]:
            _fail("code_block: bad fence/lang", failures)
        elif "code_body" in check and m.group(2) != check["code_body"]:
            _fail("code_block: body mismatch", failures)
    if "quote_block" in check:
        want = check["quote_block"]
        if not ans.startswith("> ") or ans[2:] != want:
            _fail("quote_block: mismatch", failures)
    return failures


# ---------------------------------------------------------------------------
# Data banks (fresh entities; eval-item entities are deliberately avoided)
# ---------------------------------------------------------------------------
NAMES = [
    "周宁", "林溪", "沈悦", "高远", "许诺", "唐果", "何川", "苏禾", "程野", "白露",
    "顾言", "江岚", "秦朗", "叶青", "宋晚", "方舟", "温言", "陆遥", "许知", "安然",
]
CITIES = [
    "杭州", "成都", "西安", "南京", "长沙", "济南", "昆明", "福州", "合肥", "郑州",
    "沈阳", "广州", "武汉", "哈尔滨", "青岛", "厦门", "苏州", "宁波", "无锡", "大连",
    "贵阳", "兰州", "太原", "石家庄", "南昌", "南宁", "海口", "银川",
]
CITY_PROVINCE = [
    ("杭州", "浙江"), ("成都", "四川"), ("西安", "陕西"), ("南京", "江苏"), ("长沙", "湖南"),
    ("济南", "山东"), ("昆明", "云南"), ("福州", "福建"), ("合肥", "安徽"), ("郑州", "河南"),
    ("沈阳", "辽宁"), ("广州", "广东"), ("武汉", "湖北"), ("哈尔滨", "黑龙江"), ("青岛", "山东"),
    ("厦门", "福建"), ("苏州", "江苏"), ("宁波", "浙江"), ("大连", "辽宁"), ("贵阳", "贵州"),
    ("兰州", "甘肃"), ("太原", "山西"), ("石家庄", "河北"), ("南昌", "江西"), ("南宁", "广西"),
    ("海口", "海南"), ("银川", "宁夏"),
]
COUNTRY_CAPITAL = [
    ("中国", "北京"), ("日本", "东京"), ("法国", "巴黎"), ("英国", "伦敦"), ("德国", "柏林"),
    ("意大利", "罗马"), ("加拿大", "渥太华"), ("澳大利亚", "堪培拉"), ("巴西", "巴西利亚"),
    ("埃及", "开罗"), ("西班牙", "马德里"), ("俄罗斯", "莫斯科"), ("印度", "新德里"),
    ("韩国", "首尔"), ("泰国", "曼谷"), ("希腊", "雅典"),
]
ANIMAL_CLASS = [
    ("鲸", "哺乳动物"), ("蝙蝠", "哺乳动物"), ("企鹅", "鸟类"), ("乌龟", "爬行动物"),
    ("青蛙", "两栖动物"), ("鲨鱼", "鱼类"), ("蜜蜂", "昆虫"), ("蜘蛛", "节肢动物"),
    ("熊猫", "哺乳动物"), ("蛇", "爬行动物"), ("海豚", "哺乳动物"), ("鳄鱼", "爬行动物"),
]
FRUIT_COLOR = [
    ("苹果", "红色"), ("香蕉", "黄色"), ("橙子", "橙色"), ("葡萄", "紫色"), ("西瓜", "绿色"),
    ("草莓", "红色"), ("桃子", "粉红色"), ("梨", "黄色"), ("柠檬", "黄色"), ("芒果", "黄色"),
    ("樱桃", "红色"), ("猕猴桃", "绿色"),
]
COLOR_EN_ZH = [
    ("red", "红色"), ("blue", "蓝色"), ("green", "绿色"), ("yellow", "黄色"), ("black", "黑色"),
    ("white", "白色"), ("purple", "紫色"), ("orange", "橙色"), ("pink", "粉色"), ("gray", "灰色"),
    ("brown", "棕色"), ("cyan", "青色"),
]
WORD_POS = [
    ("apple", "名词", "苹果"), ("run", "动词", "跑"), ("happy", "形容词", "高兴的"),
    ("quickly", "副词", "快速地"), ("under", "介词", "在……下面"), ("and", "连词", "和"),
    ("she", "代词", "她"), ("the", "冠词", "这或那"), ("beautiful", "形容词", "美丽的"),
    ("write", "动词", "写"), ("carefully", "副词", "仔细地"), ("book", "名词", "书"),
    ("difficult", "形容词", "困难的"), ("listen", "动词", "听"), ("before", "介词", "在……之前"),
    ("we", "代词", "我们"),
]
TOOL_USE = [
    ("螺丝刀", "拧紧或松开螺丝"), ("剪刀", "裁剪纸张或布料"), ("温度计", "测量温度"),
    ("订书机", "装订纸张"), ("量角器", "测量角度"), ("指南针", "辨别方向"),
    ("显微镜", "观察微小物体"), ("望远镜", "观察远处物体"), ("扳手", "拧紧或松开螺母"),
    ("计算器", "进行数值计算"), ("雨伞", "遮挡雨水"), ("手电筒", "照明"),
]
SPORT_BENEFIT = [
    ("游泳", "锻炼心肺"), ("慢跑", "增强耐力"), ("瑜伽", "提高柔韧性"), ("跳绳", "锻炼协调性"),
    ("骑行", "锻炼腿部力量"), ("太极拳", "改善平衡"), ("篮球", "锻炼协作能力"),
    ("俯卧撑", "增强上肢力量"), ("羽毛球", "提高反应速度"), ("平板支撑", "锻炼核心力量"),
]
FESTIVAL_DATE = [
    ("春节", "农历正月初一"), ("元宵节", "农历正月十五"), ("端午节", "农历五月初五"),
    ("中秋节", "农历八月十五"), ("重阳节", "农历九月初九"), ("清明节", "公历4月5日前后"),
    ("七夕节", "农历七月初七"), ("腊八节", "农历腊月初八"),
]
SOLAR_TERM = [
    ("立春", "2月初"), ("雨水", "2月中下旬"), ("惊蛰", "3月初"), ("春分", "3月下旬"),
    ("立夏", "5月初"), ("夏至", "6月下旬"), ("立秋", "8月初"), ("秋分", "9月下旬"),
    ("立冬", "11月初"), ("冬至", "12月下旬"),
]
BOOK_AUTHOR = [
    ("《西游记》", "吴承恩"), ("《水浒传》", "施耐庵"), ("《三国演义》", "罗贯中"),
    ("《红楼梦》", "曹雪芹"), ("《骆驼祥子》", "老舍"), ("《朝花夕拾》", "鲁迅"),
    ("《家》", "巴金"), ("《围城》", "钱锺书"), ("《平凡的世界》", "路遥"), ("《活着》", "余华"),
]
UNIT_CONV = [
    ("1 千米", "1000 米"), ("1 米", "100 厘米"), ("1 小时", "60 分钟"), ("1 分钟", "60 秒"),
    ("1 千克", "1000 克"), ("1 吨", "1000 千克"), ("1 升", "1000 毫升"), ("1 天", "24 小时"),
    ("1 年", "12 个月"), ("1 周", "7 天"),
]
JOB_DUTY = [
    ("医生", "诊断和治疗疾病"), ("教师", "教授知识培养学生"), ("消防员", "灭火和应急救援"),
    ("警察", "维护治安和执法"), ("厨师", "烹饪菜肴"), ("程序员", "编写和维护软件"),
    ("记者", "采访和报道新闻"), ("快递员", "配送包裹"), ("护士", "护理和照顾病人"),
    ("会计", "核算和监督财务"),
]

# label, unit, items
CATEGORIES: list[tuple[str, str, list[str]]] = [
    ("水果", "种", ["苹果", "香蕉", "橙子", "葡萄", "西瓜", "草莓", "桃子", "梨", "芒果", "樱桃",
                    "柠檬", "菠萝", "柚子", "猕猴桃", "火龙果", "荔枝", "龙眼", "石榴", "李子", "哈密瓜"]),
    ("蔬菜", "种", ["白菜", "菠菜", "黄瓜", "番茄", "茄子", "胡萝卜", "土豆", "青椒", "西兰花", "芹菜",
                    "冬瓜", "南瓜", "豆角", "生菜", "蘑菇", "洋葱"]),
    ("动物", "种", ["熊猫", "老虎", "大象", "长颈鹿", "狮子", "猴子", "兔子", "企鹅", "海豚", "鲸",
                    "松鼠", "鹿", "狐狸", "狼", "斑马", "考拉"]),
    ("颜色", "种", ["红色", "蓝色", "绿色", "黄色", "紫色", "橙色", "粉色", "白色", "黑色", "灰色",
                    "棕色", "青色"]),
    ("城市", "个", ["杭州", "成都", "西安", "南京", "长沙", "济南", "昆明", "福州", "合肥", "郑州",
                    "沈阳", "广州", "武汉", "哈尔滨", "青岛", "厦门", "苏州", "宁波", "无锡", "大连"]),
    ("乐器", "种", ["钢琴", "小提琴", "吉他", "二胡", "古筝", "笛子", "琵琶", "鼓", "长笛", "大提琴",
                    "唢呐", "尤克里里"]),
    ("运动", "种", ["游泳", "跑步", "篮球", "足球", "羽毛球", "乒乓球", "网球", "排球", "跳绳", "骑行",
                    "登山", "瑜伽", "滑板", "击剑"]),
    ("职业", "种", ["医生", "教师", "护士", "工程师", "厨师", "消防员", "警察", "律师", "记者", "司机",
                    "农民", "程序员", "设计师", "会计", "快递员"]),
    ("学科", "门", ["语文", "数学", "英语", "物理", "化学", "生物", "历史", "地理", "政治", "体育",
                    "美术", "音乐", "信息技术"]),
    ("家用电器", "种", ["冰箱", "洗衣机", "空调", "电视", "微波炉", "电饭煲", "吸尘器", "电风扇",
                        "热水器", "烤箱", "洗碗机", "加湿器"]),
    ("文具", "种", ["铅笔", "圆珠笔", "橡皮", "尺子", "笔记本", "剪刀", "胶水", "订书机", "书包",
                    "文具盒", "卷笔刀", "荧光笔"]),
    ("衣物", "种", ["衬衫", "裤子", "外套", "连衣裙", "毛衣", "袜子", "手套", "围巾", "帽子",
                    "运动鞋", "风衣", "牛仔裤"]),
    ("天气", "种", ["晴天", "多云", "小雨", "大雨", "雷阵雨", "小雪", "大雪", "大风", "雾", "冰雹"]),
    ("家具", "种", ["桌子", "椅子", "沙发", "床", "书架", "衣柜", "茶几", "餐桌", "鞋柜", "书桌",
                    "镜子", "地毯"]),
    ("自然景观", "种", ["高山", "河流", "湖泊", "森林", "草原", "沙漠", "瀑布", "海洋", "冰川",
                        "峡谷", "湿地", "火山"]),
    ("科技名词", "个", ["人工智能", "云计算", "大数据", "物联网", "区块链", "5G", "虚拟现实",
                        "量子计算", "机器人", "自动驾驶"]),
    ("环保行为", "种", ["自带购物袋", "乘坐公交", "旧物回收", "光盘行动", "双面打印", "随手关灯",
                        "绿色出行", "少用吸管", "自带水杯", "重复使用", "垃圾分类", "节约用纸"]),
    ("健康习惯", "个", ["早睡", "多喝水", "均衡饮食", "坚持运动", "勤洗手", "多通风", "少熬夜",
                        "按时吃饭", "保持好心情", "控制屏幕时间", "细嚼慢咽", "定期体检"]),
    ("安全常识", "条", ["系安全带", "戴头盔", "不闯红灯", "走人行道", "远离危险水域", "湿手不碰插座",
                        "燃气用完关阀", "陌生链接不点", "出门检查门窗", "记住紧急电话",
                        "骑车检查刹车", "不超负荷用电"]),
    ("学习习惯", "个", ["先预习", "做笔记", "及时复习", "整理错题", "限时练习", "定期总结", "主动提问",
                        "朗读背诵", "制定计划", "小组讨论", "专注听讲", "独立完成作业"]),
    ("工作习惯", "个", ["列待办", "排优先级", "设截止时间", "及时沟通", "写会议纪要", "定期复盘",
                        "学会授权", "留专注时段", "文件归档", "检查清单", "提前准备", "当天清理"]),
    ("花名", "种", ["玫瑰", "牡丹", "荷花", "菊花", "兰花", "梅花", "桂花", "茉莉", "百合",
                    "向日葵", "郁金香", "康乃馨"]),
    ("饮品", "种", ["豆浆", "牛奶", "绿茶", "红茶", "咖啡", "果汁", "蜂蜜水", "柠檬水", "酸奶",
                    "酸梅汤", "椰子水", "米汤"]),
]

# table schemas: label for the prompt, header row, rows
TABLE_SCHEMAS = [
    {"label": "颜色", "headers": ["英文", "中文名"], "rows": [[e, z] for e, z in COLOR_EN_ZH],
     "prompt": "列出{n}种颜色，同时给出英文名和中文名"},
    {"label": "国家", "headers": ["国家", "首都"], "rows": [[a, b] for a, b in COUNTRY_CAPITAL],
     "prompt": "列出{n}个国家及其首都"},
    {"label": "城市", "headers": ["城市", "所属省份"], "rows": [[a, b] for a, b in CITY_PROVINCE],
     "prompt": "列出{n}个城市及其所属省份"},
    {"label": "动物", "headers": ["动物", "类别"], "rows": [[a, b] for a, b in ANIMAL_CLASS],
     "prompt": "列出{n}种动物及其类别"},
    {"label": "水果", "headers": ["水果", "常见颜色"], "rows": [[a, b] for a, b in FRUIT_COLOR],
     "prompt": "列出{n}种水果及其常见颜色"},
    {"label": "英语单词", "headers": ["单词", "词性", "中文"], "rows": [[a, b, c] for a, b, c in WORD_POS],
     "prompt": "列出{n}个英语单词并给出词性和中文意思"},
    {"label": "工具", "headers": ["工具", "主要用途"], "rows": [[a, b] for a, b in TOOL_USE],
     "prompt": "列出{n}种工具及其主要用途"},
    {"label": "运动", "headers": ["运动", "主要益处"], "rows": [[a, b] for a, b in SPORT_BENEFIT],
     "prompt": "列出{n}种运动及其主要益处"},
    {"label": "节日", "headers": ["节日", "日期"], "rows": [[a, b] for a, b in FESTIVAL_DATE],
     "prompt": "列出{n}个传统节日及其日期"},
    {"label": "节气", "headers": ["节气", "大致时间"], "rows": [[a, b] for a, b in SOLAR_TERM],
     "prompt": "列出{n}个节气及其大致时间"},
    {"label": "书名", "headers": ["书名", "作者"], "rows": [[a, b] for a, b in BOOK_AUTHOR],
     "prompt": "列出{n}部中国文学作品及其作者"},
    {"label": "单位换算", "headers": ["单位", "换算"], "rows": [[a, b] for a, b in UNIT_CONV],
     "prompt": "列出{n}组单位换算关系"},
    {"label": "职业", "headers": ["职业", "主要工作"], "rows": [[a, b] for a, b in JOB_DUTY],
     "prompt": "列出{n}种职业及其主要工作"},
    {"label": "购物明细", "headers": ["物品", "单价", "数量", "小计"],
     "rows": [["笔记本", "12", "3", "36"], ["水杯", "35", "2", "70"], ["台灯", "89", "1", "89"],
              ["书包", "129", "2", "258"], ["雨伞", "28", "3", "84"], ["围巾", "59", "2", "118"],
              ["保温杯", "69", "1", "69"], ["铅笔盒", "25", "4", "100"], ["文件夹", "9", "5", "45"],
              ["台历", "18", "3", "54"]],
     "prompt": "列出{n}组购物明细，包含物品、单价、数量和正确的小计（小计=单价×数量）"},
]

# topic -> short benefit phrases (4-5 chars, enough for numbered lines under
# the strictest raw-line limits)
BENEFIT_BANK: dict[str, list[str]] = {
    "午睡": ["恢复精力", "提高效率", "缓解疲劳", "改善心情", "保护心脏", "增强记忆"],
    "散步": ["放松心情", "促进消化", "活动筋骨", "改善睡眠", "缓解压力", "增强体质"],
    "喝茶": ["提神醒脑", "补充水分", "放松心情", "促进消化", "清新口气", "帮助代谢"],
    "阅读": ["增长知识", "开阔眼界", "提升表达", "培养专注", "丰富想象", "锻炼思维"],
    "背单词": ["积累词汇", "提升阅读", "锻炼记忆", "增强语感", "方便交流", "打好基础"],
    "复盘": ["发现问题", "总结经验", "改进方法", "明确目标", "提升效率", "避免重复"],
    "冥想": ["放松身心", "缓解压力", "提高专注", "改善睡眠", "稳定情绪", "觉察当下"],
    "拉伸": ["放松肌肉", "提高柔韧", "缓解酸痛", "改善体态", "促进循环", "减少受伤"],
    "喝温水": ["补充水分", "促进代谢", "缓解口干", "温暖肠胃", "帮助消化", "改善循环"],
    "写日记": ["记录生活", "整理思绪", "提升表达", "留住回忆", "反思成长", "释放情绪"],
    "早睡": ["恢复精力", "改善记忆", "稳定情绪", "保护皮肤", "增强免疫", "减轻疲劳"],
    "少熬夜": ["减少疲劳", "稳定情绪", "保护皮肤", "提高免疫", "改善记忆", "保护视力"],
    "存钱": ["应对突发", "实现目标", "减少焦虑", "养成习惯", "增加底气", "学会规划"],
    "记账": ["看清收支", "控制消费", "发现浪费", "便于规划", "培养自律", "减少冲动"],
    "整理房间": ["节省时间", "心情舒畅", "减少杂乱", "方便找物", "改善环境", "提升专注"],
    "做计划": ["明确目标", "安排时间", "减少遗漏", "提高效率", "便于检查", "减轻焦虑"],
    "关闭推送": ["减少打扰", "提高专注", "节省时间", "缓解焦虑", "保护视力", "改善睡眠"],
    "自己做饭": ["控制油盐", "干净卫生", "节省开支", "营养均衡", "提升厨艺", "吃得放心"],
    "骑自行车": ["锻炼身体", "低碳环保", "节省开支", "缓解拥堵", "放松心情", "增强耐力"],
    "垃圾分类": ["减少污染", "节约资源", "便于回收", "保护环境", "改善卫生", "培养习惯"],
    "光盘行动": ["节约粮食", "减少浪费", "保护资源", "养成习惯", "尊重劳动", "减轻负担"],
    "旧物回收": ["节约资源", "减少垃圾", "保护环境", "腾出空间", "帮助他人", "变废为宝"],
    "随手关灯": ["节约用电", "减少浪费", "保护环境", "延长寿命", "节省开支", "培养习惯"],
    "绿色出行": ["减少排放", "缓解拥堵", "锻炼身体", "节省开支", "改善空气", "低碳生活"],
    "勤洗手": ["减少细菌", "预防疾病", "保持卫生", "保护健康", "养成习惯", "安心放心"],
    "多通风": ["清新空气", "减少异味", "降低湿度", "预防感冒", "改善睡眠", "精神更好"],
    "晒太阳": ["促进钙吸收", "改善心情", "增强免疫", "调节作息", "温暖身体", "保护骨骼"],
    "深呼吸": ["放松身心", "缓解紧张", "增加供氧", "提高专注", "稳定情绪", "改善循环"],
    "练字": ["静心专注", "提升美感", "改善字迹", "培养耐心", "传承文化", "锻炼手眼"],
    "画画": ["放松心情", "培养想象", "提升审美", "记录生活", "锻炼观察", "表达自己"],
    "听音乐": ["放松心情", "缓解压力", "改善情绪", "提高专注", "帮助入睡", "愉悦身心"],
    "养绿植": ["美化环境", "净化空气", "缓解压力", "培养耐心", "增添生机", "调节湿度"],
    "志愿服务": ["帮助他人", "结交朋友", "提升能力", "收获快乐", "回馈社会", "丰富经历"],
    "团队合作": ["提高效率", "互相学习", "分担压力", "减少失误", "增强信任", "集思广益"],
    "主动沟通": ["减少误会", "提高效率", "增进信任", "拉近距离", "化解矛盾", "推动合作"],
    "控制情绪": ["减少冲突", "理性判断", "改善关系", "保持冷静", "保护健康", "赢得尊重"],
    "保持好奇": ["主动学习", "发现乐趣", "拓宽视野", "激发创造", "丰富生活", "持续进步"],
    "提前准备": ["减少慌乱", "提高效率", "增加把握", "避免遗漏", "稳定心态", "从容应对"],
    "列清单": ["减少遗漏", "理清思路", "提高效率", "方便检查", "减轻压力", "明确重点"],
    "定期体检": ["早发现问题", "了解身体", "及时干预", "预防疾病", "安心生活", "建立档案"],
    "按时吃饭": ["保护肠胃", "稳定血糖", "补充能量", "提高效率", "改善心情", "养成规律"],
    "细嚼慢咽": ["帮助消化", "控制食量", "品味食物", "避免呛咳", "稳定血糖", "保护牙齿"],
    "规律作息": ["恢复精力", "提高免疫", "稳定情绪", "改善记忆", "保护皮肤", "减少疲劳"],
    "适度运动": ["增强体质", "控制体重", "改善心情", "提高免疫", "促进循环", "改善睡眠"],
    "学新技能": ["增长本领", "锻炼大脑", "拓宽选择", "增强自信", "丰富生活", "提升效率"],
    "写总结": ["梳理思路", "积累经验", "发现不足", "明确方向", "提升表达", "便于回顾"],
    "陪伴家人": ["增进感情", "缓解压力", "留下回忆", "互相支持", "感受温暖", "稳定情绪"],
    "帮助别人": ["传递善意", "收获快乐", "结交朋友", "提升能力", "温暖社会", "增强信任"],
    "节约粮食": ["珍惜资源", "减少浪费", "尊重劳动", "保护环境", "养成习惯", "节省开支"],
    "爱护公物": ["方便他人", "减少维修", "保护环境", "养成习惯", "延长寿命", "提升素质"],
    "遵守规则": ["保障安全", "维护秩序", "减少冲突", "赢得信任", "保护自己", "方便他人"],
}

# goal/topic -> short action tips (3-6 chars)
ADVICE_BANK: dict[str, list[str]] = {
    "提高专注力": ["关闭通知", "清理桌面", "一次一事", "划分时段", "提前定目标", "减少切换"],
    "提高学习效率": ["先预习", "做笔记", "及时复习", "整理错题", "限时练习", "定期总结"],
    "改善睡眠": ["固定作息", "睡前放松", "少喝咖啡", "调暗灯光", "放下手机", "白天运动"],
    "缓解压力": ["深呼吸", "适当运动", "找人倾诉", "写写日记", "留点空闲", "规律作息"],
    "坚持运动": ["选好项目", "从少量开始", "固定时间", "找个同伴", "记录进度", "适当奖励"],
    "健康饮食": ["多吃蔬果", "少油少盐", "按时吃饭", "控制甜食", "细嚼慢咽", "多喝温水"],
    "节约时间": ["先列清单", "分清轻重", "集中处理", "减少闲聊", "关掉推送", "及时复盘"],
    "减少刷视频": ["设个闹钟", "关闭推送", "起身活动", "换成阅读", "约朋友出门", "记录用时"],
    "管理零花钱": ["每月预算", "记好账目", "区分需要", "延迟购买", "先存后花", "少点外卖"],
    "做好时间管理": ["列出待办", "标好优先级", "大任务拆分", "先做要紧事", "留出缓冲", "睡前复盘"],
    "准备面试": ["了解公司", "熟悉岗位", "整理经历", "模拟问答", "备好材料", "提前到场"],
    "写好周报": ["列好提纲", "突出结果", "用数据说话", "写清问题", "附带计划", "简洁明了"],
    "整理电脑文件": ["建好文件夹", "按主题分类", "命名要清楚", "定期清理", "及时备份", "删掉重复"],
    "做好旅行计划": ["定好预算", "规划路线", "查好天气", "提前订票", "备好证件", "留有余地"],
    "预防感冒": ["勤洗手", "多通风", "注意保暖", "保证睡眠", "均衡饮食", "适当锻炼"],
    "保护视力": ["控制时长", "多远眺", "调好亮度", "保持距离", "多去户外", "定期检查"],
    "安全用电": ["湿手不碰", "人走断电", "不用劣质插座", "定期检查", "不超负荷", "及时报修"],
    "安全骑行": ["戴好头盔", "不闯红灯", "靠右行驶", "转弯示意", "控制车速", "检查刹车"],
    "减少塑料使用": ["自带购物袋", "少用吸管", "自带水杯", "拒绝过度包装", "重复使用", "选环保材质"],
    "文明养宠": ["遛狗牵绳", "清理粪便", "定期免疫", "办证登记", "避免扰民", "备好饮水"],
    "邻里相处": ["主动问好", "控制音量", "互相体谅", "公共区域整洁", "及时沟通", "互相帮忙"],
    "团队协作": ["明确分工", "及时沟通", "互相配合", "共享信息", "尊重意见", "共同复盘"],
    "克服拖延": ["先做五分钟", "拆分任务", "设定截止", "先易后难", "减少干扰", "完成后奖励"],
    "练习普通话": ["多听多读", "大声朗读", "录音回听", "放慢语速", "注意声调", "每天坚持"],
    "培养阅读习惯": ["固定时段", "从薄书开始", "做点批注", "减少干扰", "找人交流", "做好记录"],
    "学会倾听": ["看着对方", "先不打断", "适当回应", "复述要点", "少下判断", "留意情绪"],
    "做好家务": ["随手整理", "每天一小扫", "物归原处", "先难后易", "定期大扫除", "家人分工"],
    "坚持记账": ["当天记录", "分类标记", "每周汇总", "每月复盘", "对比预算", "找出大项"],
    "学会拒绝": ["先说难处", "态度温和", "给出理由", "提供替代", "明确底线", "不必愧疚"],
    "提升表达能力": ["多读多写", "先说重点", "讲清逻辑", "举出例子", "控制语速", "及时复盘"],
    "适应新环境": ["主动打招呼", "了解规则", "找到同伴", "多问多学", "保持开放", "给自己时间"],
    "减少无效会议": ["明确议题", "控制时长", "提前发材料", "只请相关人", "形成结论", "会后跟进"],
    "做好笔记": ["记关键词", "分块记录", "标出重点", "留下疑问", "及时整理", "定期回看"],
    "练习写作": ["先写提纲", "每天写一点", "多读范文", "收集素材", "写完再改", "请人点评"],
    "放松眼睛": ["闭眼休息", "看看远处", "热敷双眼", "眨眨眼睛", "多去户外", "控制时长"],
    "保持好心情": ["规律作息", "适度运动", "找人聊天", "听听音乐", "晒晒太阳", "记录好事"],
    "做饭新手": ["先备好料", "按步骤做", "控制火候", "少放盐糖", "注意卫生", "慢慢练习"],
}

# phrases used to describe scenes (for "用 N 个词形容 X")
DESCRIBE_BANK: dict[str, list[str]] = {
    "清晨": ["安静", "清新", "微凉", "明亮", "宁静", "朝气"],
    "夜晚": ["静谧", "深邃", "凉爽", "安静", "朦胧", "安宁"],
    "雨天": ["潮湿", "清凉", "阴沉", "安静", "朦胧", "清新"],
    "雪天": ["洁白", "寒冷", "安静", "明亮", "纯净", "寂静"],
    "海边": ["开阔", "蔚蓝", "潮湿", "喧闹", "浪漫", "清新"],
    "山顶": ["开阔", "险峻", "寒冷", "壮观", "宁静", "高远"],
    "图书馆": ["安静", "整洁", "明亮", "有序", "专注", "宽敞"],
    "操场": ["热闹", "开阔", "喧闹", "充满活力", "整洁", "明亮"],
    "厨房": ["温暖", "忙碌", "整洁", "热闹", "明亮", "家常"],
    "公园": ["休闲", "绿意", "热闹", "开阔", "宁静", "清新"],
    "校园": ["青春", "整洁", "安静", "忙碌", "明亮", "朝气"],
    "老街": ["古朴", "热闹", "安静", "怀旧", "狭窄", "温暖"],
    "菜市场": ["热闹", "嘈杂", "新鲜", "拥挤", "烟火气", "忙碌"],
    "火车站": ["繁忙", "嘈杂", "拥挤", "匆忙", "明亮", "喧闹"],
    "冬天": ["寒冷", "干燥", "安静", "洁白", "漫长", "寂静"],
    "傍晚": ["柔和", "安静", "温暖", "朦胧", "悠闲", "宁静"],
    "森林": ["幽静", "茂密", "清新", "潮湿", "葱郁", "神秘"],
    "草原": ["辽阔", "碧绿", "开阔", "宁静", "壮美", "清新"],
    "湖边": ["平静", "清澈", "开阔", "宁静", "凉爽", "秀丽"],
    "城市": ["繁华", "现代", "热闹", "明亮", "拥挤", "便捷"],
}
# 610 uses "用四个词描述夏天" and "写两句关于读书的短句"; remove eval-topic keys.
DESCRIBE_BANK.pop("夏天", None)

# synonym / antonym banks: word -> list (first 3-4 are synonyms / antonyms)
SYN_BANK: dict[str, list[str]] = {
    "高兴": ["开心", "快乐", "愉快", "欢喜"],
    "美丽": ["漂亮", "好看", "秀丽", "俊美"],
    "安静": ["宁静", "寂静", "平静", "安宁"],
    "迅速": ["快速", "飞快", "快捷", "急速"],
    "聪明": ["机灵", "聪慧", "伶俐", "机智"],
    "认真": ["仔细", "专注", "用心", "踏实"],
    "寒冷": ["冰冷", "严寒", "酷寒", "清冷"],
    "炎热": ["酷热", "闷热", "火热", "燥热"],
    "喜欢": ["喜爱", "爱好", "钟爱", "偏爱"],
    "帮助": ["协助", "帮忙", "扶助", "援助"],
    "观察": ["察看", "观测", "细看", "端详"],
    "保护": ["爱护", "守卫", "呵护", "保卫"],
    "节约": ["节省", "节俭", "省用", "爱惜"],
    "开始": ["起初", "开端", "启动", "着手"],
    "结束": ["完毕", "终结", "收尾", "告终"],
    "困难": ["艰难", "难题", "困境", "艰辛"],
    "办法": ["方法", "途径", "措施", "法子"],
    "突然": ["忽然", "猛然", "骤然", "陡然"],
    "经常": ["常常", "时常", "往往", "频频"],
    "清楚": ["清晰", "明白", "分明", "透彻"],
    "勇敢": ["英勇", "大胆", "果敢", "无畏"],
    "诚实": ["老实", "真诚", "诚恳", "实在"],
    "勤奋": ["勤劳", "刻苦", "努力", "用功"],
    "谦虚": ["虚心", "谦逊", "低调", "谦和"],
    "整齐": ["齐整", "工整", "有序", "利落"],
    "温和": ["和善", "柔和", "温柔", "亲切"],
    "宽阔": ["宽广", "辽阔", "宽敞", "开阔"],
    "简单": ["容易", "简明", "单纯", "简易"],
    "愉快": ["快乐", "开心", "欢喜", "舒畅"],
    "珍贵": ["宝贵", "名贵", "珍稀", "可贵"],
}
ANT_BANK: dict[str, list[str]] = {
    "高兴": ["难过", "伤心", "悲伤", "痛苦"],
    "寒冷": ["炎热", "温暖", "酷热", "暖和"],
    "安静": ["吵闹", "喧闹", "嘈杂", "喧哗"],
    "简单": ["复杂", "繁琐", "困难", "繁复"],
    "容易": ["困难", "艰难", "复杂", "吃力"],
    "前进": ["后退", "倒退", "退缩", "后撤"],
    "增加": ["减少", "削减", "降低", "缩减"],
    "开始": ["结束", "终止", "完毕", "收尾"],
    "明亮": ["昏暗", "黑暗", "阴暗", "暗淡"],
    "勇敢": ["胆小", "怯懦", "畏惧", "胆怯"],
    "诚实": ["虚伪", "狡猾", "虚假", "欺骗"],
    "谦虚": ["骄傲", "自满", "傲慢", "自负"],
    "节约": ["浪费", "挥霍", "奢侈", "铺张"],
    "安全": ["危险", "凶险", "险恶", "危急"],
    "清楚": ["模糊", "含糊", "朦胧", "混乱"],
    "整齐": ["凌乱", "杂乱", "零乱", "混乱"],
    "主动": ["被动", "消极", "怠慢", "推脱"],
    "耐心": ["急躁", "暴躁", "烦躁", "性急"],
    "勤奋": ["懒惰", "懈怠", "懒散", "怠惰"],
    "宽阔": ["狭窄", "狭小", "窄小", "逼仄"],
    "温和": ["严厉", "暴躁", "粗暴", "凶狠"],
    "富裕": ["贫穷", "贫困", "穷困", "拮据"],
    "热闹": ["冷清", "安静", "清静", "沉寂"],
    "光滑": ["粗糙", "毛糙", "崎岖", "凹凸"],
    "谦让": ["争夺", "争抢", "争执", "计较"],
    "成功": ["失败", "失利", "挫折", "落败"],
    "严厉": ["温和", "宽容", "和蔼", "慈祥"],
    "快乐": ["悲伤", "难过", "痛苦", "忧愁"],
}

# short facts: (question, concise answer)
SHORT_FACTS: list[tuple[str, str]] = [
    ("一天有多少分钟？", "1440分钟"),
    ("一年有多少个季度？", "4个季度"),
    ("一小时有多少秒？", "3600秒"),
    ("一周有多少小时？", "168小时"),
    ("水在标准大气压下多少度结冰？", "0摄氏度"),
    ("太阳系有几颗行星？", "8颗"),
    ("人体最大的器官是什么？", "皮肤"),
    ("熊猫主要吃什么？", "竹子"),
    ("蜜蜂酿造什么？", "蜂蜜"),
    ("端午节吃什么？", "粽子"),
    ("中秋节吃什么？", "月饼"),
    ("元宵节吃什么？", "汤圆"),
    ("春节是农历几月？", "农历正月"),
    ("地球上最大的洋是哪个？", "太平洋"),
    ("世界上最高的山峰是哪座？", "珠穆朗玛峰"),
    ("彩虹通常有几种颜色？", "7种"),
    ("一个标准足球队场上队员有几名？", "11名"),
    ("一年中最短的月份是哪个月？", "2月"),
    ("中国的国旗是什么？", "五星红旗"),
    ("人民币的单位是什么？", "元"),
    ("光年是什么单位？", "长度单位"),
    ("正常人体温大约多少摄氏度？", "约37摄氏度"),
    ("成年人一般有多少颗牙齿？", "28到32颗"),
    ("猫通常有几条腿？", "4条"),
    ("一个星期有几天？", "7天"),
    ("一天有多少小时？", "24小时"),
    ("一小时有多少分钟？", "60分钟"),
    ("一年有多少个月？", "12个月"),
    ("一个世纪有多少年？", "100年"),
    ("水在标准大气压下沸点约多少摄氏度？", "100摄氏度"),
    ("中国有多少个直辖市？", "4个"),
    ("北半球夏季白天长还是夜晚长？", "白天长"),
    ("太阳从哪边升起？", "东边"),
    ("指南针的N极指向哪个方向？", "北方"),
    ("成年人体内有多少块骨头？", "206块"),
    ("人的心脏有几个腔？", "4个"),
    ("植物光合作用释放什么气体？", "氧气"),
    ("冰融化属于什么变化？", "物理变化"),
    ("地球自转一周大约多久？", "24小时"),
    ("地球绕太阳一周大约多久？", "365天"),
    ("地球上最大的沙漠是哪个？", "撒哈拉沙漠"),
    ("日本的首都是哪里？", "东京"),
    ("法国的首都是哪里？", "巴黎"),
    ("英国的首都是哪里？", "伦敦"),
    ("加拿大的首都是哪里？", "渥太华"),
    ("澳大利亚的首都是哪里？", "堪培拉"),
    ("太阳系里最大的行星是哪颗？", "木星"),
    ("太阳系里离太阳最近的行星是哪颗？", "水星"),
    ("人体呼吸需要什么气体？", "氧气"),
    ("标准大气压下水沸腾的温度是多少？", "100摄氏度"),
    ("一个直角是多少度？", "90度"),
    ("平角是多少度？", "180度"),
    ("圆周角是多少度？", "360度"),
    ("一个三角形内角和是多少度？", "180度"),
    ("正方形的四条边长度关系如何？", "四条边相等"),
    ("长方形的对边长度关系如何？", "对边相等"),
    ("1千克等于多少克？", "1000克"),
    ("1米等于多少厘米？", "100厘米"),
    ("1小时等于多少分钟？", "60分钟"),
    ("1分钟等于多少秒？", "60秒"),
    ("1吨等于多少千克？", "1000千克"),
    ("1升等于多少毫升？", "1000毫升"),
    ("1千米等于多少米？", "1000米"),
    ("一周有几天？", "7天"),
    ("一年有几个月？", "12个月"),
    ("正常成年人有多少颗恒牙？", "28到32颗"),
    ("汉字“休”由哪两个部分组成？", "人和木"),
    ("“明”字由哪两个部分组成？", "日和月"),
    ("“林”字由哪两个相同的字组成？", "木"),
    ("“众”字由几个“人”组成？", "3个"),
    ("“品”字由几个“口”组成？", "3个"),
    ("“森”字由几个“木”组成？", "3个"),
    ("“明”字有多少笔画？", "8画"),
    ("“木”字有多少笔画？", "4画"),
    ("“水”字有多少笔画？", "4画"),
    ("“火”字有多少笔画？", "4画"),
    ("“日”字有多少笔画？", "4画"),
    ("“月”字有多少笔画？", "4画"),
    ("“山”字有多少笔画？", "3画"),
    ("“口”字有多少笔画？", "3画"),
    ("“人”字有多少笔画？", "2画"),
    ("一打铅笔通常有多少支？", "12支"),
    ("一打鸡蛋通常有多少个？", "12个"),
    ("时针走一圈是多少小时？", "12小时"),
    ("分针走一圈是多少分钟？", "60分钟"),
    ("秒针走一圈是多少秒？", "60秒"),
    ("一个半小时是多少分钟？", "90分钟"),
    ("半小时是多少分钟？", "30分钟"),
    ("一昼夜是多少小时？", "24小时"),
    ("一季度通常有几个月？", "3个月"),
    ("上半年通常有几个月？", "6个月"),
    ("一天有多少个半天？", "2个"),
    ("一年有哪四个季节？", "春夏秋冬"),
    ("一周有哪七天？", "周一到周日"),
    ("一天中最热的时候通常在什么时候？", "午后"),
    ("一天中太阳最高的时刻大约在什么时候？", "正午"),
    ("向日葵的花盘通常朝向什么方向？", "太阳"),
    ("鱼靠什么呼吸？", "鳃"),
    ("青蛙的幼体叫什么？", "蝌蚪"),
    ("蝴蝶的幼体叫什么？", "毛毛虫"),
    ("蚕吐丝结茧后会变成什么？", "蚕蛾"),
    ("蝉的幼虫通常在地下生活吗？", "是"),
    ("蝙蝠是鸟类吗？", "不是"),
    ("鲸是鱼类吗？", "不是"),
    ("企鹅会飞吗？", "不会"),
    ("蜘蛛是昆虫吗？", "不是"),
    ("月亮自己会发光吗？", "不会"),
    ("太阳是一颗恒星吗？", "是"),
    ("地球是一颗行星吗？", "是"),
    ("水是由哪两种元素组成的？", "氢和氧"),
    ("食盐的主要成分是什么？", "氯化钠"),
    ("小苏打的化学名称是什么？", "碳酸氢钠"),
    ("空气中含量最多的气体是什么？", "氮气"),
    ("植物进行光合作用需要什么？", "阳光、水和二氧化碳"),
    ("人体最大的消化腺是什么？", "肝脏"),
    ("血液中运输氧气的主要成分是什么？", "血红蛋白"),
    ("正常成年人安静时心率大约是多少？", "每分钟60到100次"),
    ("耳垂有软骨吗？", "没有"),
    ("舌头能分辨哪几种基本味道？", "酸甜苦咸鲜"),
    ("人一生通常有几副牙齿？", "两副"),
    ("乳牙大约有多少颗？", "20颗"),
    ("指纹会随年龄改变吗？", "不会"),
    ("头发和指甲主要由什么构成？", "角蛋白"),
    ("人体最长的骨头是哪块？", "股骨"),
    ("人体最小的骨头在哪里？", "耳朵里"),
    ("一天中建议刷牙几次？", "两次"),
    ("洗手的建议时长是多少？", "至少20秒"),
    ("成年人每天建议睡多久？", "7到9小时"),
    ("正常成年人每天建议喝水多少？", "约1500到1700毫升"),
    ("一公斤等于多少斤？", "2斤"),
    ("一里等于多少米？", "500米"),
    ("一尺等于多少厘米？", "约33.3厘米"),
    ("一亩大约多少平方米？", "约667平方米"),
    ("一个标准篮球架篮筐离地多高？", "3.05米"),
    ("足球比赛每队上场多少人？", "11人"),
    ("篮球比赛每队上场多少人？", "5人"),
    ("排球比赛每队上场多少人？", "6人"),
    ("乒乓球比赛每局通常多少分制？", "11分制"),
    ("羽毛球比赛每局多少分制？", "21分制"),
    ("国际象棋棋盘有多少格？", "64格"),
    ("中国象棋棋盘上有多少个交叉点？", "90个"),
    ("围棋棋盘有多少条线？", "19条"),
    ("麻将一副通常有多少张牌？", "144张"),
    ("扑克牌一副有多少张？", "54张"),
    ("扑克牌一副除大小王外有多少张？", "52张"),
    ("一年十二个月中哪个月天数最少？", "2月"),
    ("闰年的2月有多少天？", "29天"),
    ("平年的2月有多少天？", "28天"),
    ("公历一年通常多少天？", "365天"),
    ("闰年一年多少天？", "366天"),
    ("农历八月十五是什么节日？", "中秋节"),
    ("农历五月初五是什么节日？", "端午节"),
    ("农历正月十五是什么节日？", "元宵节"),
    ("农历九月初九是什么节日？", "重阳节"),
    ("公历1月1日是什么节日？", "元旦"),
    ("公历5月1日是什么节日？", "劳动节"),
    ("公历6月1日是什么节日？", "儿童节"),
    ("公历10月1日是什么节日？", "国庆节"),
]

# english QA: (question, answer, max_words_hint, topic keywords)
EN_QA: list[tuple[str, str, str]] = [
    ("What is one benefit of walking every day?", "It improves heart health and mood.", "health"),
    ("Name one way to save water at home.", "Take shorter showers and fix leaky taps.", "environment"),
    ("How can a student focus better while studying?", "Study in short blocks without phone notifications.", "study"),
    ("What should you do before going to bed?", "Put your phone away and keep a regular bedtime.", "health"),
    ("Why is recycling important?", "It saves resources and reduces landfill waste.", "environment"),
    ("What is a simple way to be more organized at work?", "Write a short list of priorities each morning.", "work"),
    ("How can someone reduce stress quickly?", "Take a few slow breaths and step outside.", "health"),
    ("What makes a good team member?", "Listen carefully and share information openly.", "work"),
    ("What is one safe habit when riding a bike?", "Always wear a helmet and check the brakes.", "safety"),
    ("Why should you check your work before sending it?", "Small mistakes are easier to fix early.", "work"),
    ("What is one easy way to eat more vegetables?", "Add greens to soups and noodles.", "food"),
    ("How can you make a new habit stick?", "Start small and track it every day.", "life"),
    ("What is one benefit of reading every day?", "It builds vocabulary and broadens your view.", "study"),
    ("What should you do if a stranger asks for your password?", "Never share it and report the request immediately.", "safety"),
    ("Why is sleep important for learning?", "Sleep helps the brain store new memories.", "health"),
    ("What is one way to be kind to a new neighbor?", "Say hello and offer a small helping hand.", "life"),
    ("How can you save electricity at home?", "Turn off lights and unplug unused devices.", "environment"),
    ("What is a good way to start a difficult task?", "Break it into smaller steps and begin with one.", "work"),
    ("Why should you drink enough water?", "Your body needs water to stay alert and healthy.", "health"),
    ("What is one tip for better communication?", "Listen fully before offering your own opinion.", "work"),
    ("How can you make a long trip more comfortable?", "Pack light and plan rest stops.", "travel"),
    ("What should you do before buying something expensive?", "Compare prices and wait one day.", "money"),
    ("What is one benefit of learning a new skill?", "It keeps your mind active and opens new options.", "study"),
    ("How can you keep your desk tidy?", "Put it back after every use.", "life"),
    ("What is one way to protect your eyes?", "Look at something far away every twenty minutes.", "health"),
    ("Why is it good to review your notes?", "Review helps you remember key points longer.", "study"),
    ("What should you do during a fire drill?", "Stay calm and follow the marked exit route.", "safety"),
    ("What is one way to be more patient?", "Pause before answering and count to three.", "life"),
    ("How can you reduce food waste?", "Plan meals and save leftovers for later.", "environment"),
    ("What is one tip for a good interview?", "Research the company and prepare clear examples.", "work"),
    ("Why should you stretch after exercise?", "It helps muscles relax and reduces soreness.", "health"),
    ("How can a family share chores fairly?", "List the tasks and rotate them each week.", "life"),
    ("What is one benefit of keeping a diary?", "It helps you sort out thoughts and feelings.", "life"),
    ("What should you do when you feel overwhelmed?", "Pick one small task and finish it first.", "health"),
    ("How can you be safer online?", "Use strong passwords and ignore unknown links.", "safety"),
    ("Why is it important to check the weather?", "It helps you dress properly and plan travel.", "life"),
    ("What is one way to support a friend in trouble?", "Listen without judging and ask what they need.", "life"),
    ("How can you make a morning routine easier?", "Prepare clothes and breakfast the night before.", "life"),
    ("What is one benefit of volunteering?", "It helps others and gives you new skills.", "life"),
    ("Why should you keep emergency numbers handy?", "You may need them quickly in an accident.", "safety"),
]
# strip the third tuple element; kept as (question, answer) below
EN_QA = [(q, a) for q, a, _ in EN_QA]

# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------
POSITION_PUNCT = set("，。；：、！？,.;:!?（）()「」“”\"'—–-…")


def _pct(values: list[int], p: float) -> int:
    if not values:
        return 0
    s = sorted(values)
    i = min(len(s) - 1, max(0, int(math.ceil(p / 100.0 * len(s))) - 1))
    return s[i]


def body_stats(answer: str) -> int:
    return judge_body_len(answer)


class Builder:
    def __init__(self, seed: int = SEED, screen: EvalScreen | None = None, near: float = NEAR_THRESHOLD,
                 seed_extra: int = 0):
        self.rng = random.Random(seed + seed_extra)
        self.screen = screen
        self.rows: list[dict] = []
        self.checks: list[dict] = []
        self.seen: set[str] = set()
        self.families: collections.Counter = collections.Counter()
        self.rejected: collections.Counter = collections.Counter()
        self.reject_examples: dict[str, list[str]] = collections.defaultdict(list)
        self.attempts: collections.Counter = collections.Counter()
        self.skills_planned: collections.Counter = collections.Counter()
        self.near = near
        # subfamily saturation tracking: generators call pick_sub(); add() records
        # consecutive rejects for the currently selected subfamily.
        self.current_sub: dict[str, str] = {}
        self.sub_fail: collections.Counter = collections.Counter()
        self.sub_dead: set[tuple[str, str]] = set()

    def pick_sub(self, skill: str, rng: random.Random, population: list[str],
                 weights: list[float] | None = None) -> str:
        pairs = [(p, (weights[i] if weights is not None else 1)) for i, p in enumerate(population)
                 if (skill, p) not in self.sub_dead]
        if not pairs:
            raise RuntimeError(f"all subfamilies saturated for {skill}")
        sub = rng.choices([p for p, _w in pairs], weights=[w for _p, w in pairs])[0]
        self.current_sub[skill] = sub
        return sub

    def _note_sub(self, skill: str, ok: bool) -> None:
        sub = self.current_sub.get(skill)
        if sub is None:
            return
        key = (skill, sub)
        if ok:
            self.sub_fail[key] = 0
            return
        self.sub_fail[key] += 1
        if self.sub_fail[key] >= 200:
            self.sub_dead.add(key)

    def add(self, prompt: str, answer: str, skill: str, check: dict | None = None,
            tag: str = TAG_GEN, family: str = "", screen: bool = True) -> bool:
        """Validate + dedup + screen one row. Returns True when kept."""
        prompt = re.sub(r"[ \t]+\n", "\n", str(prompt).strip())
        answer = str(answer).strip()
        self.attempts[skill] += 1
        try:
            failures = validate_answer(answer, check or {})
        except Exception as exc:  # validator bug or malformed check
            raise AssertionError(f"validator error for {skill} prompt={prompt[:60]!r}: {exc}") from exc
        if failures:
            raise AssertionError(
                f"constraint violation skill={skill} family={family}\n"
                f"prompt={prompt!r}\nanswer={answer!r}\ncheck={check!r}\nfailures={failures}"
            )
        n = norm_prompt(prompt)
        if not n:
            self.rejected["empty_prompt"] += 1
            self._note_sub(skill, False)
            return False
        if n in self.seen:
            self.rejected["dup_exact"] += 1
            self._note_sub(skill, False)
            return False
        if screen and self.screen is not None:
            reason, sim, hit = self.screen.check(prompt)
            if reason:
                self.rejected[reason] += 1
                ex = self.reject_examples[reason]
                if len(ex) < 12:
                    src = hit[0] if hit else "?"
                    ev = hit[1][:60].replace("\n", " ") if hit else ""
                    ex.append(f"{sim:.2f} | {prompt[:70]} || {src}: {ev}")
                self._note_sub(skill, False)
                return False
        self.seen.add(n)
        row = {"prompt": prompt, "answer": answer, "tag": tag, "skill": skill}
        self.rows.append(row)
        self.checks.append(dict(check or {}))
        self.families[family or skill] += 1
        self._note_sub(skill, True)
        return True

    def validate_all(self) -> None:
        for row, check in zip(self.rows, self.checks):
            failures = validate_answer(row["answer"], check)
            if failures:
                raise AssertionError(
                    f"post-validation failed: prompt={row['prompt']!r} answer={row['answer']!r} failures={failures}"
                )

    def counts_by(self, field: str) -> dict[str, int]:
        return dict(sorted(collections.Counter(r[field] for r in self.rows).items()))


# ---------------------------------------------------------------------------
# Generators: length / line / point constraints
# ---------------------------------------------------------------------------
def zh_num(i: int) -> str:
    return "一二三四五六七八九十"[i - 1]


def fmt_style_lines(items: list[str], style: str) -> str:
    if style == "plain":
        return "\n".join(items)
    if style == "numbered":
        return "\n".join(f"{i}. {it}" for i, it in enumerate(items, 1))
    if style == "bullet":
        return "\n".join(f"- {it}" for it in items)
    if style == "chinese":
        return "\n".join(f"{zh_num(i)}、{it}" for i, it in enumerate(items, 1))
    raise ValueError(style)


def style_phrase(style: str, unit: str = "条") -> str:
    if style == "plain":
        return f"每{unit}单独一行，不要编号"
    if style == "numbered":
        return f"用“1. 2. 3.”编号，每{unit}占一行"
    if style == "bullet":
        return f"用“- ”开头，每{unit}占一行"
    if style == "chinese":
        return f"用“一、二、三、”编号，每{unit}占一行"
    raise ValueError(style)


def style_check(style: str, n: int) -> dict:
    if style == "plain":
        return {"plain_lines": True}
    if style == "numbered":
        return {"marker_style": "arabic_dot", "points_min": n}
    if style == "bullet":
        return {"marker_style": "bullet", "points_min": n}
    if style == "chinese":
        return {"marker_style": "chinese", "points_min": n}
    raise ValueError(style)


def even_ceil(x: int) -> int:
    return x + (x % 2)


def lim_from(rng: random.Random, max_len: int, slack=(0, 1, 2, 2, 4, 6)) -> int:
    return max(4, even_ceil(max_len + rng.choice(slack)))


def total_from(rng: random.Random, raw_len: int, slack=(2, 4, 6, 8, 10)) -> int:
    return even_ceil(raw_len + rng.choice(slack))


def _paragraphs_for(rng: random.Random, topic: str) -> list[str]:
    bs = BENEFIT_BANK[topic]
    b1, b2, b3 = rng.sample(bs, 3)
    return [
        f"{topic}能{b1}，也能{b2}。{topic}还能{b3}，值得坚持。",
        f"{topic}能{b1}，也能{b2}，还能{b3}。把这些好处变成日常习惯，时间长了自己就能感受到变化。",
        f"{topic}能{b1}，也能{b2}，还能{b3}。平时可以把这些小习惯记在心里，慢慢坚持下去；只要坚持，生活和心情都会一点点变好。",
    ]


LONG_PREFIXES = ["", "记得", "试着", "尽量", "最好", "建议", "可以"]


def _long_tips(rng: random.Random, topic: str, count: int, lo: int = 10, hi: int = 30) -> list[str]:
    """Compose advice sentences of length lo..hi, using each topic tip once.

    One distinct action phrase per sentence + a rotating reason tail keeps
    long lists from repeating the same wording inside one answer.
    """
    phrases = list(ADVICE_BANK[topic])
    rng.shuffle(phrases)
    tails = [
        "这样更容易坚持下去。", "慢慢就会看到效果。", "坚持一周就能感受到变化。",
        "做起来其实并不难。", "关键是要养成习惯。", "时间久了自然会有收获。",
        "能帮助自己保持节奏。", "每天进步一点就很好。", "可以把它变成日常的小习惯。",
        "也能让计划落实得更稳。",
    ]
    prefixes = ["", "记得", "试着", "尽量", "最好", "建议", "可以"]
    out: list[str] = []
    used_tail: set[str] = set()
    next_idx = 0
    tries = 0
    while len(out) < count and tries < 500:
        tries += 1
        if next_idx < len(phrases):
            p = phrases[next_idx]
        else:
            p = rng.choice(phrases)
        pre = "" if p.startswith(("不", "先", "别")) else rng.choice(prefixes)
        cand_tails = [t for t in tails if t not in used_tail] or tails
        tail = rng.choice(cand_tails)
        s = f"{pre}{p}，{tail}"
        n = len(re.sub(r"\s", "", s))
        if not (lo <= n <= hi) or s in out:
            continue
        out.append(s)
        used_tail.add(tail)
        next_idx += 1
    return out


def gen_len_lines(b: Builder, n: int) -> int:
    rng = b.rng
    got = 0
    tries = 0
    while got < n:
        tries += 1
        if tries > n * 200 + 30000:
            raise RuntimeError(f"len_lines exhausted at {got}/{n}")
        sub = b.pick_sub(
            "len_lines", rng,
            ["points", "advice", "para_range", "para_exact", "summary", "long_points", "long_para", "long_multi"],
            weights=[14, 16, 10, 2, 10, 18, 14, 16],
        )
        if sub == "points":
            topic = rng.choice(list(BENEFIT_BANK))
            phrases = BENEFIT_BANK[topic]
            num = rng.choice([2, 3, 4, 5])
            if len(phrases) < num:
                continue
            chosen = rng.sample(phrases, num)
            style = rng.choices(["plain", "numbered", "bullet"], weights=[32, 48, 20])[0]
            ans = fmt_style_lines(chosen, style)
            max_len = max(len(x) for x in ans.splitlines())
            limit = lim_from(rng, max_len)
            unit = "点" if rng.random() < 0.5 else "条"
            sp = style_phrase(style, unit)
            templates = [
                f"请用{num}点说明{topic}的好处，{{sp}}，每{unit}不超过{limit}字。",
                f"说说{topic}的{num}个好处，{{sp}}，每{unit}不超过{limit}字。",
                f"请分{num}条列出{topic}的益处，{{sp}}，每{unit}控制在{limit}字以内。",
                f"列举{topic}的{num}个优点，{{sp}}，每{unit}不超过{limit}字。",
                f"关于{topic}，请写出{num}条好处。要求：{{sp}}，每{unit}最多{limit}字。",
                f"请总结{topic}的{num}点好处，{{sp}}，每行不超过{limit}个字。",
                f"以{num}行短句说明{topic}的好处，{{sp}}，且每行不超过{limit}字。",
                f"请写出{topic}的{num}个益处，{{sp}}，每{unit}限{limit}字以内。",
            ]
            if style == "plain":
                templates = [t for t in templates if "用“1. 2. 3.”" not in t]
            prompt = rng.choice(templates).format(sp=sp)
            check = {"lines_exact": num, "len_max": limit, "per_line": True}
            check.update(style_check(style, num))
            if rng.random() < 0.4:
                total = total_from(rng, len(ans))
                prompt = prompt[:-1] + f"，全文不超过{total}字。"
                check["total_len_max"] = total
            skill = "len_lines"
            fam = "len_points"
        elif sub == "advice":
            topic = rng.choice(list(ADVICE_BANK))
            phrases = ADVICE_BANK[topic]
            num = rng.choice([2, 3, 4])
            if len(phrases) < num:
                continue
            chosen = rng.sample(phrases, num)
            prefixes = ["建议", "可以", "不妨", "记得", "试着", "最好"]
            sents = [rng.choice(prefixes) + p + "。" for p in chosen]
            style = rng.choices(["plain", "numbered", "bullet"], weights=[42, 38, 20])[0]
            ans = fmt_style_lines(sents, style)
            max_len = max(len(x) for x in ans.splitlines())
            limit = lim_from(rng, max_len)
            sp = style_phrase(style, "句" if style == "plain" else "条")
            templates = [
                f"请就“{topic}”写出{num}条建议，{{sp}}，每句不超过{limit}字。",
                f"关于{topic}，请给出{num}条实用建议，{{sp}}，每条不超过{limit}字。",
                f"请列出{num}条{topic}的小建议，{{sp}}，每条控制在{limit}字以内。",
                f"想{topic}？请用{num}条建议说明做法，{{sp}}，每句最多{limit}个字。",
                f"用{num}句话说说怎样{topic}，{{sp}}，每句不超过{limit}字。",
                f"针对“{topic}”，写出{num}条可操作的建议，{{sp}}，每条不超过{limit}字。",
                f"请用{num}个短句介绍{topic}的方法，{{sp}}，每句不超过{limit}字。",
            ]
            prompt = rng.choice(templates).format(sp=sp)
            check = {"lines_exact": num, "len_max": limit, "per_line": True}
            check.update(style_check(style, num))
            if rng.random() < 0.55:
                total = total_from(rng, len(ans))
                prompt = prompt[:-1] + f"，全文不超过{total}字。"
                check["total_len_max"] = total
            fam = "len_advice"
        elif sub == "para_range":
            topic = rng.choice(list(BENEFIT_BANK))
            paras = _paragraphs_for(rng, topic)
            ans = rng.choice(paras)
            ws = len(re.sub(r"\s+", "", ans))
            low = max(10, ws - rng.choice([0, 2, 3, 4, 5]))
            high = max(low + 6, ws + rng.choice([2, 4, 6, 8]))
            assert low <= ws <= high and "\n" not in ans
            templates = [
                f"关于{topic}，请写一段{low}到{high}字的话，只写一段，不得分行。",
                f"请用{low}至{high}字说明{topic}的好处，只写一段，不要换行。",
                f"以“{topic}的好处”为主题写一段话，字数在{low}到{high}之间，不能分行。",
                f"请写一段{low}到{high}字的短文谈谈{topic}，只写一段，不要出现换行。",
                f"用{low}到{high}个字概括{topic}的好处，只写一段，不得分行。",
            ]
            prompt = rng.choice(templates)
            check = {"len_min": low, "len_max": high, "lines_exact": 1}
            fam = "len_para_range"
        elif sub == "para_exact":
            topic = rng.choice(list(BENEFIT_BANK))
            ans = rng.choice(_paragraphs_for(rng, topic))
            exact = len(re.sub(r"\s+", "", ans))
            templates = [
                f"请用恰好{exact}个字说明{topic}的好处（标点计入），只写一段，不得分行。",
                f"请写一段恰好{exact}个字的话，介绍{topic}的益处，标点计入，不要分行。",
                f"关于{topic}，请用恰好{exact}个字概括其好处，只写一段，不能换行。",
            ]
            prompt = rng.choice(templates)
            check = {"len_exact_ws": exact, "lines_exact": 1}
            fam = "len_para_exact"
        elif sub == "summary":
            topic = rng.choice(list(BENEFIT_BANK))
            b1, b2 = rng.sample(BENEFIT_BANK[topic], 2)
            if rng.random() < 0.55:
                ans = f"{topic}能{b1}，还能{b2}。"
            else:
                ans = f"{topic}能{b1}。"
            limit = max(8, even_ceil(len(ans) + rng.choice([0, 1, 2, 3, 4, 6])))
            templates = [
                f"用一句话概括{topic}的好处，不超过{limit}字。",
                f"请用不超过{limit}个字说明{topic}的作用，只写一句。",
                f"一句话说说{topic}有什么好处，最多{limit}字。",
                f"请用{limit}字以内概括{topic}的优点，只写一行。",
                f"用简短的一句话（不超过{limit}字）说出{topic}的益处。",
                f"请概括{topic}的作用，限{limit}字以内，只写一句。",
                f"用一句话说明{topic}的一个好处，不超过{limit}个字，只写一条。",
            ]
            prompt = rng.choice(templates)
            check = {"len_max": limit, "lines_exact": 1}
            fam = "len_summary"
        elif sub == "long_points":
            topic = rng.choice(list(ADVICE_BANK))
            num = rng.choice([4, 5])
            tips = _long_tips(rng, topic, num, lo=15, hi=25)
            if len(tips) < num:
                continue
            style = rng.choices(["numbered", "bullet"], weights=[65, 35])[0]
            ans = fmt_style_lines(tips, style)
            max_len = max(len(x) for x in ans.splitlines())
            limit = max(25, even_ceil(max_len + rng.choice([0, 2, 4, 6])))
            total = even_ceil(len(ans) + rng.choice([4, 8, 12, 16]))
            total_min = 15 * num
            if total < total_min + 4:
                total = even_ceil(total_min + 8)
            if style == "numbered":
                style_desc = "用“1. 2. 3.”编号"
                markers = {"marker_style": "arabic_dot", "points_min": num}
            else:
                style_desc = "用“- ”开头"
                markers = {"marker_style": "bullet", "points_min": num}
            prompt = rng.choice([
                f"请用{num}条编号列表说明如何{topic}。要求：{style_desc}，每条占一行，每条不少于15字且不超过{limit}字，全文不少于{total_min}字且不超过{total}字，只输出这{num}行。",
                f"围绕“{topic}”，请写出{num}条具体建议：{style_desc}，每条一行，每条不少于15字、不超过{limit}字，全文控制在{total_min}到{total}字之间。",
                f"怎样{topic}？请给出{num}条可操作的做法，{style_desc}，每条不少于15字、不超过{limit}字，全文不少于{total_min}字、不超过{total}字。",
            ])
            check = {"lines_exact": num, "per_line_len_min": 15, "per_line_len_max": limit,
                     "len_min": total_min, "len_max": total, **markers}
            fam = "len_long_points"
        elif sub == "long_para":
            topic = rng.choice(list(ADVICE_BANK))
            num = rng.choice([4, 5, 6])
            tips = _long_tips(rng, topic, num, lo=15, hi=30)
            if len(tips) < num:
                continue
            ans = "".join(tips)
            ws = len(re.sub(r"\s", "", ans))
            if not (60 <= ws <= 240):
                continue
            low = max(60, ws - rng.choice([0, 4, 8, 12]))
            high = max(low + 20, ws + rng.choice([8, 12, 16, 20]))
            prompt = rng.choice([
                f"请用一段话说明如何{topic}，字数在{low}到{high}之间，只写一段，不得分行。",
                f"请写一段{low}至{high}字的短文，介绍{topic}的做法，只写一段，不要换行。",
                f"关于怎样{topic}，请写一段{low}到{high}字的话，只写一段，不能出现换行。",
            ])
            check = {"len_min": low, "len_max": high, "lines_exact": 1}
            fam = "len_long_para"
        else:  # long_multi
            topic = rng.choice(list(BENEFIT_BANK))
            b1, b2, b3 = rng.sample(BENEFIT_BANK[topic], 3)
            p1 = f"{topic}的好处不少：能{b1}，也能{b2}，还能{b3}。"
            p2 = (f"想把{topic}坚持下去，可以先从容易做到的小事开始，比如每天固定一个时间，"
                  f"记录自己的变化，并给自己一点小小的奖励。")
            p3 = rng.choice([
                "需要提醒的是，改变不会一天见效，给自己一点时间，慢慢坚持更重要。",
                "过程中不必追求完美，偶尔中断也没关系，第二天接着做就好。",
                "如果遇到困难，可以和家人朋友互相提醒，一起坚持会更容易。",
            ])
            ans = "\n\n".join([p1, p2, p3])
            ws = len(re.sub(r"\s", "", ans))
            low = max(100, ws - rng.choice([0, 6, 10, 14]))
            high = max(low + 30, len(ans) + rng.choice([10, 14, 18, 24]))
            prompt = rng.choice([
                f"请分三段介绍{topic}：第一段说明它的好处，第二段给出坚持的方法，第三段写一句提醒。全文不少于{low}字且不超过{high}字，每段之间空一行，只输出这三段。",
                f"以“{topic}”为题写三段话：第一段讲好处，第二段讲做法，第三段作提醒。全文控制在{low}到{high}字之间，段与段之间空一行。",
            ])
            check = {"paragraphs_exact": 3, "len_min": low, "len_max": high, "lines_min": 3}
            fam = "len_long_multi"
        if b.add(prompt, ans, "len_lines", check, family=fam):
            got += 1
    return got


# ---------------------------------------------------------------------------
# Generators: lists / ordering / numbers
# ---------------------------------------------------------------------------
PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97]
ROMAN_PAIRS = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
               (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
LETTER_WORDS: dict[str, list[str]] = {
    "s": ["sun", "sea", "star", "sugar", "school", "smile", "snow", "ship", "shirt", "story", "small", "soft"],
    "c": ["cat", "car", "cup", "cake", "city", "cloud", "clean", "clock", "chair", "coat", "cook", "cold"],
    "b": ["book", "bag", "bird", "ball", "boat", "bread", "bridge", "brush", "bus", "bike", "blue", "brother"],
    "p": ["pen", "pig", "park", "pear", "piano", "picture", "plane", "plate", "plant", "point", "pool", "purple"],
    "t": ["table", "tiger", "tree", "train", "town", "time", "tea", "teacher", "turtle", "tomato", "toy", "towel"],
    "m": ["map", "moon", "milk", "music", "monkey", "mother", "mountain", "mouth", "market", "morning", "movie", "mouse"],
}
SORT_WORDS = ["apple", "bread", "cloud", "dance", "earth", "flame", "grape", "house", "image", "juice",
              "knife", "lemon", "magic", "night", "olive", "paper", "queen", "river", "stone", "tiger",
              "under", "voice", "water", "youth", "zebra", "baker", "candle", "doctor", "engine", "forest",
              "garden", "hammer", "island", "jacket", "kettle", "ladder", "market", "needle", "orange", "pencil"]


def roman(n: int) -> str:
    out = []
    for v, s in ROMAN_PAIRS:
        while n >= v:
            out.append(s)
            n -= v
    return "".join(out)


def gen_list(b: Builder, n: int) -> int:
    rng = b.rng
    got = 0
    tries = 0
    while got < n:
        tries += 1
        if tries > n * 120 + 20000:
            raise RuntimeError(f"list exhausted at {got}/{n}")
        sub = b.pick_sub("list", rng, ["delim", "lines", "evens", "primes", "multiples", "arithseq", "sort_nums", "sort_words", "roman", "digit_string", "letter_words"], weights=[22, 22, 9, 3, 7, 6, 9, 8, 4, 2, 6])
        if sub in ("delim", "lines"):
            label, unit, items = rng.choice(CATEGORIES)
            num = rng.choice([3, 4, 5, 6])
            if len(items) < num:
                continue
            chosen = rng.sample(items, num)
            allowed = list(items)
            if sub == "delim":
                sep, desc = rng.choice([
                    ("，", "用中文逗号分隔"), ("、", "用顿号分隔"), ("；", "用分号分隔"),
                    ("、", "用顿号隔开"), ("|", "用竖线“|”分隔"), (", ", "用英文逗号和空格分隔"),
                ])
                ans = sep.join(chosen)
                templates = [
                    f"请列出{num}{unit}{label}，{desc}，只输出列表。",
                    f"写出{num}{unit}{label}，{desc}，不要解释。",
                    f"请给出{num}{unit}{label}，{desc}，不要编号。",
                    f"从{label}中任选{num}{unit}写出来，{desc}，只输出名称。",
                    f"请输出{num}{unit}{label}的名称，{desc}。",
                    f"想几个{label}？写出{num}{unit}，{desc}，只写名称。",
                ]
                prompt = rng.choice(templates)
                check = {"items_exact": num, "sep": sep, "unique_items": True, "allowed_items": allowed,
                         "lines_exact": 1}
                fam = "list_delim"
            else:
                style = rng.choices(["plain", "numbered", "bullet", "chinese"], weights=[35, 35, 20, 10])[0]
                ans = fmt_style_lines(chosen, style)
                sp = style_phrase(style, "个")
                templates = [
                    f"请列出{num}{unit}{label}，{{sp}}，只输出列表。",
                    f"写出{num}{unit}{label}，{{sp}}，不要写其他内容。",
                    f"请用列表写出{num}{unit}{label}，{{sp}}。",
                    f"请给出{num}{unit}{label}，{{sp}}，不要解释。",
                ]
                prompt = rng.choice(templates).format(sp=sp)
                check = {"lines_exact": num, "line_items_allowed": allowed, "line_items_unique": True}
                check.update(style_check(style, num))
                fam = "list_lines"
        elif sub == "evens":
            top = rng.choice([16, 20, 24, 30, 40, 50])
            evens = [x for x in range(2, top + 1, 2)]
            num = rng.choice([3, 4, 5, 6])
            chosen = sorted(rng.sample(evens, num))
            sep, desc = rng.choice([(", ", "用英文逗号和空格分隔"), ("，", "用中文逗号分隔"), (" ", "用空格分隔")])
            templates = [
                f"请从1到{top}中选出{num}个偶数，{desc}，只输出数字。",
                f"写出{num}个不超过{top}的正偶数，{desc}，不要解释。",
                f"请输出{num}个1到{top}之间的偶数，从小到大排列，{desc}。",
                f"在2到{top}之间任选{num}个偶数写出来，{desc}，只输出数字。",
            ]
            prompt = rng.choice(templates)
            ans = sep.join(map(str, chosen))
            check = {"items_exact": num, "sep": sep, "ordered_items": [str(x) for x in chosen],
                     "allowed_items": [str(x) for x in evens], "unique_items": True, "lines_exact": 1}
            if "从小到大" in prompt or "依次" in prompt:
                pass
            fam = "list_evens"
        elif sub == "primes":
            case = rng.choices(["first_n", "upto", "kth", "largest", "is_prime", "next"],
                               weights=[18, 18, 16, 14, 16, 18])[0]
            if case == "first_n":
                num = rng.choice([3, 4, 5, 6, 7, 8])
                seq = PRIMES[:num]
                templates = [
                    f"请依次写出前{num}个质数，用空格分隔，只输出数字。",
                    f"从小到大列出前{num}个质数，用英文逗号分隔。",
                    f"写出前{num}个质数，用“|”分隔，不要解释。",
                ]
                prompt = rng.choice(templates)
                sep = " " if "空格" in prompt else ("|" if "“|”" in prompt else ", ")
                ans = sep.join(map(str, seq))
                check = {"items_exact": num, "sep": sep, "ordered_items": [str(x) for x in seq],
                         "allowed_items": [str(x) for x in PRIMES], "lines_exact": 1}
            elif case == "upto":
                top = rng.choice([10, 12, 15, 20, 24, 30, 40, 50])
                seq = [p for p in PRIMES if p <= top]
                sep, desc = rng.choice([(", ", "用英文逗号分隔"), (" ", "用空格分隔"), ("、", "用顿号分隔")])
                templates = [
                    f"请列出{top}以内的所有质数，{desc}，只输出数字。",
                    f"写出不超过{top}的全部质数，{desc}，从小到大排列。",
                    f"请输出{top}以内（含{top}）的质数，{desc}。",
                ]
                prompt = rng.choice(templates)
                ans = sep.join(map(str, seq))
                check = {"items_exact": len(seq), "sep": sep, "ordered_items": [str(x) for x in seq],
                         "lines_exact": 1}
            elif case == "kth":
                k = rng.randint(1, 25)
                ans = str(PRIMES[k - 1])
                prompt = rng.choice([
                    f"第{k}个质数是多少？只输出数字。",
                    f"从小到大数，第{k}个质数是几？只输出这个数。",
                    f"请写出第{k}个质数，不要解释，只输出数字。",
                ])
                check = {"items": ans, "regex": "[0-9]+", "lines_exact": 1}
            elif case == "largest":
                top = rng.choice([10, 15, 20, 30, 40, 50, 60, 80, 100])
                ans = str(max(p for p in PRIMES if p <= top))
                prompt = rng.choice([
                    f"不超过{top}的最大质数是多少？只输出数字。",
                    f"请写出{top}以内最大的质数，只输出数字。",
                    f"{top}以内最大的质数是几？只输出结果，不要解释。",
                ])
                check = {"items": ans, "regex": "[0-9]+", "lines_exact": 1}
            elif case == "is_prime":
                num = rng.randint(2, 60)
                ans = "是" if num in PRIMES else "否"
                prompt = rng.choice([
                    f"请判断{num}是不是质数，只回答“是”或“否”。",
                    f"{num}是质数吗？只输出“是”或“否”，不要解释。",
                    f"下面的数是质数吗：{num}。请只输出“是”或“否”。",
                ])
                check = {"items": ans, "lines_exact": 1}
            else:
                num = rng.randint(1, 90)
                nxt = next(p for p in PRIMES if p > num)
                ans = str(nxt)
                prompt = rng.choice([
                    f"大于{num}的最小质数是多少？只输出数字。",
                    f"请写出比{num}大的最小质数，只输出结果。",
                    f"比{num}大的最小质数是几？只输出数字。",
                ])
                check = {"items": ans, "regex": "[0-9]+", "lines_exact": 1}
            fam = "list_primes"
        elif sub == "multiples":
            d = rng.choice([2, 3, 4, 5, 6, 7, 8, 9])
            top = rng.choice([20, 24, 30, 36, 40, 48, 50, 60])
            seq = [x for x in range(d, top + 1, d)]
            sep, desc = rng.choice([(", ", "用英文逗号分隔"), (" ", "用空格分隔"), ("，", "用中文逗号分隔")])
            templates = [
                f"请输出1到{top}中所有{d}的倍数，{desc}，只输出数字。",
                f"列出{top}以内所有能被{d}整除的正整数，{desc}，从小到大排列。",
                f"请写出不超过{top}的{d}的倍数，{desc}。",
            ]
            prompt = rng.choice(templates)
            ans = sep.join(map(str, seq))
            check = {"items_exact": len(seq), "sep": sep, "ordered_items": [str(x) for x in seq],
                     "lines_exact": 1}
            fam = "list_multiples"
        elif sub == "arithseq":
            a = rng.randint(1, 20)
            d = rng.choice([2, 3, 4, 5, 6, 7, 8, 9])
            num = rng.choice([4, 5, 6, 7])
            seq = [a + i * d for i in range(num)]
            sep, desc = rng.choice([(", ", "用英文逗号分隔"), ("，", "用中文逗号分隔"), (" ", "用空格分隔")])
            templates = [
                f"写出从{a}开始、每次加{d}的{num}个数，{desc}，只输出数字。",
                f"请输出首项为{a}、公差为{d}的等差数列前{num}项，{desc}。",
                f"从{a}起，每隔{d}写一个数，共写{num}个，{desc}，只输出数字。",
            ]
            prompt = rng.choice(templates)
            ans = sep.join(map(str, seq))
            check = {"items_exact": num, "sep": sep, "ordered_items": [str(x) for x in seq],
                     "lines_exact": 1}
            fam = "list_arithseq"
        elif sub == "sort_nums":
            num = rng.choice([5, 6, 7])
            if rng.random() < 0.25:
                pool = [rng.randint(1, 60) for _ in range(num)]
                raw_list = pool + [rng.choice(pool)]
                want = sorted(set(raw_list))
                prompt = "把以下数字去重后从小到大排序，用英文逗号分隔：" + "，".join(map(str, raw_list)) + "。只输出结果。"
                ans = ", ".join(map(str, want))
                check = {"items_exact": len(want), "sep": ", ", "ordered_items": [str(x) for x in want],
                         "lines_exact": 1}
            else:
                vals = rng.sample(range(1, 100), num)
                reverse = rng.random() < 0.5
                want = sorted(vals, reverse=reverse)
                order = "从大到小" if reverse else "从小到大"
                prompt = rng.choice([
                    f"把以下数字{order}排序，用英文逗号分隔：" + "、".join(map(str, vals)) + "。只输出结果。",
                    f"请将下列数字按{order}的顺序排列，用空格分隔：" + "，".join(map(str, vals)) + "。",
                    f"排序（{order}）：" + "，".join(map(str, vals)) + "。只输出排序后的数字。",
                ])
                sep = " " if "空格分隔" in prompt else ", "
                ans = sep.join(map(str, want))
                check = {"items_exact": num, "sep": sep, "ordered_items": [str(x) for x in want],
                         "lines_exact": 1}
            fam = "list_sort_nums"
        elif sub == "sort_words":
            num = rng.choice([4, 5, 6])
            ws = rng.sample(SORT_WORDS, num)
            reverse = rng.random() < 0.4
            want = sorted(ws, reverse=reverse)
            sep, desc = rng.choice([(", ", "用英文逗号和空格分隔"), (" ", "用空格分隔"), ("/", "用斜杠“/”分隔")])
            order = "从 Z 到 A" if reverse else "从 A 到 Z"
            templates = [
                f"把以下单词按首字母{order}的顺序排列，{desc}：" + "、".join(ws) + "。只输出排列结果。",
                f"请将下列单词按字母表顺序（{order}）重排，{desc}：" + "，".join(ws) + "。",
                f"给这些单词排序（{order}），{desc}，只输出结果：" + "、".join(ws) + "。",
            ]
            prompt = rng.choice(templates)
            ans = sep.join(want)
            check = {"items_exact": num, "sep": sep, "ordered_items": want, "lines_exact": 1}
            fam = "list_sort_words"
        elif sub == "roman":
            num = rng.choice([x for x in range(2, 400) if x != 7])
            ans = roman(num)
            templates = [
                f"请把数字{num}写成罗马数字，只输出罗马数字。",
                f"用罗马数字表示{num}，不要解释。",
                f"把{num}转换成罗马数字，只输出结果。",
                f"{num}对应的罗马数字是什么？只输出罗马数字。",
                f"请写出{num}的罗马数字写法，不要加说明。",
            ]
            prompt = rng.choice(templates)
            check = {"items": ans, "regex": "[IVXLCDM]+"}
            fam = "list_roman"
        elif sub == "digit_string":
            d = rng.choice([1, 2, 3, 4, 5, 6, 8, 9])
            num = rng.choice([3, 4, 5, 6, 7, 8])
            ans = str(d) * num
            templates = [
                f"请输出由{num}个{d}组成的字符串，不要空格、引号或其他内容。",
                f"把数字{d}连续写{num}遍，只输出这个字符串。",
                f"请只输出{num}个{d}连在一起的结果。",
            ]
            prompt = rng.choice(templates)
            check = {"items": ans, "regex": f"{d}{{{num}}}"}
            fam = "list_digit_string"
        else:  # letter_words
            letter = rng.choice(list(LETTER_WORDS))
            num = rng.choice([3, 4, 5])
            words = rng.sample(LETTER_WORDS[letter], num)
            templates = [
                f"请写出{num}个以字母“{letter}”开头的英文单词，每行一个，只输出小写单词。",
                f"列出{num}个以“{letter}”开头的英语单词，每行一个，不要编号和解释。",
                f"请用{num}行写出以字母“{letter}”开头的小写英文单词，每行一个。",
            ]
            prompt = rng.choice(templates)
            ans = "\n".join(words)
            check = {"lines_exact": num, "line_item_regex": rf"{letter}[a-z]+", "line_items_unique": True,
                     "plain_lines": True}
            fam = "list_letter_words"
        if b.add(prompt, ans, "list", check, family=fam):
            got += 1
    return got


# ---------------------------------------------------------------------------
# Generators: charset / literal transforms
# ---------------------------------------------------------------------------
SENTENCES_EN = [
    "The early bird catches the worm.",
    "Practice makes perfect.",
    "Small steps lead to big changes.",
    "Reading opens a new world.",
    "Kind words cost nothing.",
    "Health is more important than wealth.",
    "A good plan saves time.",
    "Teamwork makes hard tasks easier.",
    "Clean water is precious.",
    "Slow and steady wins the race.",
    "Every mistake is a chance to learn.",
    "Save energy for the next generation.",
    "A calm mind makes better choices.",
    "Hard work brings good results.",
    "Keep your desk tidy and your mind clear.",
    "Time is more valuable than money.",
    "A short walk clears the mind.",
    "Good sleep improves memory.",
    "Kindness begins with small actions.",
    "Clean air is a shared treasure.",
    "A tidy room helps you focus.",
    "Learning never stops.",
    "Every small step counts.",
    "Patience is a quiet strength.",
    "Books open doors to new ideas.",
    "Fresh food tastes better.",
    "Save water and save life.",
    "A friend in need is a friend indeed.",
    "Hard today, easy tomorrow.",
    "Listening is half of talking.",
    "Small habits shape a strong life.",
    "Mistakes help us grow.",
    "Plan first, act second.",
    "Rest is part of the work.",
    "Words matter more than you think.",
]
LITERALS = [
    "青柠-2027", "A1-B2-C3", "abc_123", "夏日/海风", "ok!2026", "星火-9号", "Q7-W8-E9", "云朵*2",
    "冬雪#5", "code-2027", "北风_7", "H2O-纯水", "晨光2026", "x9+y4", "海盐-3", "Z1/Z2",
]


def gen_charset(b: Builder, n: int) -> int:
    rng = b.rng
    got = 0
    tries = 0
    while got < n:
        tries += 1
        if tries > n * 120 + 20000:
            raise RuntimeError(f"charset exhausted at {got}/{n}")
        sub = b.pick_sub("charset_case", rng, ["letters", "lower_letters", "alphabet_range", "repeat", "strip_digits", "keep_digits",
             "upper_sentence", "lower_sentence", "title_case", "reverse", "literal", "count_chars", "last_char", "join_words"], weights=[12, 5, 4, 8, 8, 7, 6, 6, 4, 12, 7, 4, 3, 5])
        if sub in ("letters", "lower_letters"):
            num = rng.choice([2, 3, 4, 5])
            letters = rng.sample("ABCDEFGHJKLMNPQRSTUVWXYZ", num)
            if sub == "letters":
                ans = "".join(letters)
                templates = [
                    "请只输出{n}个大写英文字母：{ls}，不要空格和标点。",
                    "按顺序写出{n}个大写字母：{ls}，只输出字母，不要其他内容。",
                    "请把以下字母连写输出（全大写，无空格）：{ls}。",
                    "请只输出这{n}个字母的大写形式：{ls}，不要分隔符。",
                ]
                prompt = rng.choice(templates).format(n=num, ls="、".join(letters))
                check = {"items": ans, "regex": f"[A-Z]{{{num}}}"}
            else:
                ans = "".join(letters).lower()
                templates = [
                    "请把以下字母改为小写并按原顺序连写：{ls}，不要空格。",
                    "将{ls}转成小写后连续输出，不要标点。",
                    "请只输出{ls}的小写形式，字母之间不要留空。",
                ]
                prompt = rng.choice(templates).format(ls="、".join(letters))
                check = {"items": ans, "regex": f"[a-z]{{{num}}}"}
            fam = "charset_letters"
        elif sub == "alphabet_range":
            a = rng.randint(1, 20)
            span = rng.choice([2, 3, 4, 5])
            end_letter = min(26, a + span - 1)
            ans = "".join(chr(ord("A") + i - 1) for i in range(a, end_letter + 1))
            templates = [
                f"请输出字母表中第{a}到第{end_letter}个大写字母，连续写出，不要空格。",
                f"把字母表第{a}位到第{end_letter}位的大写字母依次输出，不要标点。",
                f"从第{a}个大写字母开始，连续写出到第{end_letter}个，只输出字母。",
            ]
            prompt = rng.choice(templates)
            check = {"items": ans, "regex": "[A-Z]+"}
            fam = "charset_alphabet"
        elif sub == "repeat":
            ch = rng.choice(["好", "早", "静", "安", "稳", "笑", "光", "星", "乐", "和", "诚", "善", "7", "9", "*", "=", "#"])
            num = rng.choice([2, 3, 4, 5, 6, 8, 10])
            ans = ch * num
            cls = "字" if CJK_RE.match(ch) else "字符"
            templates = [
                f"请只输出{num}个“{ch}”{cls}，不要加引号、空格或其他内容。",
                f"请连续输出{num}个“{ch}”，只输出结果，不要解释。",
                f"把“{ch}”重复写{num}遍，只输出重复后的内容。",
                f"请输出由{num}个“{ch}”连在一起组成的字符串。",
            ]
            prompt = rng.choice(templates)
            check = {"items": ans}
            fam = "charset_repeat"
        elif sub in ("strip_digits", "keep_digits"):
            letters = rng.sample("abcdefghjkmnpqrstuvwxyz", 3)
            digits = [str(rng.randint(1, 9)) for _ in range(3)]
            mixed = "".join(x + y for x, y in zip(letters, digits))
            if sub == "strip_digits":
                ans = "".join(letters)
                templates = [
                    f"请删除下面字符串中的所有数字，只输出剩下的字母：{mixed}",
                    f"把“{mixed}”里的数字去掉，只输出剩下的字母。",
                    f"下面这串字符中只保留字母，输出保留下来的内容：{mixed}",
                ]
                prompt = rng.choice(templates)
                check = {"items": ans, "regex": "[a-z]+"}
            else:
                ans = "".join(digits)
                templates = [
                    f"请删除下面字符串中的所有字母，只输出剩下的数字：{mixed}",
                    f"把“{mixed}”里的字母去掉，只输出数字。",
                    f"从“{mixed}”中只保留数字并输出，不要其他内容。",
                ]
                prompt = rng.choice(templates)
                check = {"items": ans, "regex": "[0-9]+"}
            fam = "charset_strip"
        elif sub in ("upper_sentence", "lower_sentence", "title_case"):
            sent = rng.choice(SENTENCES_EN)
            if sub == "upper_sentence":
                ans = sent.upper()
                prompt = rng.choice([
                    f"请把下面这句英文全部改成大写字母，只输出改写结果：{sent}",
                    f"将这句英文转为全大写，只输出句子：{sent}",
                    f"把“{sent}”中的字母全部大写后输出，不要解释。",
                ])
                check = {"items": ans, "upper_only": True, "ascii_only": True}
            elif sub == "lower_sentence":
                ans = sent.lower()
                prompt = rng.choice([
                    f"请把下面这句英文全部改成小写字母，只输出改写结果：{sent}",
                    f"将这句英文转为全小写，只输出句子：{sent}",
                    f"把“{sent}”中的字母全部小写后输出，不要解释。",
                ])
                check = {"items": ans, "lower_only": True, "ascii_only": True}
            else:
                ans = sent.title()
                prompt = rng.choice([
                    f"请把下面这句英文改为每个单词首字母大写（其余小写），只输出改写结果：{sent}",
                    f"将“{sent}”按标题格式输出（每个单词首字母大写），不要解释。",
                ])
                check = {"items": ans, "ascii_only": True}
            fam = "charset_case_en"
        elif sub == "reverse":
            if rng.random() < 0.75:
                if rng.random() < 0.6:
                    length = rng.randint(4, 9)
                    alphabet = "ABCDEFGHJKMNPQRSTUVWXYZabcdefghjkmnpqrstuvwxyz23456789"
                    src = "".join(rng.choice(alphabet) for _ in range(length))
                else:
                    zh = rng.sample(["青柠", "星火", "冬雪", "海风", "晨光", "夏雨", "云朵", "山岚", "木棉", "白露"], rng.choice([1, 2]))
                    src = "".join(zh) + str(rng.randint(10, 999))
            else:
                src = rng.choice(["abc123", "Q7w8E9", "2027", "a1b2c3", "青柠2027", "星火9号", "AB12cd", "冬雪05", "hello7"])
            ans = src[::-1]
            templates = [
                f"请把字符串“{src}”倒序输出，不要加空格。",
                f"把“{src}”从后往前写一遍，只输出结果。",
                f"请输出“{src}”的逆序字符串，不要解释。",
                f"将“{src}”倒着写出来，只输出倒序后的内容。",
            ]
            prompt = rng.choice(templates)
            check = {"items": ans}
            fam = "charset_reverse"
        elif sub == "literal":
            if rng.random() < 0.7:
                word = rng.choice(["青柠", "星火", "冬雪", "海风", "晨光", "云朵", "山岚", "木棉", "白露", "远山", "夏雨", "秋实"])
                sep = rng.choice(["-", "_", "/", "*", "#"])
                code = rng.choice(["A1", "B2", "Q7", "Z9", "H2", "X5", "K8", "M3"])
                lit = f"{word}{sep}{code}{rng.randint(1, 9)}"
                if rng.random() < 0.35:
                    lit = f"{code}{sep}{word}{rng.randint(10, 99)}"
            else:
                lit = rng.choice(LITERALS)
            ans = lit
            templates = [
                f"请原样输出这串字符：{lit}",
                f"只输出下面的字符串，不要加引号或空格：{lit}",
                f"请把“{lit}”原样抄写一遍，不要改动任何字符。",
                f"请原封不动地输出：{lit}（不要添加任何说明）",
            ]
            prompt = rng.choice(templates)
            check = {"items": lit}
            fam = "charset_literal"
        elif sub == "count_chars":
            if rng.random() < 0.6:
                word = rng.choice(["春天", "午睡", "散步", "计划", "团队", "健康", "安全", "认真", "复盘", "清单",
                                   "阅读", "日记", "温水", "头盔", "骑行", "志愿", "节约", "环保", "专注", "记录",
                                   "整理", "坚持", "沟通", "运动", "睡眠", "情绪", "目标", "时间", "习惯", "方法",
                                   "效率", "合作", "倾听", "表达", "好奇", "准备", "鼓励", "感谢", "耐心", "细心"])
                ans = str(len(word))
                prompt = rng.choice([
                    f"“{word}”这个词有几个字？只输出数字。",
                    f"请数一数“{word}”共有几个字，只输出数字，不要单位。",
                    f"“{word}”由几个汉字组成？只输出数字。",
                ])
                check = {"items": ans, "regex": "[0-9]+"}
            else:
                word = rng.choice(["apple", "book", "music", "river", "cloud", "smile", "plant", "train", "bread", "table",
                                   "orange", "window", "pencil", "garden", "market", "yellow", "school", "friend",
                                   "summer", "winter", "morning", "evening", "picture", "teacher", "student", "holiday",
                                   "kitchen", "bottle", "bridge", "forest"])
                ans = str(len(word))
                prompt = rng.choice([
                    f"英文单词“{word}”有几个字母？只输出数字。",
                    f"请数一数“{word}”的字母个数，只输出数字。",
                    f"“{word}”这个单词包含多少个字母？只输出数字。",
                ])
                check = {"items": ans, "regex": "[0-9]+"}
            fam = "charset_count"
        elif sub == "last_char":
            word = rng.choice(["apple", "book", "music", "river", "cloud", "smile", "plant", "train", "bread", "table",
                               "orange", "window", "pencil", "garden", "market", "yellow", "school", "friend",
                               "summer", "winter", "morning", "evening", "picture", "teacher", "student", "holiday",
                               "kitchen", "bottle", "bridge", "forest", "candle", "island", "jacket", "ladder"])
            ans = word[-1]
            templates = [
                f"英文单词“{word}”的最后一个字母是什么？只输出这个字母。",
                f"请只输出“{word}”的末字母，不要解释。",
                f"“{word}”以哪个字母结尾？只输出该字母。",
            ]
            prompt = rng.choice(templates)
            check = {"items": ans, "regex": "[a-z]"}
            fam = "charset_last"
        else:  # join_words
            ws = rng.sample(SORT_WORDS, 3)
            ans = "_".join(w.lower() for w in ws)
            prompt = rng.choice([
                f"请把下面三个单词用下划线连接，并全部转为小写：{', '.join(ws)}。只输出结果。",
                f"将“{' '.join(ws)}”改写成小写并用下划线连接的形式，只输出改写结果。",
                f"请输出这三个单词的小写形式，词与词之间用“_”连接：{', '.join(ws)}。",
            ])
            check = {"items": ans, "regex": "[a-z]+_[a-z]+_[a-z]+"}
            fam = "charset_join"
        if b.add(prompt, ans, "charset_case", check, family=fam):
            got += 1
    return got


# ---------------------------------------------------------------------------
# Generators: start / end / contains / forbidden words
# ---------------------------------------------------------------------------
START_PREFIXES = ["建议", "结论：", "可以", "注意：", "提醒：", "简单说，", "先说结论：", "不妨", "最好", "记得"]
END_PHRASES = ["以上仅供参考。", "希望对你有帮助。", "请结合实际情况调整。", "安全第一。", "坚持最重要。",
               "祝你顺利。", "记得量力而行。", "早睡早起精神好。"]
CONTAINS_SENTENCES: list[tuple[str, list[str]]] = [
    ("每天检查门窗能提升居家安全。", ["安全", "检查"]),
    ("做好计划再执行，效率会更高。", ["计划", "执行"]),
    ("团队合作离不开及时沟通。", ["团队", "沟通"]),
    ("坚持适度运动有助于身体健康。", ["健康", "运动"]),
    ("随手关灯和垃圾分类都是环保行为。", ["环保", "垃圾"]),
    ("学习时做好笔记能提高复习效率。", ["笔记", "复习"]),
    ("出门前带好雨具可以避免淋雨。", ["雨具", "避免"]),
    ("开车系好安全带是基本的安全习惯。", ["安全带", "安全"]),
    ("认真倾听能让沟通更顺畅。", ["倾听", "沟通"]),
    ("提前准备能让面试更加从容。", ["准备", "面试"]),
    ("记账能帮助我们看清收支。", ["记账", "收支"]),
    ("规律作息对保持精力很重要。", ["作息", "精力"]),
    ("遇到压力时可以深呼吸放松一下。", ["压力", "深呼吸"]),
    ("把大任务拆成小步骤更容易完成。", ["任务", "步骤"]),
    ("每天坚持阅读能开阔眼界。", ["阅读", "眼界"]),
    ("保护眼睛要控制屏幕使用时间。", ["眼睛", "屏幕"]),
    ("骑车戴头盔能减少受伤风险。", ["头盔", "受伤"]),
    ("厨房用火后要记得关闭燃气阀门。", ["燃气", "关闭"]),
    ("陌生人发来的链接不要随便点击。", ["链接", "点击"]),
    ("旧衣物回收可以减少资源浪费。", ["回收", "浪费"]),
    ("志愿服务既能帮助他人也能提升自己。", ["志愿", "帮助"]),
    ("写日记有助于整理思绪和情绪。", ["日记", "情绪"]),
    ("多喝温水能促进新陈代谢。", ["温水", "代谢"]),
    ("细嚼慢咽有助于消化。", ["细嚼慢咽", "消化"]),
    ("保持好奇让人不断学习新知识。", ["好奇", "学习"]),
    ("用药前应仔细阅读说明书。", ["用药", "说明书"]),
    ("遇到火情要先撤离再报警。", ["撤离", "报警"]),
    ("公共场合要控制音量避免扰民。", ["音量", "扰民"]),
    ("旅行前查好天气能少带不必要的行李。", ["天气", "行李"]),
    ("每天整理背包能节省找东西的时间。", ["整理", "节省"]),
    ("把重要文件备份能减少丢失风险。", ["备份", "丢失"]),
    ("坚持练字可以培养耐心。", ["练字", "耐心"]),
    ("遇到不懂的问题要主动请教。", ["请教", "问题"]),
    ("给手机设好提醒能减少遗忘。", ["提醒", "遗忘"]),
    ("换季时及时增减衣物能预防感冒。", ["衣物", "感冒"]),
    ("写清目标和期限能减少拖延。", ["目标", "期限"]),
    ("做菜时少放盐糖对健康有益。", ["盐糖", "健康"]),
    ("把钱分成几份能帮助控制预算。", ["预算", "控制"]),
    ("读完好书后做点批注印象更深。", ["批注", "印象"]),
    ("参加集体活动能认识新朋友。", ["活动", "朋友"]),
]


def _advice_sentence(rng: random.Random, topic: str) -> tuple[str, str]:
    phrase = rng.choice(ADVICE_BANK[topic])
    prefix = rng.choice(["建议", "可以", "不妨", "记得", "试着", "最好"])
    return prefix + phrase + "。", phrase


def gen_start_end(b: Builder, n: int) -> int:
    rng = b.rng
    got = 0
    tries = 0
    while got < n:
        tries += 1
        if tries > n * 120 + 20000:
            raise RuntimeError(f"start_end exhausted at {got}/{n}")
        sub = b.pick_sub("start_end", rng, ["start", "end", "contains", "forbid", "no_digits", "start_end", "contain_forbid", "long_start_end"], weights=[10, 9, 13, 8, 3, 5, 3, 36])
        if sub == "start":
            topic = rng.choice(list(ADVICE_BANK))
            start = rng.choice(START_PREFIXES)
            sent, _phrase = _advice_sentence(rng, topic)
            # sent already starts with a prefix of its own; strip it to avoid double prefix
            body = sent.split("。", 1)[0]
            for p in ["建议", "可以", "不妨", "记得", "试着", "最好"]:
                if body.startswith(p):
                    body = body[len(p):]
                    break
            ans = start + body + "。"
            limit = even_ceil(len(ans) + rng.choice([0, 2, 4, 6, 8]))
            templates = [
                f"请以“{start}”开头，用一句话给出关于{topic}的建议，不超过{limit}字。",
                f"回答必须从“{start}”开始，写一条{topic}的小建议，不超过{limit}字，只写一行。",
                f"请写一句关于{topic}的话，开头必须是“{start}”，全文最多{limit}字。",
                f"用一句话说说{topic}的做法，以“{start}”开头，限{limit}字以内。",
            ]
            if start.endswith("，"):
                templates = [t for t in templates if "开头必须是" not in t]
            prompt = rng.choice(templates)
            check = {"startswith": start, "len_max": limit, "lines_exact": 1}
            fam = "start_end_start"
        elif sub == "end":
            topic = rng.choice(list(ADVICE_BANK))
            end = rng.choice(END_PHRASES)
            sent, _phrase = _advice_sentence(rng, topic)
            end = end.rstrip("。")
            ans = sent + end + "。"
            limit = even_ceil(len(ans) + rng.choice([0, 2, 4, 6, 8]))
            templates = [
                f"请用一句话给出关于{topic}的建议，并以“{end}。”结尾，不超过{limit}字。",
                f"写一条{topic}的建议，开头之后的内容要连贯，全文必须落在“{end}。”上，最多{limit}字。",
                f"回答最后必须以“{end}。”结尾（结尾之后不能再有任何字符），不超过{limit}字，内容与{topic}有关。",
                f"请说一句{topic}方面的建议，限{limit}字以内，末尾必须是“{end}。”。",
            ]
            prompt = rng.choice(templates)
            check = {"endswith": end + "。", "len_max": limit, "lines_exact": 1}
            fam = "start_end_end"
        elif sub == "contains":
            sent, kws = rng.choice(CONTAINS_SENTENCES)
            ans = sent
            limit = even_ceil(len(sent) + rng.choice([0, 2, 4, 6, 8]))
            if rng.random() < 0.5 and len(kws) >= 2:
                prompt = rng.choice([
                    f"请写一句话，句中必须同时出现“{kws[0]}”和“{kws[1]}”，不超过{limit}字。",
                    f"用一句话回答，要求原样包含“{kws[0]}”“{kws[1]}”两个词，不超过{limit}字。",
                    f"请写一句关于日常习惯的话，必须包含“{kws[0]}”和“{kws[1]}”，限{limit}字以内。",
                ])
                check = {"all_each": kws[:2], "len_max": limit, "lines_exact": 1}
            else:
                w = kws[0]
                prompt = rng.choice([
                    f"请用一句话说明习惯的作用，句中必须包含“{w}”，不超过{limit}字。",
                    f"写一句简短的话，其中必须出现“{w}”两个字，限{limit}字以内。",
                    f"请写一句关于日常生活的建议，必须包含“{w}”，最多{limit}字。",
                ])
                check = {"all": [[w]], "len_max": limit, "lines_exact": 1}
            fam = "start_end_contains"
        elif sub == "forbid":
            topic = rng.choice(list(BENEFIT_BANK))
            b1, b2 = rng.sample(BENEFIT_BANK[topic], 2)
            ans = f"{topic}能{b1}，也能{b2}。"
            fw_list = ["非常", "特别", "超级", "绝对", "十分", "极其", "特别地"]
            cand = [w for w in fw_list if w not in ans]
            fw = rng.choice(cand)
            limit = even_ceil(len(ans) + rng.choice([0, 2, 4, 6]))
            prompt = rng.choice([
                f"请写一句关于{topic}的话，不超过{limit}字，句中不得出现“{fw}”。",
                f"用一句话说明{topic}的好处，限{limit}字以内，不要使用“{fw}”这个词。",
                f"回答不得超过{limit}字，不得出现“{fw}”，内容围绕{topic}。",
            ])
            check = {"not_any": [fw], "len_max": limit, "lines_exact": 1}
            fam = "start_end_forbid"
        elif sub == "no_digits":
            topic = rng.choice(list(ADVICE_BANK))
            sent, _ = _advice_sentence(rng, topic)
            ans = sent
            limit = even_ceil(len(sent) + rng.choice([0, 2, 4, 6]))
            prompt = rng.choice([
                f"请写一句关于{topic}的建议，不超过{limit}字，且不得出现任何数字。",
                f"用一句话说明怎样{topic}，限{limit}字以内，句中不能有数字。",
                f"请给出一条{topic}的建议，最多{limit}字，不要写任何阿拉伯数字。",
            ])
            check = {"no_digits": True, "len_max": limit, "lines_exact": 1}
            fam = "start_end_nodigit"
        elif sub == "start_end":
            topic = rng.choice(list(ADVICE_BANK))
            start = rng.choice([s for s in START_PREFIXES if not s.endswith("，")])
            end = rng.choice(END_PHRASES)
            sent, _ = _advice_sentence(rng, topic)
            body = sent.split("。", 1)[0]
            for p in ["建议", "可以", "不妨", "记得", "试着", "最好"]:
                if body.startswith(p):
                    body = body[len(p):]
                    break
            ans = start + body + "。" + end
            limit = even_ceil(len(ans) + rng.choice([0, 2, 4, 6, 8]))
            prompt = rng.choice([
                f"请写一段简短的话，以“{start}”开头、以“{end}”结尾，内容与{topic}有关，不超过{limit}字。",
                f"回答必须以“{start}”开头，并以“{end}”结尾，全文不超过{limit}字，说说{topic}。",
                f"写一条{topic}的建议：开头用“{start}”，结尾用“{end}”，全文限{limit}字。",
            ])
            check = {"startswith": start, "endswith": end, "len_max": limit, "lines_exact": 1}
            fam = "start_end_both"
        elif sub == "contain_forbid":
            sent, kws = rng.choice(CONTAINS_SENTENCES)
            ans = sent
            if len(kws) < 2:
                continue
            fw_list = ["非常", "特别", "超级", "绝对", "十分", "极其"]
            cand = [w for w in fw_list if w not in sent]
            fw = rng.choice(cand)
            limit = even_ceil(len(sent) + rng.choice([0, 2, 4, 6]))
            prompt = rng.choice([
                f"请写一句话，必须同时包含“{kws[0]}”和“{kws[1]}”，且不得出现“{fw}”，不超过{limit}字。",
                f"用一句话说明一个生活要点，要求包含“{kws[0]}”“{kws[1]}”，不能出现“{fw}”，最多{limit}字。",
                f"请写一句关于安全或健康的话：包含“{kws[0]}”和“{kws[1]}”，不要用“{fw}”，限{limit}字。",
            ])
            check = {"all_each": kws[:2], "not_any": [fw], "len_max": limit, "lines_exact": 1}
            fam = "start_end_contain_forbid"
        elif sub == "long_start_end":
            topic = rng.choice(list(ADVICE_BANK))
            start = rng.choice([s for s in START_PREFIXES if not s.endswith("，")])
            end = rng.choice(END_PHRASES)
            num = rng.choice([3, 4])
            tips = _long_tips(rng, topic, num, lo=15, hi=26)
            if len(tips) < num:
                continue
            ans = start + "".join(tips) + end
            ws = len(re.sub(r"\s", "", ans))
            jb = judge_body_len(ans)
            low = max(50, min(ws, jb) - rng.choice([0, 4, 8, 12]))
            high = max(low + 20, len(ans) + rng.choice([8, 12, 16]))
            prompt = rng.choice([
                f"请写一段{low}到{high}字的话，以“{start}”开头、以“{end}”结尾，内容与{topic}有关，只写一段，不要分行。",
                f"围绕“{topic}”写一段{low}至{high}字的建议，开头必须是“{start}”，结尾必须是“{end}”，不能换行。",
            ])
            check = {"startswith": start, "endswith": end, "len_min": low, "len_max": high, "lines_exact": 1}
            fam = "start_end_long"
        if b.add(prompt, ans, "start_end", check, family=fam):
            got += 1
    return got


# ---------------------------------------------------------------------------
# Generators: word operations / quoted content / simple rewrites
# ---------------------------------------------------------------------------
QUOTE_CONTENT = [
    ("明天上午九点在三楼会议室开会。", "说"), ("记得带上门禁卡和身份证。", "提醒"),
    ("这份方案还需要再修改一版。", "写道"), ("周末一起去爬山吧。", "问"),
    ("请把窗户关好再出门。", "说"), ("报告已经发到你的邮箱了。", "回复"),
    ("下午三点在门口集合。", "通知"), ("别忘了给绿植浇水。", "留言"),
    ("会议改到周四下午两点。", "发来消息"), ("这两本书我都读完了。", "说"),
    ("雨很大，路上注意安全。", "叮嘱"), ("明天的早班车六点出发。", "提醒"),
    ("资料已经整理好放在桌上。", "说"), ("请提前十分钟到达考场。", "通知"),
    ("我们下周一再讨论细节。", "回复"), ("钥匙放在门口的抽屉里。", "留言"),
    ("这次活动的主题是环保。", "宣布"), ("请把表格填完再提交。", "提醒"),
    ("晚饭已经做好了。", "说"), ("外面风大，记得加件外套。", "叮嘱"),
    ("实验数据保存在电脑里。", "说"), ("明天需要上交一份总结。", "通知"),
    ("这道题可以先画图理解。", "写道"), ("图书馆里要保持安静。", "提醒"),
    ("周五下班前把发票交上来。", "说"), ("快递已经放到前台了。", "回复"),
    ("出门前检查一下燃气阀门。", "叮嘱"), ("下午会有重要客人来访。", "通知"),
    ("请把借来的书按时归还。", "提醒"), ("这个故事讲的是坚持。", "说"),
    ("山顶的风景非常开阔。", "写道"), ("他说明天一早出发。", "转述"),
]
BOOK_TITLES = ["小王子", "边城", "城南旧事", "海底两万里", "昆虫记", "草房子", "窗边的小豆豆",
               "夏洛的网", "老人与海", "童年", "稻草人", "宝葫芦的秘密", "呼兰河传", "木偶奇遇记"]
REPLACE_PAIRS = [
    ("我每天坚持跑步。", "跑步", "慢跑"), ("请把这份文件打印两份。", "打印", "复印"),
    ("这个房间看起来很干净。", "干净", "整洁"), ("他昨天去了图书馆。", "图书馆", "阅览室"),
    ("我们下午在公园集合。", "公园", "广场"), ("这件衣服的颜色很好看。", "好看", "漂亮"),
    ("她每天坐公交去上班。", "公交", "地铁"), ("这家店的菜品很新鲜。", "新鲜", "可口"),
    ("老师提醒大家带好文具。", "提醒", "通知"), ("周末我打算去爬山。", "爬山", "徒步"),
    ("他认真检查了每一道题。", "检查", "核对"), ("窗外的小雨下了一整天。", "小雨", "细雨"),
    ("这本书的内容很有意思。", "有意思", "有趣"), ("请大家保持安静。", "安静", "肃静"),
    ("我准备周末去看望外婆。", "看望", "探望"), ("他的字写得非常工整。", "工整", "端正"),
    ("这件事需要大家一起商量。", "商量", "讨论"), ("早晨的空气格外清新。", "清新", "清爽"),
    ("他很快完成了手头的工作。", "很快", "迅速"), ("请把桌上的书整理一下。", "整理", "收拾"),
    ("我们明天上午开一个短会。", "短会", "碰头会"), ("这条小路通往山顶。", "小路", "小径"),
    ("她的声音很轻柔。", "轻柔", "柔和"), ("他仔细地看了说明书。", "仔细", "认真"),
]
PRONOUN_SENTENCES = [
    "我每天早上七点起床。", "我喜欢在安静的午后看书。", "我打算周末去爬山。", "我昨天把报告写完了。",
    "我记得带上了雨伞。", "我想学做几道家常菜。", "我把房间收拾干净了。", "我习惯睡前写几行日记。",
    "我准备报名参加志愿活动。", "我觉得散步能让人放松。", "我常常在公园里慢跑。", "我把重要的文件备份了。",
    "我需要提前十分钟出门。", "我认真检查了一遍清单。", "我给窗台的绿植浇了水。", "我把借来的书还回去了。",
    "我打算今天把计划整理出来。", "我每周都会给家里打一次电话。", "我在路上遇到了一位老同学。", "我把钥匙放进了书包。",
    "我准备周末和朋友一起骑行。", "我在厨房帮忙准备晚饭。", "我把桌面收拾得整整齐齐。", "我每天坚持读二十页书。",
    "我记得给妈妈买了一条围巾。", "我喜欢在雨天听一点轻音乐。", "我把旧衣服整理好送去回收。", "我希望这个月能早睡一些。",
    "我把会议时间写进了日历。", "我在公园里拍了几张花的照片。", "我打算学习做一道新菜。", "我认真听完了整场讲座。",
    "我把今天的待办事项都打勾了。", "我在出发前检查了门窗。", "我给自己定了一个小目标。", "我把零钱放进了储蓄罐。",
    "我今天提前十分钟到了教室。", "我准备把这段经历写进日记。", "我把手机调成了静音。", "我在阳台上种了两盆薄荷。",
]
WORD_FORMS: dict[str, list[str]] = {
    "AABB式": ["高高兴兴", "快快乐乐", "认认真真", "干干净净", "整整齐齐", "明明白白", "清清楚楚", "安安静静",
              "平平安安", "健健康康", "团团圆圆", "简简单单", "仔仔细细", "踏踏实实", "稳稳当当", "顺顺利利",
              "开开心心", "热热闹闹", "亲亲热热", "来来回回", "上上下下", "前前后后", "里里外外", "大大小小",
              "多多少少", "早早晚晚", "进进出出", "说说笑笑", "走走停停", "读读写写"],
    "ABAB式": ["讨论讨论", "研究研究", "学习学习", "活动活动", "休息休息", "整理整理", "检查检查", "考虑考虑",
              "打扫打扫", "收拾收拾", "商量商量", "锻炼锻炼", "体验体验", "了解了解", "交流交流", "准备准备",
              "练习练习", "放松放松", "适应适应", "尝试尝试"],
    "ABB式": ["绿油油", "红彤彤", "亮晶晶", "水汪汪", "乐呵呵", "笑哈哈", "沉甸甸", "轻飘飘", "慢吞吞", "急匆匆",
             "白花花", "黑乎乎", "金灿灿", "静悄悄", "香喷喷", "甜滋滋", "酸溜溜", "热乎乎", "冷冰冰", "软绵绵",
             "硬邦邦", "圆滚滚", "毛茸茸", "光秃秃", "兴冲冲", "气呼呼", "泪汪汪", "汗津津"],
    "AABC式": ["津津有味", "念念不忘", "欣欣向荣", "依依不舍", "源源不断", "默默无闻", "侃侃而谈", "栩栩如生",
              "洋洋得意", "彬彬有礼", "步步为营", "斤斤计较", "心心相印", "闷闷不乐", "滔滔不绝", "娓娓道来",
              "冉冉升起", "翩翩起舞", "恋恋不舍", "愤愤不平"],
    "带数字的成语": ["一心一意", "三心二意", "四面八方", "五颜六色", "七上八下", "九牛一毛", "十全十美", "百发百中",
                     "千军万马", "万无一失", "三言两语", "四通八达", "五湖四海", "六神无主", "七嘴八舌", "八仙过海",
                     "九死一生", "十拿九稳", "百战百胜", "千变万化"],
    "带“心”字的词语": ["用心", "细心", "耐心", "专心", "虚心", "热心", "关心", "开心", "放心", "安心", "信心", "决心",
                        "恒心", "诚心", "真心", "爱心", "责任心", "上进心", "好奇心", "同情心"],
    "描写自然景色的四字词语": ["鸟语花香", "山清水秀", "层峦叠嶂", "波光粼粼", "郁郁葱葱", "秋高气爽", "冰天雪地",
                              "风和日丽", "万紫千红", "湖光山色", "云淡风轻", "细雨绵绵", "硕果累累", "白雪皑皑",
                              "青山绿水", "草长莺飞", "烟波浩渺", "星罗棋布"],
    "形容心情的四字词语": ["心花怒放", "喜出望外", "兴高采烈", "兴致勃勃", "无忧无虑", "心满意足", "忐忑不安",
                          "焦急万分", "闷闷不乐", "垂头丧气", "欣喜若狂", "眉开眼笑", "心平气和", "悠然自得",
                          "乐不可支", "神采飞扬"],
}


def gen_word_ops(b: Builder, n: int) -> int:
    rng = b.rng
    got = 0
    tries = 0
    while got < n:
        tries += 1
        if tries > n * 130 + 20000:
            raise RuntimeError(f"word_ops exhausted at {got}/{n}")
        sub = b.pick_sub("word_ops", rng, ["syn", "ant", "quote", "book", "replace", "pronoun", "forms"], weights=[24, 20, 20, 7, 4, 7, 18])
        if sub in ("syn", "ant"):
            bank = SYN_BANK if sub == "syn" else ANT_BANK
            word = rng.choice(list(bank))
            items = bank[word]
            num = rng.choice([2, 3, 4] if sub == "syn" else [2, 3])
            num = min(num, len(items))
            chosen = rng.sample(items, num)
            sep, desc = rng.choice([("、", "用顿号分隔"), ("，", "用逗号分隔"), (" ", "用空格分隔"), ("/", "用斜杠分隔")])
            kind = "近义词" if sub == "syn" else "反义词"
            if rng.random() < 0.25:
                prompt = rng.choice([
                    f"请写出“{word}”的{num}个{kind}，每行一个，不要编号。",
                    f"给“{word}”找{num}个{kind}，每条单独一行，只输出词语。",
                ])
                ans = "\n".join(chosen)
                check = {"items_exact": num, "sep": "\n", "unique_items": True, "allowed_items": items,
                         "lines_exact": num, "plain_lines": True}
            else:
                prompt = rng.choice([
                    f"请写出“{word}”的{num}个{kind}，{desc}，只输出词语。",
                    f"写出与“{word}”意思相近的{num}个词，{desc}，不要解释。",
                    f"“{word}”的{kind}有哪些？写出{num}个，{desc}。",
                    f"请给“{word}”写出{num}个{kind}，{desc}，只输出结果。",
                ]) if sub == "syn" else rng.choice([
                    f"请写出“{word}”的{num}个{kind}，{desc}，只输出词语。",
                    f"写出与“{word}”意思相反的{num}个词，{desc}，不要解释。",
                    f"“{word}”的{kind}有哪些？写出{num}个，{desc}。",
                    f"请给“{word}”写出{num}个{kind}，{desc}，只输出结果。",
                ])
                ans = sep.join(chosen)
                check = {"items_exact": num, "sep": sep, "unique_items": True, "allowed_items": items,
                         "lines_exact": 1}
            fam = "word_syn" if sub == "syn" else "word_ant"
        elif sub == "quote":
            content, verb = rng.choice(QUOTE_CONTENT)
            name = rng.choice(NAMES)
            if verb in ("说", "问", "通知", "宣布", "叮嘱", "转述"):
                text = f"{name}{verb}：“{content}”"
            elif verb in ("写道", "回复", "留言", "提醒"):
                text = f"{name}{verb}：“{content}”"
            else:
                text = f"{name}发来消息：“{content}”"
            prompt = rng.choice([
                f"请只输出下面句子中引号内的内容：{text}",
                f"下面这句话的引号里写了什么？只输出引号里的内容，不要加引号：{text}",
                f"请把引号内的内容原样抄写出来：{text}",
                f"只保留引号内的文字，其余都不要：{text}",
                f"请输出下面这段话中“”之间的内容，不要解释：{text}",
            ])
            ans = content
            check = {"items": content, "lines_exact": 1}
            fam = "word_quote"
        elif sub == "book":
            title = rng.choice(BOOK_TITLES)
            name = rng.choice(NAMES)
            text = rng.choice([
                f"{name}最近在读《{title}》，觉得很有收获。",
                f"老师在课堂上推荐了《{title}》这本书。",
                f"图书馆新到了一批《{title}》，借阅的人很多。",
            ])
            prompt = rng.choice([
                f"请只输出下面句子中书名号《》内的内容：{text}",
                f"下面这句话提到了哪本书？只输出书名，不要加书名号：{text}",
                f"请把书名号里的内容原样输出：{text}",
            ])
            ans = title
            check = {"items": title, "lines_exact": 1}
            fam = "word_book"
        elif sub == "replace":
            sent, old, new = rng.choice(REPLACE_PAIRS)
            ans = sent.replace(old, new)
            prompt = rng.choice([
                f"请把下面句子中的“{old}”替换成“{new}”，只输出替换后的句子：{sent}",
                f"把“{sent}”里的“{old}”改成“{new}”，其余不变，只输出改写结果。",
                f"请将句子中的“{old}”换成“{new}”并输出整句，不要解释：{sent}",
            ])
            check = {"items": ans, "differs_from": sent}
            fam = "word_replace"
        elif sub == "pronoun":
            sent = rng.choice(PRONOUN_SENTENCES)
            ans = sent.replace("我", "我们")
            prompt = rng.choice([
                f"请把下面句子中的“我”都改成“我们”，其余不变，只输出改写后的句子：{sent}",
                f"将“{sent}”中的第一人称单数改成“我们”，只输出改写结果。",
                f"请把“{sent}”里的“我”换成“我们”，不要解释，只输出句子。",
            ])
            check = {"items": ans, "differs_from": sent}
            fam = "word_pronoun"
        else:  # word forms: AABB / ABAB / ABB / AABC / 数字成语 / 带“心” / 四字词语
            form = rng.choice(list(WORD_FORMS))
            bank = WORD_FORMS[form]
            num = rng.choice([3, 4, 5])
            chosen = rng.sample(bank, num)
            if rng.random() < 0.55:
                sep, desc = rng.choice([("、", "用顿号分隔"), ("，", "用逗号分隔"), (" ", "用空格分隔")])
                prompt = rng.choice([
                    f"请写出{num}个{form}的词语，{desc}，只输出词语。",
                    f"请列出{num}个{form}的词语或成语，{desc}，不要解释。",
                    f"写出{num}个{form}的词语，{desc}，只输出结果。",
                ])
                ans = sep.join(chosen)
                check = {"items_exact": num, "sep": sep, "unique_items": True, "allowed_items": bank,
                         "lines_exact": 1}
            else:
                prompt = rng.choice([
                    f"请写出{num}个{form}的词语，每行一个，不要编号，只输出词语。",
                    f"列出{num}个{form}的词语，每条单独一行，只输出词语。",
                ])
                ans = "\n".join(chosen)
                check = {"lines_exact": num, "items_exact": num, "sep": "\n", "unique_items": True,
                         "allowed_items": bank, "plain_lines": True}
            fam = "word_forms"
        if b.add(prompt, ans, "word_ops", check, family=fam):
            got += 1
    return got


# ---------------------------------------------------------------------------
# Generators: JSON
# ---------------------------------------------------------------------------
JOBS = ["设计师", "教师", "程序员", "医生", "会计", "记者", "工程师", "厨师", "护士", "律师"]
WEATHERS = ["晴", "多云", "小雨", "大雨", "小雪", "雷阵雨"]
RAINY = {"小雨", "大雨", "雷阵雨"}
CITY_TAGS = ["城市", "生活", "旅行", "地理", "家乡", "日常"]
TASK_PHRASES = ["整理房间", "完成周报", "预习新课", "给绿植浇水", "备份文件", "回复邮件", "核对账目", "准备明天的资料"]
REASONS = ["整体完成不错，继续保持。", "还有提升空间，下次更细心。", "基本达到目标，可以再优化。", "做得很好，值得坚持。"]
TITLE_TOPICS = list(ADVICE_BANK.keys())


def jdump(obj: Any, compact: bool = False) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":") if compact else None)


def gen_json(b: Builder, n: int) -> int:
    rng = b.rng
    got = 0
    tries = 0
    while got < n:
        tries += 1
        if tries > n * 130 + 20000:
            raise RuntimeError(f"json exhausted at {got}/{n}")
        sub = b.pick_sub("json_struct", rng, ["obj_basic", "obj_computed", "obj_typed", "obj_array", "plan", "nested", "num_array", "rich"], weights=[10, 16, 4, 16, 6, 4, 8, 28])
        if sub == "obj_basic":
            kind = rng.choices(["person2", "person3", "person4", "city_tags"], weights=[35, 25, 20, 20])[0]
            name = rng.choice(NAMES)
            age = rng.randint(12, 45)
            if kind == "person2":
                obj = {"name": name, "age": age}
                prompt = rng.choice([
                    f"请只输出一个 JSON 对象，包含键 name（字符串）和 age（整数），name 的值为“{name}”，age 的值为 {age}。只输出 JSON。",
                    f"请输出 JSON：name 为“{name}”，age 为 {age}（整数）。不要使用代码块或额外文字。",
                    f"把“{name}，{age}岁”整理成 JSON 对象，键为 name 和 age，值分别为字符串和整数。只输出 JSON。",
                    f"只输出一个 JSON 对象，字段 name（字符串）和 age（整数）；name=“{name}”，age={age}。",
                ])
                schema = {"type": "object", "exact_keys": True, "keys": {
                    "name": {"type": "str", "equals": name}, "age": {"type": "int", "equals": age}}}
            elif kind == "person3":
                city = rng.choice(CITIES)
                job = rng.choice(JOBS)
                obj = {"name": name, "city": city, "job": job}
                prompt = rng.choice([
                    f"请只输出一个 JSON 对象，包含 name（字符串）、city（字符串）、job（字符串）三个键；值依次为“{name}”“{city}”“{job}”。只输出 JSON。",
                    f"用 JSON 表示一个人的信息：姓名{name}，所在城市{city}，职业{job}。键名用 name、city、job，不要解释。",
                    f"请输出一个只用 name、city、job 三个键的 JSON 对象，值分别为“{name}”“{city}”“{job}”。",
                ])
                schema = {"type": "object", "exact_keys": True, "keys": {
                    "name": {"type": "str", "equals": name}, "city": {"type": "str", "equals": city},
                    "job": {"type": "str", "equals": job}}}
            elif kind == "person4":
                city = rng.choice(CITIES)
                job = rng.choice(JOBS)
                obj = {"name": name, "age": age, "city": city, "job": job}
                prompt = rng.choice([
                    f"请只输出一个 JSON 对象，包含 name、age、city、job 四个键，类型依次为字符串、整数、字符串、字符串；值依次为“{name}”、{age}、“{city}”、“{job}”。只输出 JSON。",
                    f"把以下信息写成 JSON 对象（只用 name、age、city、job 四个键）：{name}，{age}岁，住在{city}，职业是{job}。",
                ])
                schema = {"type": "object", "exact_keys": True, "keys": {
                    "name": {"type": "str", "equals": name}, "age": {"type": "int", "equals": age},
                    "city": {"type": "str", "equals": city}, "job": {"type": "str", "equals": job}}}
            else:
                city, province = rng.choice(CITY_PROVINCE)
                tags = rng.sample(CITY_TAGS, 2)
                obj = {"city": city, "province": province, "tags": tags}
                prompt = rng.choice([
                    f"请只输出一个 JSON 对象，包含 city（字符串）、province（字符串）、tags（字符串数组，恰好2项）三个键；city 为“{city}”，province 为“{province}”，tags 依次为“{tags[0]}”“{tags[1]}”。只输出 JSON。",
                    f"用 JSON 表示：城市{city}，省份{province}，标签为{tags[0]}和{tags[1]}（数组，2项）。键名用 city、province、tags，不要解释。",
                ])
                schema = {"type": "object", "exact_keys": True, "keys": {
                    "city": {"type": "str", "equals": city}, "province": {"type": "str", "equals": province},
                    "tags": {"type": "array", "length": 2, "items": {"type": "str"}, "equals": tags}}}
            ans = jdump(obj)
            check = {"json_schema": schema, "json_equal": obj}
            fam = "json_obj_basic"
        elif sub == "obj_computed":
            kind = rng.choices(["passed", "price", "arith", "arith_diff", "weather"], weights=[20, 22, 22, 16, 20])[0]
            if kind == "passed":
                name = rng.choice(NAMES)
                score = rng.randint(30, 100)
                passed = score >= 60
                obj = {"name": name, "score": score, "passed": passed}
                prompt = rng.choice([
                    f"请只输出一个 JSON 对象，只包含 name（字符串）、score（整数）、passed（布尔值）三个键；name 为“{name}”，score 为 {score}，passed 表示是否及格（60分及以上为 true，否则为 false）。",
                    f"某同学叫{name}，考了{score}分。请用 JSON 输出 name、score、passed 三个键，passed 为布尔值（60分及以上及格）。只输出 JSON。",
                ])
                schema = {"type": "object", "exact_keys": True, "keys": {
                    "name": {"type": "str", "equals": name}, "score": {"type": "int", "equals": score},
                    "passed": {"type": "bool", "equals": passed}}}
            elif kind == "price":
                item = rng.choice(["笔记本", "铅笔盒", "水杯", "台灯", "书包", "雨伞", "围巾", "保温杯"])
                price = rng.randint(3, 99)
                count = rng.randint(2, 9)
                total = price * count
                obj = {"item": item, "price": price, "count": count, "total": total}
                prompt = rng.choice([
                    f"请只输出一个 JSON 对象，只包含 item（字符串）、price（整数）、count（整数）、total（整数）四个键；item 为“{item}”，price 为 {price}，count 为 {count}，total 为 price 与 count 的乘积。",
                    f"买了{count}个{item}，每个{price}元。请用 JSON 输出 item、price、count、total 四个键（total 为总价），只输出 JSON。",
                ])
                schema = {"type": "object", "exact_keys": True, "keys": {
                    "item": {"type": "str", "equals": item}, "price": {"type": "int", "equals": price},
                    "count": {"type": "int", "equals": count}, "total": {"type": "int", "equals": total}}}
            elif kind == "arith":
                a = rng.randint(2, 30)
                bb = rng.randint(2, 30)
                obj = {"a": a, "b": bb, "sum": a + bb, "product": a * bb}
                prompt = rng.choice([
                    f"请只输出一个 JSON 对象，只包含 a、b、sum、product 四个整数键。a 为 {a}，b 为 {bb}，sum 为两数之和，product 为两数之积。",
                    f"已知 a={a}，b={bb}。用 JSON 输出 a、b、sum、product 四个键，sum=a+b，product=a×b，只输出 JSON。",
                ])
                schema = {"type": "object", "exact_keys": True, "keys": {
                    "a": {"type": "int", "equals": a}, "b": {"type": "int", "equals": bb},
                    "sum": {"type": "int", "equals": a + bb}, "product": {"type": "int", "equals": a * bb}}}
            elif kind == "arith_diff":
                a = rng.randint(10, 50)
                bb = rng.randint(1, a - 1)
                obj = {"a": a, "b": bb, "sum": a + bb, "difference": a - bb}
                prompt = rng.choice([
                    f"请只输出一个 JSON 对象，只包含 a、b、sum、difference 四个整数键。a 为 {a}，b 为 {bb}，sum 为两数之和，difference 为 a 减 b 的差。",
                    f"已知 a={a}，b={bb}。用 JSON 输出 a、b、sum、difference（a-b）四个键，只输出 JSON。",
                ])
                schema = {"type": "object", "exact_keys": True, "keys": {
                    "a": {"type": "int", "equals": a}, "b": {"type": "int", "equals": bb},
                    "sum": {"type": "int", "equals": a + bb}, "difference": {"type": "int", "equals": a - bb}}}
            else:
                city = rng.choice(CITIES)
                weather = rng.choice(WEATHERS)
                temp = rng.randint(0, 35)
                umbrella = weather in RAINY
                obj = {"city": city, "weather": weather, "temperature": temp, "umbrella": umbrella}
                prompt = rng.choice([
                    f"请只输出一个 JSON 对象，只包含 city（字符串）、weather（字符串）、temperature（整数）、umbrella（布尔值）四个键；city 为“{city}”，weather 为“{weather}”，temperature 为 {temp}，umbrella 表示是否需要带伞（下雨天气为 true，其余为 false）。",
                    f"明天{city}{weather}，气温{temp}℃。请用 JSON 输出 city、weather、temperature、umbrella 四个键，umbrella 表示下雨天是否需要带伞。只输出 JSON。",
                ])
                schema = {"type": "object", "exact_keys": True, "keys": {
                    "city": {"type": "str", "equals": city}, "weather": {"type": "str", "equals": weather},
                    "temperature": {"type": "int", "equals": temp}, "umbrella": {"type": "bool", "equals": umbrella}}}
            ans = jdump(obj)
            check = {"json_schema": schema, "json_equal": obj}
            fam = "json_obj_computed"
        elif sub == "obj_typed":
            kind = rng.choices(["task", "status", "response"], weights=[45, 25, 30])[0]
            if kind == "task":
                task = rng.choice(TASK_PHRASES)
                done = rng.random() < 0.5
                count = rng.randint(1, 5)
                obj = {"task": task, "done": done, "count": count, "remark": None}
                prompt = rng.choice([
                    f"请只输出一个 JSON 对象，包含且仅包含 task（字符串）、done（布尔值）、count（整数）、remark（null）四个键；task 为“{task}”，done 为 {'true' if done else 'false'}，count 为 {count}，remark 的值为 null。",
                    f"用 JSON 记录任务：任务名“{task}”，是否完成 {'true' if done else 'false'}，数量 {count}，备注为 null。键名依次为 task、done、count、remark，只输出 JSON。",
                ])
                schema = {"type": "object", "exact_keys": True, "keys": {
                    "task": {"type": "str", "equals": task}, "done": {"type": "bool", "equals": done},
                    "count": {"type": "int", "equals": count}, "remark": {"type": "null"}}}
            elif kind == "status":
                name = rng.choice(NAMES)
                level = rng.randint(1, 5)
                active = rng.random() < 0.7
                obj = {"name": name, "level": level, "active": active}
                prompt = rng.choice([
                    f"请只输出一个 JSON 对象，只包含 name（字符串）、level（整数）、active（布尔值）三个键；name 为“{name}”，level 为 {level}，active 为 {'true' if active else 'false'}。",
                    f"用 JSON 表示账户状态：用户{name}，等级{level}，是否启用 {'true' if active else 'false'}。键名用 name、level、active，只输出 JSON。",
                ])
                schema = {"type": "object", "exact_keys": True, "keys": {
                    "name": {"type": "str", "equals": name}, "level": {"type": "int", "equals": level},
                    "active": {"type": "bool", "equals": active}}}
            else:
                ok = rng.random() < 0.6
                if ok:
                    code, message = 200, "保存成功"
                else:
                    code, message = rng.choice([(404, "未找到该记录"), (500, "服务暂时不可用"), (403, "没有访问权限")])
                obj = {"ok": ok, "code": code, "message": message}
                prompt = rng.choice([
                    f"请只输出一个 JSON 对象，只包含 ok（布尔值）、code（整数）、message（字符串）三个键；ok 为 {'true' if ok else 'false'}，code 为 {code}，message 为“{message}”。",
                    f"接口返回：success={ok}，code={code}，message={message}。请用 JSON 输出 ok、code、message 三个键，只输出 JSON。",
                ])
                schema = {"type": "object", "exact_keys": True, "keys": {
                    "ok": {"type": "bool", "equals": ok}, "code": {"type": "int", "equals": code},
                    "message": {"type": "str", "equals": message}}}
            ans = jdump(obj)
            check = {"json_schema": schema, "json_equal": obj}
            fam = "json_obj_typed"
        elif sub == "obj_array":
            kind = rng.choices(["title_tips", "topic_items", "answer_steps", "score_reason"], weights=[32, 28, 24, 16])[0]
            if kind == "title_tips":
                topic = rng.choice(TITLE_TOPICS)
                num = rng.choice([3, 4])
                tips = rng.sample(ADVICE_BANK[topic], num)
                title = f"{topic}的{num}条小建议"
                obj = {"title": title, "tips": tips}
                prompt = rng.choice([
                    f"请只输出一个合法的 JSON 对象，不要使用 Markdown 代码块或任何额外文字；对象只能包含 title（字符串）和 tips（字符串数组，恰好{num}项）两个字段。title 为“{title}”，tips 为{num}条围绕“{topic}”的具体做法。",
                    f"用 JSON 输出“{topic}”的建议：只包含 title（字符串，值为“{title}”）和 tips（字符串数组，恰好{num}项）两个字段，只输出 JSON。",
                ])
                schema = {"type": "object", "exact_keys": True, "keys": {
                    "title": {"type": "str", "equals": title},
                    "tips": {"type": "array", "length": num, "items": {"type": "str", "in": ADVICE_BANK[topic]}}}}
                check = {"json_schema": schema}
            elif kind == "topic_items":
                label, unit, items = rng.choice(CATEGORIES)
                num = rng.choice([3, 4, 5])
                chosen = rng.sample(items, num)
                obj = {"topic": label, "items": chosen}
                prompt = rng.choice([
                    f"请只输出一个合法的 JSON 对象，不要使用 Markdown 代码块或任何额外文字；对象只能包含 topic（字符串）和 items（字符串数组，恰好{num}项）两个字段。topic 为“{label}”，items 为{num}{unit}{label}名称。",
                    f"用 JSON 列出{num}{unit}{label}，只包含 topic（值为“{label}”）和 items（字符串数组，恰好{num}项）两个字段，只输出 JSON。",
                ])
                schema = {"type": "object", "exact_keys": True, "keys": {
                    "topic": {"type": "str", "equals": label},
                    "items": {"type": "array", "length": num, "items": {"type": "str", "in": items}}}}
                check = {"json_schema": schema}
            elif kind == "answer_steps":
                topic = rng.choice(TITLE_TOPICS)
                steps = rng.sample(ADVICE_BANK[topic], 3)
                answer = f"可以从几个小习惯开始改善{topic}。"
                obj = {"answer": answer, "steps": steps}
                prompt = rng.choice([
                    f"只输出一个合法的 JSON 对象，不要使用 Markdown 代码块或任何额外文字；对象只能包含 answer（字符串）和 steps（字符串数组，恰好3项）两个字段。answer 用一句话概括如何{topic}，steps 为3条具体做法。",
                    f"请就“如何{topic}”输出 JSON：只包含 answer（字符串）和 steps（字符串数组，恰好3项）两个字段，answer 用一句话概括，steps 列出3条做法。",
                ])
                schema = {"type": "object", "exact_keys": True, "keys": {
                    "answer": {"type": "str", "contains": topic, "min_len": 8},
                    "steps": {"type": "array", "length": 3, "items": {"type": "str", "in": ADVICE_BANK[topic]}}}}
                check = {"json_schema": schema}
            else:
                topic = rng.choice(TITLE_TOPICS)
                score = rng.randint(1, 5)
                reason = rng.choice(REASONS)
                obj = {"score": score, "reason": reason}
                prompt = rng.choice([
                    f"请只输出一个合法的 JSON 对象，不要使用 Markdown 代码块或任何额外文字；对象只能包含 score（1到5的整数）和 reason（字符串，不超过20字）两个字段。请给“{topic}”的执行情况打分 {score} 分并写明理由。",
                    f"用 JSON 评价“{topic}”的执行情况：只包含 score（1到5的整数，值为{score}）和 reason（字符串，不超过20字）两个字段，只输出 JSON。",
                ])
                schema = {"type": "object", "exact_keys": True, "keys": {
                    "score": {"type": "int", "range": [1, 5], "equals": score},
                    "reason": {"type": "str", "max_len": 20}}}
                check = {"json_schema": schema}
            ans = jdump(obj)
            fam = "json_obj_array"
        elif sub == "plan":
            topic = rng.choice(TITLE_TOPICS)
            tasks = rng.sample(ADVICE_BANK[topic], 3)
            obj = {"plan": [{"day": i + 1, "task": t} for i, t in enumerate(tasks)]}
            prompt = rng.choice([
                f"请只输出一个 JSON 对象，不要使用 Markdown 代码块或任何额外文字；对象只能包含 plan 一个字段，plan 是恰好3个对象的数组，每个对象只能包含 day（整数，依次为1、2、3）和 task（字符串）两个字段；task 为围绕“{topic}”的每日安排。",
                f"为“{topic}”制定三天计划。只输出 JSON 对象：只包含 plan 一个字段，plan 是恰好3个对象的数组，每个对象只能包含 day（整数，依次为1、2、3）和 task（字符串），只输出 JSON。",
            ])
            schema = {"type": "object", "exact_keys": True, "keys": {
                "plan": {"type": "array", "length": 3, "items": {"type": "object", "exact_keys": True, "keys": {
                    "day": {"type": "int", "range": [1, 3]},
                    "task": {"type": "str", "in": ADVICE_BANK[topic]}}}}}}
            ans = jdump(obj)
            check = {"json_schema": schema, "json_days": [1, 2, 3]}
            fam = "json_plan"
        elif sub == "nested":
            kind = rng.choices(["user_tags", "order_customer"], weights=[65, 35])[0]
            name = rng.choice(NAMES)
            age = rng.randint(15, 50)
            if kind == "user_tags":
                tags = rng.sample(CITY_TAGS, 2)
                obj = {"user": {"name": name, "age": age}, "tags": tags}
                prompt = rng.choice([
                    f"请只输出一个 JSON 对象，只包含 user 和 tags 两个键；user 是对象，只能包含 name（字符串）和 age（整数），name 为“{name}”，age 为 {age}；tags 是恰好2项的字符串数组，依次为“{tags[0]}”“{tags[1]}”。",
                    f"用嵌套 JSON 表示：user 对象含 name（“{name}”）和 age（{age}），tags 数组含“{tags[0]}”“{tags[1]}”两项。只输出 JSON，不要解释。",
                ])
                schema = {"type": "object", "exact_keys": True, "keys": {
                    "user": {"type": "object", "exact_keys": True, "keys": {
                        "name": {"type": "str", "equals": name}, "age": {"type": "int", "equals": age}}},
                    "tags": {"type": "array", "length": 2, "items": {"type": "str"}, "equals": tags}}}
            else:
                item = rng.choice(["笔记本", "水杯", "台灯", "书包", "雨伞"])
                city = rng.choice(CITIES)
                obj = {"customer": {"name": name, "city": city}, "order": {"item": item, "quantity": rng.randint(1, 5)}}
                qty = obj["order"]["quantity"]
                prompt = rng.choice([
                    f"请只输出一个 JSON 对象，只包含 customer 和 order 两个键；customer 只能包含 name（字符串）和 city（字符串），值分别为“{name}”“{city}”；order 只能包含 item（字符串）和 quantity（整数），值分别为“{item}”和 {qty}。",
                    f"用嵌套 JSON 记录订单：customer 含 name（“{name}”）、city（“{city}”）；order 含 item（“{item}”）、quantity（{qty}）。只输出 JSON。",
                ])
                schema = {"type": "object", "exact_keys": True, "keys": {
                    "customer": {"type": "object", "exact_keys": True, "keys": {
                        "name": {"type": "str", "equals": name}, "city": {"type": "str", "equals": city}}},
                    "order": {"type": "object", "exact_keys": True, "keys": {
                        "item": {"type": "str", "equals": item}, "quantity": {"type": "int", "equals": qty}}}}}
            ans = jdump(obj)
            check = {"json_schema": schema, "json_equal": obj}
            fam = "json_nested"
        elif sub == "num_array":
            kind = rng.choices(["squares", "evens_filter", "unique_sort", "add", "minmaxsum", "range", "sort_strings"],
                               weights=[18, 18, 16, 14, 14, 4, 16])[0]
            if kind == "squares":
                nums = rng.sample(range(1, 16), rng.choice([3, 4, 5]))
                want = [x * x for x in nums]
                obj = want
                compact = rng.random() < 0.4
                prompt = rng.choice([
                    f"请只输出一个 JSON 数组，元素为数组 {nums} 中每个数的平方，不要解释。",
                    f"把数组 {nums} 的每个元素平方，只输出 JSON 数组。",
                    f"计算数组 {nums} 各元素的平方，结果用 JSON 数组表示，只输出数组。",
                ])
                if compact:
                    prompt = prompt[:-1] + "，数组内不要有空格。"
                check = {"json_equal": want, "json_compact": True} if compact else {"json_equal": want}
            elif kind == "evens_filter":
                nums = rng.sample(range(1, 40), rng.choice([6, 7, 8]))
                if sum(1 for x in nums if x % 2 == 0) < 2:
                    continue
                want = [x for x in nums if x % 2 == 0]
                obj = want
                prompt = rng.choice([
                    f"请从数组 {nums} 中筛出所有偶数，用 JSON 数组表示，只输出数组。",
                    f"只保留数组 {nums} 中的偶数，结果只输出 JSON 数组。",
                    f"把数组 {nums} 里的偶数挑出来，按原顺序组成 JSON 数组，不要解释。",
                ])
                check = {"json_equal": want}
            elif kind == "unique_sort":
                pool = rng.sample(range(1, 30), 5)
                nums = pool + rng.sample(pool, 2)
                rng.shuffle(nums)
                want = sorted(set(nums))
                obj = want
                prompt = rng.choice([
                    f"请将数组 {nums} 去重并从小到大排序，只输出 JSON 数组。",
                    f"把数组 {nums} 中的重复数字去掉，再按升序排列，结果用 JSON 数组表示。",
                    f"对数组 {nums} 去重后升序排列，只输出结果数组。",
                ])
                check = {"json_equal": want}
            elif kind == "add":
                nums = rng.sample(range(1, 40), rng.choice([3, 4, 5]))
                delta = rng.choice([2, 3, 5, 10])
                want = [x + delta for x in nums]
                obj = want
                prompt = rng.choice([
                    f"请把数组 {nums} 中每个元素都加 {delta}，只输出 JSON 数组。",
                    f"数组 {nums} 的每个数都增加 {delta}，结果用 JSON 数组表示。",
                ])
                check = {"json_equal": want}
            elif kind == "minmaxsum":
                nums = rng.sample(range(1, 60), rng.choice([4, 5, 6]))
                want = {"sum": sum(nums), "min": min(nums), "max": max(nums)}
                obj = want
                prompt = rng.choice([
                    f"请只输出一个 JSON 对象，包含 sum、min、max 三个整数键，值分别为数组 {nums} 的总和、最小值和最大值。",
                    f"用 JSON 对象表示数组 {nums} 的 sum、min、max，只输出 JSON。",
                ])
                schema = {"type": "object", "exact_keys": True, "keys": {
                    "sum": {"type": "int", "equals": want["sum"]}, "min": {"type": "int", "equals": want["min"]},
                    "max": {"type": "int", "equals": want["max"]}}}
                check = {"json_schema": schema, "json_equal": want}
            elif kind == "range":
                a = rng.randint(1, 15)
                length = rng.choice([3, 4, 5, 6])
                want = list(range(a, a + length))
                obj = want
                compact = True
                prompt = rng.choice([
                    f"请输出一个 JSON 数组，内容为从 {a} 到 {a + length - 1} 的连续整数，数组内不要有空格。",
                    f"把从 {a} 开始的 {length} 个连续整数写成 JSON 数组，只输出数组，不要空格。",
                ])
                check = {"json_equal": want, "json_compact": True, "json_no_space": True}
            else:
                ws = rng.sample(SORT_WORDS, rng.choice([4, 5]))
                want = sorted(ws)
                obj = want
                prompt = rng.choice([
                    f"请把以下单词按字母顺序排序，并用 JSON 字符串数组输出：{', '.join(ws)}。只输出数组。",
                    f"将 {ws} 按字母表顺序排列，只输出 JSON 数组。",
                ])
                check = {"json_equal": want}
            ans = jdump(obj, compact=(kind == "range"))
            fam = "json_num_array"
        else:  # rich JSON: order / profile / article / schedule
            kind = rng.choices(["order", "profile", "article", "schedule"], weights=[32, 26, 22, 20])[0]
            if kind == "order":
                name = rng.choice(NAMES)
                city = rng.choice(CITIES)
                catalog = [("笔记本", 12), ("水杯", 35), ("台灯", 89), ("书包", 129), ("雨伞", 28), ("围巾", 59),
                           ("铅笔盒", 25), ("保温杯", 69)]
                chosen = rng.sample(catalog, rng.choice([2, 3]))
                items = [{"name": item, "count": rng.randint(1, 4), "price": price} for item, price in chosen]
                total = sum(x["count"] * x["price"] for x in items)
                oid = f"DD{rng.randint(100000, 999999)}"
                obj = {"order_id": oid, "customer": {"name": name, "city": city}, "items": items,
                       "total": total, "remark": None}
                item_desc = "；".join(f"name 为“{x['name']}”、count 为 {x['count']}、price 为 {x['price']}" for x in items)
                prompt = rng.choice([
                    f"请只输出一个 JSON 对象，不要使用 Markdown 代码块或任何额外文字。对象只能包含 order_id（字符串）、customer（对象，只能含 name、city 两个字符串键）、items（对象数组，恰好{len(items)}项，每项只能含 name（字符串）、count（整数）、price（整数））、total（整数）、remark（null）五个键。order_id 为“{oid}”，customer 的 name 为“{name}”、city 为“{city}”，items 依次为：{item_desc}；total 为各项 count×price 之和，remark 为 null。",
                    f"把下面订单整理成 JSON 对象（只输出 JSON）：订单号 {oid}，客户 {name}（{city}），商品明细为 {item_desc}，total 为总价（count×price 求和），remark 为 null。键名用 order_id、customer、items、total、remark。",
                ])
                schema = {"type": "object", "exact_keys": True, "keys": {
                    "order_id": {"type": "str", "equals": oid},
                    "customer": {"type": "object", "exact_keys": True, "keys": {
                        "name": {"type": "str", "equals": name}, "city": {"type": "str", "equals": city}}},
                    "items": {"type": "array", "length": len(items), "items": {
                        "type": "object", "exact_keys": True, "keys": {
                            "name": {"type": "str"}, "count": {"type": "int"}, "price": {"type": "int"}}},
                        "equals": items},
                    "total": {"type": "int", "equals": total}, "remark": {"type": "null"}}}
                ans = jdump(obj)
                check = {"json_schema": schema, "json_equal": obj}
            elif kind == "profile":
                name = rng.choice(NAMES)
                age = rng.randint(18, 45)
                city = rng.choice(CITIES)
                skills = rng.sample(["沟通", "写作", "设计", "编程", "英语", "摄影", "数据分析", "演讲", "绘画", "剪辑"], 3)
                active = rng.random() < 0.7
                obj = {"user": {"name": name, "age": age, "city": city}, "skills": skills, "active": active}
                prompt = rng.choice([
                    f"请只输出一个 JSON 对象，不要使用 Markdown 代码块或任何额外文字。对象只能包含 user（对象，只能含 name、age、city）、skills（字符串数组，恰好3项）、active（布尔值）三个键。user 的 name 为“{name}”、age 为 {age}、city 为“{city}”，skills 依次为“{skills[0]}”“{skills[1]}”“{skills[2]}”，active 为 {'true' if active else 'false'}。",
                    f"用 JSON 表示一份个人资料（只输出 JSON）：姓名{name}，年龄{age}，城市{city}，技能为{skills[0]}、{skills[1]}、{skills[2]}（数组，3项），active 为 {'true' if active else 'false'}。键名用 user、skills、active。",
                ])
                schema = {"type": "object", "exact_keys": True, "keys": {
                    "user": {"type": "object", "exact_keys": True, "keys": {
                        "name": {"type": "str", "equals": name}, "age": {"type": "int", "equals": age},
                        "city": {"type": "str", "equals": city}}},
                    "skills": {"type": "array", "length": 3, "items": {"type": "str"}, "equals": skills},
                    "active": {"type": "bool", "equals": active}}}
                ans = jdump(obj)
                check = {"json_schema": schema, "json_equal": obj}
            elif kind == "article":
                topic = rng.choice(list(BENEFIT_BANK))
                b1, b2 = rng.sample(BENEFIT_BANK[topic], 2)
                summary = f"{topic}能{b1}，也能{b2}，值得长期坚持。"
                title = f"{topic}的3个好处"
                tags = rng.sample(["生活", "习惯", "健康", "效率", "成长", "实用", "经验", "分享", "日常", "学习"], 3)
                read_time = rng.randint(2, 9)
                obj = {"title": title, "tags": tags, "summary": summary, "read_time": read_time}
                prompt = rng.choice([
                    f"请只输出一个合法的 JSON 对象，不要使用 Markdown 代码块或任何额外文字。对象只能包含 title（字符串）、tags（字符串数组，恰好3项）、summary（字符串，20到40字）、read_time（1到10的整数）四个字段。title 为“{title}”，tags 依次为“{tags[0]}”“{tags[1]}”“{tags[2]}”，summary 用一句话概括{topic}的好处，read_time 为 {read_time}。",
                    f"为“{title}”写一段文章信息 JSON：只包含 title、tags（3项字符串数组）、summary（20到40字，概括{topic}好处）、read_time（整数，值为{read_time}）四个字段，tags 依次为{tags[0]}、{tags[1]}、{tags[2]}。只输出 JSON。",
                ])
                schema = {"type": "object", "exact_keys": True, "keys": {
                    "title": {"type": "str", "equals": title},
                    "tags": {"type": "array", "length": 3, "items": {"type": "str"}, "equals": tags},
                    "summary": {"type": "str", "min_len": 20, "max_len": 40, "contains": topic},
                    "read_time": {"type": "int", "range": [1, 10], "equals": read_time}}}
                ans = jdump(obj)
                check = {"json_schema": schema}
            else:
                day = rng.choice(["周六", "周日", "下周一", "本周六"])
                topic = rng.choice(TITLE_TOPICS)
                acts = rng.sample(ADVICE_BANK[topic], 3)
                times = rng.sample(["08:30", "10:00", "14:00", "16:30", "19:00"], 3)
                times.sort()
                obj = {"day": day, "slots": [{"time": t, "activity": a} for t, a in zip(times, acts)]}
                desc = "；".join(f"time 为“{t}”、activity 为“{a}”" for t, a in zip(times, acts))
                prompt = rng.choice([
                    f"请只输出一个 JSON 对象，不要使用 Markdown 代码块或任何额外文字。对象只能包含 day（字符串）和 slots（对象数组，恰好3项，每项只能含 time（字符串）和 activity（字符串）两个键）两个字段。day 为“{day}”，slots 依次为：{desc}。",
                    f"为“{topic}”安排{day}的三个时段，只输出 JSON 对象：只包含 day 和 slots 两个字段，day 为“{day}”，slots 是恰好3项的对象数组，每项含 time 和 activity；{desc}。",
                ])
                schema = {"type": "object", "exact_keys": True, "keys": {
                    "day": {"type": "str", "equals": day},
                    "slots": {"type": "array", "length": 3, "items": {
                        "type": "object", "exact_keys": True, "keys": {
                            "time": {"type": "str"}, "activity": {"type": "str"}}},
                        "equals": [{"time": t, "activity": a} for t, a in zip(times, acts)]}}}
                ans = jdump(obj)
                check = {"json_schema": schema, "json_equal": obj}
            fam = "json_rich"
        if b.add(prompt, ans, "json_struct", check, family=fam):
            got += 1
    return got


# ---------------------------------------------------------------------------
# Generators: Markdown tables
# ---------------------------------------------------------------------------
def _table_answer(headers: list[str], rows: list[list[str]]) -> str:
    sep = "|" + "|".join(["---"] * len(headers)) + "|"
    lines = ["| " + " | ".join(headers) + " |", sep]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def gen_table(b: Builder, n: int) -> int:
    rng = b.rng
    got = 0
    tries = 0
    while got < n:
        tries += 1
        if tries > n * 120 + 20000:
            raise RuntimeError(f"table exhausted at {got}/{n}")
        schema = rng.choices(TABLE_SCHEMAS, weights=[3 if len(s["headers"]) >= 3 else 1 for s in TABLE_SCHEMAS])[0]
        headers = schema["headers"]
        if rng.random() < 0.55:
            num = min(rng.choice([3, 4, 5, 6]), len(schema["rows"]))
            rows = [list(r) for r in rng.sample(schema["rows"], num)]
            sep = "|" + "|".join(["---"] * len(headers)) + "|"
            what = schema["prompt"].format(n=num)
            ht = "、".join(f"“{h}”" for h in headers)
            templates = [
                f"请用 Markdown 表格完成下面的任务：{what}。表头依次为{ht}，第二行用“{sep}”作分隔线，只输出表格，不要解释。",
                f"请输出一个 Markdown 表格：{what}。表格包含表头{ht}和{num}行数据（数据行在分隔线之后），不要写其他内容。",
                f"请用 Markdown 表格完成：{what}，需要表头{ht}和分隔行，只输出表格。",
                f"请把以下内容整理成 Markdown 表格：{what}；列名依次为{ht}，表头下加“{sep}”分隔线，只输出表格。",
                f"请根据要求生成 Markdown 表格：{what}。表格第一行是表头{ht}，第二行是分隔线，后面恰好{num}行数据，只输出表格。",
                f"用 Markdown 表格展示以下内容：{what}。要求有表头{ht}、分隔线和{num}行数据，不要额外说明。",
            ]
            prompt = rng.choice(templates)
            check = {"table": {"header": headers, "n_rows": num, "allowed": [list(r) for r in schema["rows"]]}}
            fam = "table_open"
        else:
            num = min(rng.choice([2, 3, 4, 5]), len(schema["rows"]))
            rows = [list(r) for r in rng.sample(schema["rows"], num)]
            pairs = "；".join("—".join(r) for r in rows)
            ht = "、".join(f"“{h}”" for h in headers)
            templates = [
                f"请把以下信息整理成 Markdown 表格（表头依次为{ht}）：{pairs}。只输出表格。",
                f"根据下面的对应关系输出 Markdown 表格，第一行是表头{ht}，第二行是分隔线：{pairs}。不要写其他内容。",
                f"请把下面的数据转换为 Markdown 表格，列名依次为{ht}：{pairs}。只输出表格。",
                f"请将下列信息整理成 Markdown 表格，列名依次为{ht}，数据行顺序与题面一致：{pairs}。只输出表格。",
                f"下面是一组{len(headers)}列数据，请输出带表头{ht}和分隔线的 Markdown 表格：{pairs}。",
            ]
            prompt = rng.choice(templates)
            check = {"table": {"header": headers, "n_rows": num, "exact_rows": rows}}
            fam = "table_given"
        ans = _table_answer(headers, rows)
        if b.add(prompt, ans, "table", check, family=fam):
            got += 1
    return got


# ---------------------------------------------------------------------------
# Generators: Markdown formatting (headings, bold, quote, code block)
# ---------------------------------------------------------------------------
MD_SENTENCES = [
    ("每天坚持运动能增强体质。", "运动"), ("认真复盘能帮助我们发现不足。", "复盘"),
    ("提前准备能让面试更从容。", "准备"), ("主动沟通能减少很多误会。", "沟通"),
    ("规律作息对保持精力很重要。", "作息"), ("记账能让我们看清日常收支。", "记账"),
    ("做好笔记能提高复习效率。", "笔记"), ("保护眼睛要控制屏幕使用时间。", "眼睛"),
    ("骑行时戴好头盔能减少受伤风险。", "头盔"), ("遇到压力时深呼吸能让人放松。", "深呼吸"),
    ("把大任务拆成小步骤更容易完成。", "小步骤"), ("每天整理背包能节省找东西的时间。", "整理"),
    ("写日记有助于整理思绪和情绪。", "日记"), ("多喝温水能促进新陈代谢。", "温水"),
    ("垃圾分类能减少环境污染。", "垃圾分类"), ("出门前检查门窗能提升居家安全。", "检查"),
    ("坚持练字可以培养耐心。", "练字"), ("细嚼慢咽有助于消化。", "细嚼慢咽"),
    ("把重要文件备份能减少丢失风险。", "备份"), ("参加志愿活动能认识新朋友。", "志愿"),
    ("旅行前查好天气能少带不必要的行李。", "天气"), ("团队合作能让难题变得更容易。", "团队合作"),
    ("保持好奇让人不断学到新知识。", "好奇"), ("按时吃饭对肠胃更友好。", "按时吃饭"),
    ("睡前放下手机有助于入睡。", "放下手机"), ("换季时及时增减衣物能预防感冒。", "衣物"),
]
MD_TOPICS = [
    ("周末计划", "周末活动"), ("学习清单", "学习习惯"), ("旅行准备", "出发前的准备"),
    ("健康习惯", "健康生活"), ("环保行动", "环保小事"), ("厨房收纳", "厨房整理"),
    ("运动安排", "一周运动"), ("工作待办", "提高效率"), ("阅读计划", "阅读安排"),
    ("居家安全", "安全细节"), ("晨间安排", "晨间习惯"), ("居家清洁", "清洁安排"),
    ("理财记账", "记账习惯"), ("周末菜单", "家常菜"), ("出行清单", "出行准备"),
    ("阅读打卡", "阅读习惯"), ("技能练习", "技能学习"), ("社交活动", "人际往来"),
]
MD_TOPIC_ITEMS = {
    "周末计划": ["去公园散步", "整理房间", "看一场电影", "和朋友吃饭", "读几章书", "去市场买菜"],
    "学习清单": ["先预习新课", "整理课堂笔记", "复习错题", "限时做练习", "朗读十分钟", "总结当天内容"],
    "旅行准备": ["查看天气", "预订车票", "整理行李", "带上证件", "规划路线", "记下紧急电话"],
    "健康习惯": ["早睡半小时", "每天多喝水", "饭后散步", "少吃甜食", "按时吃早餐", "睡前拉伸"],
    "环保行动": ["自带购物袋", "随手关灯", "做好垃圾分类", "双面打印", "自带水杯", "旧物回收"],
    "厨房收纳": ["调料分类摆放", "锅具挂起来", "台面保持清爽", "常用物放顺手处", "定期清理冰箱", "餐具沥干收纳"],
    "运动安排": ["周一快走", "周三慢跑", "周五拉伸", "周末骑行", "每天活动十分钟", "运动后放松"],
    "工作待办": ["列出今日待办", "先做要紧的事", "会议后写纪要", "及时回复消息", "文件及时归档", "下班前复盘"],
    "阅读计划": ["每天读十页", "做简短批注", "记录好句子", "读完写点感想", "固定阅读时段", "和朋友交流"],
    "居家安全": ["出门检查门窗", "燃气用完关阀", "湿手不碰插座", "备好急救包", "熟悉疏散路线", "定期检查电线"],
    "晨间安排": ["起床后喝水", "拉开窗帘", "洗漱整理", "吃好早餐", "列出今日待办", "提前十分钟出门"],
    "居家清洁": ["先整理杂物", "擦拭桌面", "清扫地面", "清理垃圾", "开窗通风", "物品归位"],
    "理财记账": ["记录当天支出", "区分需要和想要", "核对账单", "控制冲动消费", "每周汇总", "设定储蓄目标"],
    "周末菜单": ["番茄炒蛋", "清炒时蔬", "土豆炖牛肉", "紫菜蛋花汤", "凉拌黄瓜", "杂粮米饭"],
    "出行清单": ["身份证件", "手机充电器", "雨伞", "常用药品", "换洗衣物", "行程截图"],
    "阅读打卡": ["读十页书", "摘抄好句", "写下感想", "标注疑问", "分享给朋友", "回顾昨天内容"],
    "技能练习": ["跟教程练习", "拆成小目标", "每天练二十分钟", "记录问题", "请人点评", "周末复盘"],
    "社交活动": ["约朋友散步", "参加读书会", "给家人打电话", "和邻居打招呼", "加入兴趣小组", "主动帮助他人"],
}
CODE_BLOCKS = [
    ("bash", "git status"), ("bash", "python3 -m http.server 8000"), ("bash", "ls -la"),
    ("bash", "mkdir notes"), ("bash", "pwd"), ("bash", "cp report.txt backup/"),
    ("python", "print('hello')"), ("python", "for i in range(3):\n    print(i)"),
    ("python", "numbers = [1, 2, 3]\nprint(sum(numbers))"), ("json", '{"name": "小满", "city": "杭州"}'),
    ("json", '{"task": "复习", "done": true}'), ("sql", "SELECT name FROM students;"),
    ("sql", "SELECT * FROM books WHERE year > 2020;"), ("html", "<h1>读书笔记</h1>"),
    ("yaml", "name: demo\nvalue: 3"), ("text", "第一行\n第二行\n第三行"),
]
MD_EN_WORDS = ["book", "apple", "music", "river", "cloud", "paper", "garden", "window", "pencil", "ticket",
               "summer", "winter", "morning", "evening", "cookie", "bottle", "market", "bridge", "forest", "island"]
MD_EN_DIRS = ["notes", "docs", "backup", "data", "src", "downloads", "photos", "reports"]
MD_EN_FILES = ["report.txt", "notes.md", "data.csv", "config.yml", "test.py", "plan.md", "list.txt", "book.json"]
MD_EN_TABLES = ["students", "books", "orders", "users", "products", "courses", "habits", "records"]


def _md_sentence(rng: random.Random) -> tuple[str, str]:
    if rng.random() < 0.5:
        return rng.choice(MD_SENTENCES)
    topic = rng.choice(list(BENEFIT_BANK))
    b1, b2 = rng.sample(BENEFIT_BANK[topic], 2)
    sent = f"{topic}能{b1}，也能{b2}。"
    word = rng.choice([topic, b1, b2])
    return sent, word


def _md_code_block(rng: random.Random) -> tuple[str, str]:
    if rng.random() < 0.45:
        return rng.choice(CODE_BLOCKS)
    kind = rng.choice(["bash", "python", "sql", "json", "html", "yaml"])
    word = rng.choice(MD_EN_WORDS)
    if kind == "bash":
        cmd = rng.choice([
            f"mkdir {rng.choice(MD_EN_DIRS)}",
            f"cp {rng.choice(MD_EN_FILES)} {rng.choice(MD_EN_DIRS)}/",
            f"echo \"hello {word}\"",
            f"ls -la {rng.choice(MD_EN_DIRS)}",
            f"cat {rng.choice(MD_EN_FILES)}",
            f"python3 -m http.server {rng.choice([8000, 8080, 5000])}",
        ])
        return "bash", cmd
    if kind == "python":
        n = rng.randint(2, 20)
        m = rng.randint(2, 9)
        code = rng.choice([
            f"print({n} + {m})",
            f"x = {n}\nprint(x * {m})",
            f"items = [{n}, {m}]\nprint(sum(items))",
            f"for i in range({n}):\n    print(i)",
        ])
        return "python", code
    if kind == "sql":
        table = rng.choice(MD_EN_TABLES)
        return "sql", rng.choice([
            f"SELECT name FROM {table};",
            f"SELECT * FROM {table} WHERE id = {rng.randint(1, 20)};",
            f"SELECT COUNT(*) FROM {table};",
        ])
    if kind == "json":
        return "json", rng.choice([
            '{"item": "%s", "count": %d}' % (word, rng.randint(1, 9)),
            '{"name": "%s", "done": %s}' % (word, rng.choice(["true", "false"])),
            '{"city": "%s", "score": %d}' % (rng.choice(["Hangzhou", "Chengdu", "Nanjing", "Qingdao"]), rng.randint(60, 100)),
        ])
    if kind == "html":
        return "html", rng.choice([
            f"<h1>{word}</h1>",
            f"<p>{word} and {rng.choice(MD_EN_WORDS)}</p>",
            f"<ul><li>{word}</li><li>{rng.choice(MD_EN_WORDS)}</li></ul>",
        ])
    return "yaml", rng.choice([
        f"name: {word}\ncount: {rng.randint(1, 9)}",
        f"item: {word}\nenabled: {rng.choice(['true', 'false'])}",
        f"city: {rng.choice(['Hangzhou', 'Chengdu', 'Nanjing'])}\nyear: {rng.randint(2020, 2028)}",
    ])


def gen_markdown(b: Builder, n: int) -> int:
    rng = b.rng
    got = 0
    tries = 0
    while got < n:
        tries += 1
        if tries > n * 200 + 30000:
            raise RuntimeError(f"markdown exhausted at {got}/{n}")
        sub = b.pick_sub(
            "markdown", rng,
            ["heading_list", "bold_heading_list", "bold_inline", "blockquote", "code_block", "heading_para", "article"],
            weights=[13, 12, 12, 7, 5, 5, 46],
        )
        if sub in ("heading_list", "bold_heading_list"):
            title, topic = rng.choice(MD_TOPICS)
            items = rng.sample(MD_TOPIC_ITEMS[title], rng.choice([3, 4]))
            level = rng.choice([1, 2, 3])
            if sub == "heading_list":
                title_text = f"{title}"
                ans = "#" * level + " " + title_text + "\n\n" + "\n".join(f"- {x}" for x in items)
                marks = {1: "一级", 2: "二级", 3: "三级"}
                prompt = rng.choice([
                    f"请用 Markdown 输出：先写一个{marks[level]}标题“{title_text}”，空一行后用无序列表写出{len(items)}项{title}内容，每项以“- ”开头。只输出 Markdown，不要额外解释。",
                    f"请输出一段 Markdown：{marks[level]}标题为“{title_text}”，下面用“- ”列出{len(items)}条{title}相关事项，只输出 Markdown。",
                ])
                check = {"heading": [level, title_text], "bullets_exact": len(items),
                         "bullet_items_allowed": items, "contains_text": ["\n\n- "], "lines_exact": 1 + len(items)}
            else:
                ans = "#" * level + " " + f"{title}要点" + "\n\n" + "\n".join(f"- **{x}**" for x in items)
                marks = {1: "一级", 2: "二级", 3: "三级"}
                prompt = rng.choice([
                    f"请用 Markdown 输出：{marks[level]}标题“{title}要点”，空一行后用“- ”列出{len(items)}项，每项内容用 **加粗** 包裹（格式为“- **内容**”）。只输出 Markdown。",
                    f"输出一段 Markdown：标题为{marks[level]}“{title}要点”，下面用无序列表写{len(items)}条并把每条整段加粗，只输出 Markdown。",
                ])
                check = {"heading": [level, f"{title}要点"], "bullets_exact": len(items),
                         "bullet_items_allowed": [f"**{x}**" for x in items], "contains_text": ["\n\n- **"],
                         "lines_exact": 1 + len(items)}
            fam = "md_heading_list" if sub == "heading_list" else "md_bold_list"
        elif sub == "bold_inline":
            sent, word = _md_sentence(rng)
            if sent.count(word) != 1:
                continue
            ans = sent.replace(word, f"**{word}**", 1)
            prompt = rng.choice([
                f"请把下面句子中的“{word}”用 Markdown 加粗（写成 **{word}**），其余原样输出，只输出改写后的句子：{sent}",
                f"用 Markdown 的加粗语法标出“{sent}”里的“{word}”，其他字保持不变，只输出结果。",
                f"请将句子“{sent}”中的“{word}”加粗显示，只输出处理后的句子，不要解释。",
            ])
            check = {"items": ans, "bold_words": [word]}
            fam = "md_bold_inline"
        elif sub == "blockquote":
            sent, _ = _md_sentence(rng)
            ans = "> " + sent
            prompt = rng.choice([
                f"请用 Markdown 引用格式输出这句话（在行首加“> ”）：{sent}",
                f"把下面这句话写成 Markdown 引用块，只输出引用内容：{sent}",
                f"请给下面这句话加上 Markdown 引用符号（行首加“> ”）后输出，只输出结果：{sent}",
            ])
            check = {"quote_block": sent, "lines_exact": 1}
            fam = "md_blockquote"
        elif sub == "code_block":
            lang, body = _md_code_block(rng)
            ans = f"```{lang}\n{body}\n```"
            prompt = rng.choice([
                f"请用 Markdown 代码块输出下面的内容，代码块的语言标记为 {lang}，只输出代码块：{body}",
                f"把下面内容放进 Markdown 代码块（语言标记 {lang}），只输出代码块，不要解释：{body}",
                f"请输出一个语言标记为 {lang} 的 Markdown 代码块，内容为：{body}",
                f"请把下面的内容用 Markdown 代码块包起来（语言为 {lang}），只输出代码块：{body}",
            ])
            check = {"code_block_lang": lang, "code_body": body}
            fam = "md_code_block"
        elif sub == "heading_para":
            title, topic = rng.choice(MD_TOPICS)
            topic = rng.choice(list(BENEFIT_BANK))
            paras = _paragraphs_for(rng, topic)
            ans = f"### {title}的好处\n\n{paras[0]}"
            prompt = rng.choice([
                f"请用 Markdown 输出一个三级标题“{title}的好处”，空一行后写一段说明{topic}好处的话。只输出 Markdown，不要解释。",
                f"请输出一段 Markdown：三级标题“{title}的好处”，下面空一行接一段关于{topic}的文字，只输出 Markdown。",
            ])
            check = {"heading": [3, f"{title}的好处"], "contains_text": ["\n\n"], "lines_exact": 2}
            fam = "md_heading_para"
        else:  # article: heading + 2 paragraphs + bullet list
            title, _topic = rng.choice(MD_TOPICS)
            items = rng.sample(MD_TOPIC_ITEMS[title], rng.choice([3, 4]))
            p1 = (f"{title}能让生活更有条理。先把想做的事情完整地列出来，再按重要程度排出先后顺序："
                  f"重要的先做，零碎的后做。每完成一项就做个标记，这样既能看到进度，也能减少遗漏。")
            p2 = (f"真正执行时，不必追求一次做到完美。可以给自己留出一点灵活时间，累了就休息几分钟，"
                  f"遇到临时变化就及时调整顺序。一天结束时花两分钟回顾，把没做完的事移到下一次的清单里，"
                  f"长期坚持，计划就会越来越贴合自己的节奏。")
            ans = f"# {title}\n\n{p1}\n\n{p2}\n\n" + "\n".join(f"- {x}" for x in items)
            raw = len(ans)
            low = 150
            if len(re.sub(r"\s", "", ans)) < low:
                continue
            high = max(low + 40, raw + rng.choice([8, 12, 16]))
            items_text = "；".join(items)
            prompt = rng.choice([
                f"请用 Markdown 写一篇短文：一级标题为“{title}”，空一行后写两段话，最后用无序列表列出以下{len(items)}项：{items_text}。每条以“- ”开头。全文不少于{low}字且不超过{high}字，只输出 Markdown，不要额外解释。",
                f"请输出一篇简短的 Markdown 短文：一级标题“{title}”，下面两段文字（两段之间空一行），最后是{len(items)}条以“- ”开头的列表项，内容依次为：{items_text}。全文在{low}到{high}字之间，只输出 Markdown。",
                f"以“{title}”为题写一段 Markdown：一级标题、两段正文、一个无序列表（{len(items)}项，依次为{items_text}），全文不少于{low}字、不超过{high}字，只输出 Markdown。",
            ])
            check = {"heading": [1, title], "paragraphs_exact": 4, "bullets_exact": len(items),
                     "bullet_items_allowed": items, "contains_text": ["\n\n- "], "len_min": low, "len_max": high}
            fam = "md_article"
        if b.add(prompt, ans, "markdown", check, family=fam):
            got += 1
    return got


# ---------------------------------------------------------------------------
# Data for multi-constraint / rewrite / extract / refusal tasks
# ---------------------------------------------------------------------------
COMPARE_PAIRS = [
    ("步行", "骑行", "门槛低，随处可走", "速度快，省时省力"),
    ("线上购物", "线下购物", "选择多，送货上门", "能试穿，当场拿走"),
    ("电子书", "纸质书", "携带方便，容量大", "手感好，便于批注"),
    ("公交", "地铁", "线路多，站点密", "速度快，不堵车"),
    ("自己做饭", "点外卖", "省钱，油盐可控", "省时，选择多样"),
    ("爬山", "游泳", "亲近自然，视野开阔", "全身锻炼，保护关节"),
    ("写笔记", "拍照记录", "记得牢，便于整理", "速度快，留存直观"),
    ("现金", "移动支付", "不依赖网络", "便捷，可查记录"),
    ("租房", "买房", "灵活，压力小", "稳定，可积累资产"),
    ("自习室", "图书馆", "离得近，时间灵活", "资源多，氛围安静"),
    ("线上会议", "线下会议", "省路程，易组织", "沟通充分，便于互动"),
    ("跑步机", "户外跑步", "不受天气影响", "空气好，风景多"),
    ("背单词软件", "纸质单词书", "方便复习，有发音", "可做标记，少干扰"),
    ("自行车", "电动车", "锻炼身体，停放方便", "速度较快，省力"),
    ("公园", "商场", "空气好，能散步", "店铺多，可购物"),
]

COMPRESS_PAIRS: list[tuple[str, str, list[list[str]]]] = [
    ("我们班打算在这个周六上午去城郊的湿地公园开展一次捡垃圾的志愿活动。", "周六去湿地公园捡垃圾", [["周六"], ["湿地公园"], ["垃圾"]]),
    ("因为今天早上的雨下得特别大，所以学校决定把原定在操场的升旗仪式改到礼堂举行。", "大雨，升旗改到礼堂", [["雨"], ["升旗"], ["礼堂"]]),
    ("这家新开的面馆不仅分量足，而且汤底味道浓郁，价格也比附近几家便宜。", "新面馆分量足、汤浓、便宜", [["面馆"], ["分量"], ["便宜"]]),
    ("他每天下班后都会先到菜市场买些新鲜蔬菜，再回家给家人做一顿简单的晚饭。", "他下班买菜回家做晚饭", [["下班"], ["买菜"], ["晚饭"]]),
    ("为了准备下周的数学测验，我打算把错题重新做一遍，并把不会的知识点整理到笔记本上。", "重做错题，整理知识点", [["错题"], ["整理"], ["知识点"]]),
    ("小区新安装了一批健身器材，晚上散步的居民明显多了，大家见面聊天的机会也多了起来。", "小区装健身器材，散步的人多了", [["健身器材"], ["散步"], ["多了"]]),
    ("图书馆规定，借阅的图书如果在三十天内没有归还，就需要按每天一角钱的标准缴纳逾期费用。", "图书30天内未还，每天罚一角", [["图书"], ["30天"], ["一角"]]),
    ("妈妈把买回来的蔬菜分门别类放进保鲜盒，又在盒盖上贴了日期，这样就不容易放坏。", "蔬菜分盒贴日期，不易放坏", [["蔬菜"], ["日期"], ["放坏"]]),
    ("这次社区组织的旧衣物回收活动持续两天，居民可以把干净的旧衣服送到居委会门口。", "旧衣回收两天，送到居委会", [["旧衣"], ["两天"], ["居委会"]]),
    ("他原本计划坐地铁去机场，但出门时发现忘带身份证，只好返回家取，差点误了航班。", "忘带身份证回家取，差点误机", [["身份证"], ["回家"], ["误机"]]),
    ("老师在班会上提醒大家，写完作文后要先自己读一遍，检查有没有错别字和不通顺的句子。", "作文写完先检查错别字", [["作文"], ["检查"], ["错别字"]]),
    ("为了减少一次性塑料制品的使用，这家奶茶店推出了自带杯优惠，顾客带杯子可以减两元。", "自带杯买奶茶减两元", [["自带杯"], ["奶茶"], ["两元"]]),
    ("周末的社区义诊吸引了不少老人，医生们免费测量血压，还讲解了日常用药的注意事项。", "社区义诊免费测血压，讲用药", [["义诊"], ["血压"], ["用药"]]),
    ("公司决定把每周五下午设为分享时间，员工可以轮流介绍最近读到的好书或学到的新技能。", "周五下午轮流分享好书技能", [["周五"], ["分享"], ["好书"]]),
    ("我们把旅行路线做了调整，先到山顶看日出，再下山逛古镇，最后在湖边住一晚。", "先山顶看日出，再逛古镇湖边住", [["山顶"], ["古镇"], ["湖边"]]),
    ("这本书讲述了一个年轻人在陌生城市里一边打工一边学习的经历，文字朴实却很打动人。", "年轻人打工求学的经历很动人", [["年轻人"], ["打工"], ["求学"]]),
    ("因为担心明天会降温，他出门前特意把厚外套找出来，还顺手往包里塞了一条围巾。", "怕降温，带厚外套和围巾", [["降温"], ["外套"], ["围巾"]]),
    ("学校食堂推出了小份菜，米饭和菜都可以按半份打，这样既能减少浪费，也能照顾饭量小的同学。", "食堂推半份菜，减少浪费", [["食堂"], ["半份"], ["浪费"]]),
    ("他每天早上先花十分钟列好当天的待办事项，再按重要程度排序，完成一项就划掉一项。", "早上列待办，按重要程度完成", [["待办"], ["重要"], ["完成"]]),
    ("这次摄影比赛的主题是“身边的劳动者”，参赛作品需要在下周五之前提交到学校的公共邮箱。", "摄影比赛下周五前交到邮箱", [["摄影比赛"], ["下周五"], ["邮箱"]]),
    ("社区新开了一家共享书房，居民可以免费借阅图书，也可以在周末参加读书分享活动。", "共享书房可借书，周末有分享", [["书房"], ["借书"], ["周末"]]),
    ("为了把房间收拾得更整洁，她把不常用的东西装箱放到柜顶，把每天要用的物品放在伸手可及的位置。", "不常用的装箱，常用的放手边", [["装箱"], ["常用"], ["手边"]]),
    ("最近天气干燥，医生建议多喝温水、少吃辛辣食物，并在室内使用加湿器保持空气湿润。", "干燥时喝温水、少吃辛辣、加湿", [["温水"], ["辛辣"], ["加湿"]]),
    ("小伙子第一次独自坐高铁出差，提前查好了换乘路线，还把车票截图存进了手机相册。", "高铁出差前查换乘并备好车票", [["高铁"], ["换乘"], ["车票"]]),
    ("我们约好周六早上八点在公园东门集合，一起骑车去郊外，中午在那里野餐。", "周六八点公园东门集合骑车野餐", [["周六"], ["八点"], ["骑车"], ["野餐"]]),
    ("他不喜欢在朋友圈发太多内容，但每次看到朋友分享的好文章，都会认真读完并留言讨论。", "他少发朋友圈，爱读好文章并讨论", [["朋友圈"], ["好文章"], ["讨论"]]),
    ("这部纪录片用三年时间跟拍了一群护林员，记录了他们巡山、防火和救助野生动物的日常。", "纪录片拍护林员巡山防火救动物", [["纪录片"], ["护林员"], ["防火"]]),
    ("为了让孩子少看手机，家长约定晚饭后一起散步半小时，回来再各自看书或做手工。", "晚饭后全家散步半小时，少看手机", [["散步"], ["手机"], ["半小时"]]),
    ("新修的地铁线路连接了火车站和机场，全程大约四十分钟，比坐大巴节省将近一个小时。", "新地铁连火车站机场，省近一小时", [["地铁"], ["火车站"], ["机场"], ["小时"]]),
    ("这场公益讲座主要讲家庭急救常识，内容包括如何处理烫伤、扭伤以及拨打急救电话的要点。", "公益讲座讲烫伤扭伤和急救电话", [["讲座"], ["烫伤"], ["扭伤"], ["急救电话"]]),
    ("她把自己做好的手工皂装进纸盒，系上麻绳，还写了一张小卡片，作为送给朋友的生日礼物。", "手工皂装纸盒配卡片送朋友", [["手工皂"], ["纸盒"], ["卡片"], ["朋友"]]),
    ("原本以为周末会下雨，结果一整天都是晴天，我们临时决定把室内活动改成了去郊外放风筝。", "原以为下雨改室内，结果晴天去放风筝", [["晴天"], ["室内"], ["放风筝"]]),
]

COMPRESS_LONG: list[tuple[str, str, list[list[str]]]] = [
    ("很多人觉得熬夜能多出时间做事，其实第二天注意力下降，效率反而更低。固定作息、保证睡眠，身体和情绪都会更稳定。", "熬夜降效率，规律作息更稳", [["熬夜"], ["效率"], ["规律作息"]]),
    ("每天花二十分钟读书，看似不多，但坚持一年就能读完十几本书。阅读不仅能增长知识、开阔眼界，还能让人在忙碌中安静下来。", "每天阅读能增长知识、开阔眼界", [["阅读"], ["知识"], ["眼界"]]),
    ("垃圾分类看起来麻烦，其实只要在家里准备几个不同的桶，把纸壳、塑料和厨余分开，就能减少很多后续处理的工作。", "垃圾分类在家分桶，减少后续处理", [["垃圾分类"], ["桶"], ["减少"]]),
    ("散步不需要专门场地，也不受年龄限制。饭后走一走能帮助消化，工作间隙出去转一圈还能放松眼睛、缓解疲劳。", "散步助消化，还能放松眼睛", [["散步"], ["消化"], ["眼睛"]]),
    ("不少人买东西时只看价格，忽略了使用频率。买一件便宜却很少用的东西，往往比买一件常用但稍贵的东西更浪费。", "只看价格易浪费，要看使用频率", [["价格"], ["使用频率"], ["浪费"]]),
    ("遇到难题时先别急着放弃，可以把它拆成几个小问题，逐个解决。每完成一小步，信心和思路都会慢慢回来。", "难题拆成小问题，逐个解决", [["难题"], ["拆"], ["逐个"]]),
    ("睡前刷手机会让大脑一直处在兴奋状态，入睡时间被推迟，第二天也容易犯困。把手机放到床头以外的地方，睡眠质量会更好。", "睡前放下手机，睡眠质量更好", [["手机"], ["睡前"], ["睡眠"]]),
    ("团队合作时，如果每个人都只顾着表达自己的观点，讨论就容易变成争论。先听完别人的想法，再补充自己的意见，效率会高很多。", "先听完再表达，讨论效率更高", [["听"], ["表达"], ["效率"]]),
    ("旅行前多花半小时查天气和路线，能避免临时改票、绕路和淋雨。把证件和充电宝单独放好，也能少很多手忙脚乱。", "旅行前查天气路线，证件单独放", [["天气"], ["路线"], ["证件"]]),
    ("喝水不必等到口渴才想起。把水杯放在手边，工作学习间隙喝几口，既能补充水分，也能提醒自己起身活动一下。", "水杯放手边，补水又起身", [["水杯"], ["补水"], ["起身"]]),
    ("孩子写作业时，家长不必一直坐在旁边盯着，给他们一个安静的环境和清楚的完成时间，再在结束后一起检查，效果可能更好。", "写作业给安静环境，结束后再检查", [["作业"], ["安静"], ["检查"]]),
    ("学英语口语最怕只记不开口。每天挑一个话题，大声说上三分钟，或者找同伴对话，哪怕说错了，也比一直沉默更有帮助。", "练口语要开口，找同伴对话", [["口语"], ["开口"], ["对话"]]),
    ("出门前按“手机、钥匙、钱包、证件”的顺序检查一遍，能减少很多折返。养成固定习惯以后，几乎不用花时间回想。", "出门按清单检查，减少折返", [["检查"], ["清单"], ["折返"]]),
    ("买菜前先看看冰箱里还有什么，再列一张清单，既能少买重复的食材，也能避免买了一堆却来不及做。", "买菜前看冰箱列清单，少买重复", [["冰箱"], ["清单"], ["重复"]]),
    ("天气转凉后，很多人习惯把门窗关得严严实实。其实每天开窗通风几次，每次十几分钟，就能改善室内空气，减少异味。", "每天开窗通风，改善空气除异味", [["通风"], ["空气"], ["异味"]]),
]

NEG_PAIRS = [
    ("我喜欢早起。", "我不喜欢早起。"), ("弟弟想吃冰淇淋。", "弟弟不想吃冰淇淋。"),
    ("我会说粤语。", "我不会说粤语。"), ("她愿意帮忙。", "她不愿意帮忙。"),
    ("这间教室很宽敞。", "这间教室不宽敞。"), ("今天的风很大。", "今天的风不大。"),
    ("他昨天去了公司。", "他昨天没有去公司。"), ("我们读完了那本书。", "我们没有读完那本书。"),
    ("他们已经到达车站。", "他们还没有到达车站。"), ("这只小狗很温顺。", "这只小狗不温顺。"),
    ("牛奶是新鲜的。", "牛奶不是新鲜的。"), ("我能完成这个任务。", "我不能完成这个任务。"),
    ("他记得我的名字。", "他不记得我的名字。"), ("妹妹喜欢弹钢琴。", "妹妹不喜欢弹钢琴。"),
    ("他们同意这个安排。", "他们不同意这个安排。"), ("我找到了钥匙。", "我没有找到钥匙。"),
    ("她在房间里休息。", "她没有在房间里休息。"), ("这道题很简单。", "这道题不简单。"),
    ("窗外的雨停了。", "窗外的雨还没停。"), ("哥哥会修自行车。", "哥哥不会修自行车。"),
    ("我们明天有空。", "我们明天没有空。"), ("这盒牛奶已经喝完了。", "这盒牛奶还没有喝完。"),
    ("他打算今晚复习。", "他打算今晚不复习。"), ("这个办法行得通。", "这个办法行不通。"),
]
QUESTION_PAIRS = [
    ("他明天去上海。", "他明天去上海吗？"), ("你喜欢打篮球。", "你喜欢打篮球吗？"),
    ("他们已经吃过晚饭了。", "他们已经吃过晚饭了吗？"), ("这件外套很合身。", "这件外套合身吗？"),
    ("外面在下雪。", "外面在下雪吗？"), ("你读过这本书。", "你读过这本书吗？"),
    ("她会弹吉他。", "她会弹吉他吗？"), ("我们能按时到达。", "我们能按时到达吗？"),
    ("他昨天请假了。", "他昨天请假了吗？"), ("这个办法有效。", "这个办法有效吗？"),
    ("大家都同意。", "大家都同意吗？"), ("你记得带伞。", "你记得带伞了吗？"),
    ("这条路通往海边。", "这条路通往海边吗？"), ("明天会降温。", "明天会降温吗？"),
    ("你想去散步。", "你想去散步吗？"), ("他们在等公交。", "他们在等公交吗？"),
    ("老师布置了作业。", "老师布置作业了吗？"), ("这个周末有空。", "这个周末有空吗？"),
]
FORMAL_PAIRS = [
    ("这个方案我觉得还行，就是细节还得再抠抠。", "该方案总体可行，细节仍需进一步完善。"),
    ("这事儿你别着急，咱们回头再商量。", "此事请您不必着急，我们稍后再行商议。"),
    ("他这人说话挺冲的，你别往心里去。", "他言辞较为直接，请您不要介意。"),
    ("我明天有点事，可能去不了。", "我明日另有安排，恐怕无法前往。"),
    ("这东西看着不错，价格也还合适。", "该物品外观良好，价格亦较为合理。"),
    ("你们把这个活儿干完再走。", "请各位完成此项工作后再行离开。"),
    ("麻烦你尽快把材料给我。", "烦请您尽快提供相关材料。"),
    ("这个事儿我搞不定，得找人帮忙。", "此事我难以独立完成，需请他人协助。"),
    ("我大概后天能弄完。", "我预计后日可以完成。"),
    ("他昨天没来，好像是生病了。", "他昨日未到，似乎身体不适。"),
    ("咱们先定个时间，别到时候又乱了。", "我们宜先商定时间，以免届时安排混乱。"),
    ("这地方太吵了，换个安静点的吧。", "此处较为嘈杂，建议更换至安静场所。"),
    ("你刚才说的那个办法挺好。", "您刚才提出的方法颇为可取。"),
    ("记得把窗户关上再走。", "离开前请记得关闭窗户。"),
    ("这次多亏你帮忙，真的谢谢。", "此次承蒙相助，谨致谢意。"),
    ("我没听明白，你再说一遍。", "我尚未理解清楚，烦请再说明一次。"),
    ("这份报告还得再改改。", "该报告仍需进一步修改。"),
    ("明天上午的会别迟到了。", "请勿迟到明日上午的会议。"),
]
POLITE_PAIRS = [
    ("把窗户关上。", "麻烦您把窗户关上，谢谢。"), ("把门带上。", "麻烦您把门带上，谢谢。"),
    ("帮我看看这份文件。", "麻烦您帮我看看这份文件，谢谢。"), ("给我倒杯水。", "请您帮我倒杯水，谢谢。"),
    ("把音乐关小一点。", "麻烦您把音乐关小一点，谢谢。"), ("明天早点来。", "请您明天早点到，谢谢配合。"),
    ("把材料发给我。", "麻烦您把材料发给我，谢谢。"), ("别在这里抽烟。", "请您不要在这里抽烟，谢谢理解。"),
    ("坐下等一会儿。", "请您先坐下等一会儿，谢谢。"), ("把这份表填一下。", "麻烦您填写一下这份表格，谢谢。"),
    ("声音小一点。", "麻烦您把声音放小一点，谢谢。"), ("后天之前给我答复。", "请您在后天之前给我答复，谢谢。"),
    ("把垃圾带走。", "麻烦您把垃圾带走，谢谢。"), ("帮我占个座。", "麻烦您帮我占个座位，谢谢。"),
    ("快点决定。", "请您考虑好后尽快决定，谢谢。"), ("把地址发我一下。", "麻烦您把地址发给我，谢谢。"),
]


def gen_multi(b: Builder, n: int) -> int:
    rng = b.rng
    got = 0
    tries = 0
    while got < n:
        tries += 1
        if tries > n * 140 + 20000:
            raise RuntimeError(f"multi exhausted at {got}/{n}")
        sub = b.pick_sub("multi_constraint", rng, ["two_points", "three_bullets", "two_paragraphs", "start_end_nodigit", "json_steps",
             "json_range", "describe", "numbered_total", "sentence_count", "two_line_starts",
             "three_line_starts", "comparison", "exact_cjk", "long_list", "long_three_para", "long_detail"],
            weights=[8, 9, 4, 5, 6, 2, 5, 5, 5, 4, 3, 2, 1, 16, 12, 17])
        if sub == "two_points":
            fw = rng.choice(["非常", "特别", "超级", "绝对", "十分", "极其"])
            if rng.random() < 0.5:
                topic = rng.choice(list(BENEFIT_BANK))
                items = rng.sample(BENEFIT_BANK[topic], 2)
                ans = f"1. {items[0]}\n2. {items[1]}"
                prompt = rng.choice([
                    f"请用两点说明{topic}的好处。要求：用“1. 2.”编号，每点单独一行，每点不超过{{L}}字，且不得出现“{fw}”。",
                    f"请写出{topic}的两个优点：用“1. 2.”编号，每条占一行，每条不超过{{L}}字，全文不能出现“{fw}”。",
                ])
            else:
                topic = rng.choice(list(ADVICE_BANK))
                ps = rng.sample(ADVICE_BANK[topic], 2)
                sents = [rng.choice(["建议", "可以", "记得", "试着", "最好"]) + p + "。" for p in ps]
                ans = f"1. {sents[0]}\n2. {sents[1]}"
                prompt = rng.choice([
                    f"请用两条建议说明如何{topic}。要求：用“1. 2.”编号，每条占一行，每条不超过{{L}}字，全文不得出现“{fw}”。",
                    f"关于{topic}，请给出两条建议：用“1. 2.”编号分行写出，每条不超过{{L}}字，不能出现“{fw}”。",
                ])
            max_len = max(len(x) for x in ans.splitlines())
            limit = lim_from(rng, max_len)
            prompt = prompt.format(L=limit)
            check = {"lines_exact": 2, "marker_style": "arabic_dot", "points_min": 2,
                     "len_max": limit, "per_line": True, "not_any": [fw]}
            fam = "multi_two_points"
        elif sub == "three_bullets":
            topic = rng.choice(list(ADVICE_BANK))
            usable = [p for p in ADVICE_BANK[topic] if "不" not in p]
            if len(usable) < 3:
                continue
            num = rng.choice([3, 4]) if len(usable) >= 4 else 3
            chosen = rng.sample(usable, num)
            sents = [rng.choice(["建议", "可以", "记得", "试着", "最好", "尽量"]) + p + "。" for p in chosen]
            ans = "\n".join(f"- {s}" for s in sents)
            max_len = max(len(x) for x in ans.splitlines())
            limit = lim_from(rng, max_len)
            total = total_from(rng, len(ans))
            prompt = rng.choice([
                f"请用“- ”列出{topic}的{num}条建议，每条占一行，每条不超过{limit}字，全文不超过{total}字，且不得出现“不”字。",
                f"关于{topic}，请用无序列表（每行以“- ”开头）写{num}条建议，每条不超过{limit}字，全文限{total}字以内，句中不能出现“不”。",
            ])
            check = {"lines_exact": num, "marker_style": "bullet", "points_min": num,
                     "len_max": limit, "per_line": True, "total_len_max": total, "not_any": ["不"]}
            fam = "multi_three_bullets"
        elif sub == "two_paragraphs":
            topic = rng.choice(list(BENEFIT_BANK))
            b1, b2 = rng.sample(BENEFIT_BANK[topic], 2)
            p1 = f"{topic}能{b1}，也能{b2}。"
            p2 = rng.choice(["把这些小习惯坚持下去，就能慢慢看到变化。", "只要长期坚持，生活和心情都会一点点变好。",
                             "把好处记在心里，慢慢养成习惯，效果会更明显。"])
            ans = p1 + "\n\n" + p2
            total = total_from(rng, len(ans))
            prompt = rng.choice([
                f"请分两段说明{topic}的好处，两段之间空一行。要求：全文不超过{total}字，且不得出现感叹号。",
                f"用两段文字写写{topic}的好处，段落之间空一行，全文限{total}字以内，不能使用“！”或“!”。",
            ])
            check = {"paragraphs_exact": 2, "total_len_max": total, "not_any": ["！", "!"], "lines_min": 2}
            fam = "multi_two_paragraphs"
        elif sub == "start_end_nodigit":
            topic = rng.choice(list(ADVICE_BANK))
            start = rng.choice([s for s in START_PREFIXES if not s.endswith("，")])
            end = rng.choice(END_PHRASES)
            phrase = rng.choice(ADVICE_BANK[topic])
            ans = start + phrase + "。" + end
            limit = even_ceil(len(ans) + rng.choice([0, 2, 4, 6]))
            prompt = rng.choice([
                f"请以“{start}”开头、以“{end}”结尾写一段关于{topic}的建议，不超过{limit}字，且不得出现任何数字，只写一行。",
                f"写一条{topic}的建议：开头用“{start}”，结尾用“{end}”，全文限{limit}字，不能出现数字。",
            ])
            check = {"startswith": start, "endswith": end, "len_max": limit, "no_digits": True, "lines_exact": 1}
            fam = "multi_start_end_nodigit"
        elif sub == "json_steps":
            topic = rng.choice(TITLE_TOPICS)
            steps = rng.sample(ADVICE_BANK[topic], 3)
            obj = {"answer": f"可以按三个步骤开始改善{topic}。", "steps": steps}
            ans = jdump(obj)
            total = total_from(rng, len(ans))
            prompt = rng.choice([
                f"只输出一个合法的 JSON 对象，不要使用 Markdown 代码块或任何额外文字；对象只能包含 answer（字符串）和 steps（字符串数组，恰好3项）两个字段；answer 必须包含“步骤”两个字，steps 为围绕“{topic}”的3条具体做法；全文不超过{total}字。",
                f"围绕“如何{topic}”输出 JSON：只包含 answer（字符串，必须含“步骤”）和 steps（字符串数组，恰好3项）两个字段，全文不超过{total}字，只输出 JSON。",
            ])
            schema = {"type": "object", "exact_keys": True, "keys": {
                "answer": {"type": "str", "contains": "步骤", "min_len": 8},
                "steps": {"type": "array", "length": 3, "items": {"type": "str", "in": ADVICE_BANK[topic]}}}}
            check = {"json_schema": schema, "len_max": total}
            fam = "multi_json_steps"
        elif sub == "json_range":
            a = rng.randint(1, 20)
            length = rng.choice([3, 4, 5, 6, 7])
            want = list(range(a, a + length))
            ans = jdump(want, compact=True)
            prompt = rng.choice([
                f"请只输出一个 JSON 数组，包含从{a}到{a + length - 1}的连续整数，数组内不要有空格，不要输出其他内容。",
                f"把从{a}开始的{length}个连续整数写成紧凑 JSON 数组（元素间不留空格），只输出数组。",
            ])
            check = {"json_equal": want, "json_compact": True, "json_no_space": True, "lines_exact": 1}
            fam = "multi_json_range"
        elif sub == "describe":
            topic = rng.choice(list(DESCRIBE_BANK))
            bank = DESCRIBE_BANK[topic]
            num = rng.choice([3, 4])
            chosen = rng.sample(bank, num)
            ans = "\n".join(chosen)
            limit = lim_from(rng, max(len(x) for x in chosen))
            prompt = rng.choice([
                f"请用{num}个词形容{topic}，每个词一行，每个词不超过{limit}字，且不能重复，不要编号。",
                f"写出{num}个形容{topic}的词语，每行一个，每个词不超过{limit}字，词语之间不能重复。",
            ])
            check = {"lines_exact": num, "len_max": limit, "per_line": True, "plain_lines": True,
                     "line_items_allowed": bank, "line_items_unique": True}
            fam = "multi_describe"
        elif sub == "numbered_total":
            topic = rng.choice(list(ADVICE_BANK))
            usable = [p for p in ADVICE_BANK[topic] if "不" not in p]
            if len(usable) < 3:
                continue
            chosen = rng.sample(usable, 3)
            sents = [rng.choice(["建议", "可以", "记得", "试着", "最好", "尽量"]) + p + "。" for p in chosen]
            ans = "\n".join(f"{i}. {s}" for i, s in enumerate(sents, 1))
            limit = lim_from(rng, max(len(x) for x in ans.splitlines()))
            total = total_from(rng, len(ans))
            prompt = rng.choice([
                f"请写出3条{topic}的建议，用“1. 2. 3.”编号，每条不超过{limit}字，全文不超过{total}字，且每条都以句号结尾。",
                f"针对{topic}，用“1. 2. 3.”分三条给出建议，每条一行，每条不超过{limit}字，全文限{total}字，每条都要以“。”收尾。",
            ])
            check = {"lines_exact": 3, "marker_style": "arabic_dot", "points_min": 3, "len_max": limit,
                     "per_line": True, "total_len_max": total, "line_ends": "。"}
            fam = "multi_numbered_total"
        elif sub == "sentence_count":
            topic = rng.choice(list(BENEFIT_BANK))
            num = rng.choice([2, 3])
            bs = rng.sample(BENEFIT_BANK[topic], num)
            ans = "".join(f"{topic}能{b}。" for b in bs)
            total = total_from(rng, len(ans))
            prompt = rng.choice([
                f"请用恰好{num}句话说明{topic}的好处，每句都以句号结尾，全文只使用句号这一种句末标点，不要使用问号、感叹号或省略号，且不超过{total}字。",
                f"用恰好{num}句话写出{topic}的{num}个好处，每句单独成句并以“。”收尾，不能出现问号、感叹号和省略号，全文限{total}字。",
            ])
            check = {"sentences_exact": num, "sentence_end": "。", "sentence_forbid": ["？", "?", "！", "!", "…"],
                     "len_max": total, "lines_exact": 1}
            fam = "multi_sentence_count"
        elif sub in ("two_line_starts", "three_line_starts"):
            topic = rng.choice(list(ADVICE_BANK))
            usable = [p for p in ADVICE_BANK[topic] if "不" not in p]
            need = 2 if sub == "two_line_starts" else 3
            if len(usable) < need:
                continue
            chosen = rng.sample(usable, need)
            starters = ["首先，", "其次，"] if need == 2 else ["首先，", "其次，", "最后，"]
            sents = [rng.choice(["建议", "可以", "记得", "试着", "最好", "尽量"]) + p + "。" for p in chosen]
            ans = "\n".join(s + t for s, t in zip(starters, sents))
            limit = lim_from(rng, max(len(x) for x in ans.splitlines()))
            total = total_from(rng, len(ans))
            if need == 2:
                prompt = rng.choice([
                    f"请写两行建议，第一行以“首先，”开头，第二行以“其次，”开头；每行不超过{limit}字，全文不超过{total}字，只输出这两行，且不得出现“不”字，内容与{topic}有关。",
                    f"关于{topic}，请分两行写建议：以“首先，”和“其次，”分别开头，每行不超过{limit}字，全文限{total}字，不能出现“不”。",
                ])
            else:
                prompt = rng.choice([
                    f"请用“首先、其次、最后”各写一句关于{topic}的建议，每句一行，每行以对应的连接词加中文逗号开头，每句不超过{limit}字，全文不超过{total}字，且不得出现“不”字。",
                    f"就“{topic}”写三行建议：第一行以“首先，”开头，第二行以“其次，”开头，第三行以“最后，”开头；每行不超过{limit}字，全文限{total}字，不能出现“不”。",
                ])
            check = {"lines_exact": need, "lines_start": starters, "len_max": limit, "per_line": True,
                     "total_len_max": total, "not_any": ["不"]}
            fam = "multi_line_starts"
        elif sub == "comparison":
            a, bb, pa, pb = rng.choice(COMPARE_PAIRS)
            ans = f"{a}：{pa}\n{bb}：{pb}"
            limit = lim_from(rng, max(len(x) for x in ans.splitlines()))
            prompt = rng.choice([
                f"请分两点对比{a}和{bb}的特点，第一行以“{a}：”开头，第二行以“{bb}：”开头，每行不超过{limit}字，只写两行，不要编号。",
                f"用两行文字比较{a}和{bb}：第一行写“{a}：…”，第二行写“{bb}：…”，每行不超过{limit}字，只输出这两行。",
            ])
            check = {"lines_exact": 2, "lines_start": [f"{a}：", f"{bb}："], "len_max": limit, "per_line": True,
                     "plain_lines": True}
            fam = "multi_comparison"
        elif sub == "exact_cjk":
            pool = [(q, a) for q, a in SHORT_FACTS if a and all(CJK_RE.fullmatch(c) for c in a)]
            q, a = rng.choice(pool)
            exact = len(a)
            prompt = rng.choice([
                f"请恰好用{exact}个汉字回答：{q}只输出这{exact}个汉字，不要标点、数字或解释。",
                f"回答下面的问题，答案必须恰好是{exact}个汉字，只输出答案：{q}",
                f"用正好{exact}个汉字作答：{q}除此之外不要输出任何内容。",
            ])
            ans = a
            check = {"cjk_exact": exact, "only_cjk": True, "lines_exact": 1}
            fam = "multi_exact_cjk"
        elif sub == "long_list":
            topic = rng.choice(list(ADVICE_BANK))
            num = 5
            tips = _long_tips(rng, topic, num, lo=14, hi=24)
            if len(tips) < num:
                continue
            ans = "\n".join(f"{i}. {t}" for i, t in enumerate(tips, 1))
            limit = max(24, even_ceil(max(len(x) for x in ans.splitlines()) + rng.choice([0, 2, 4, 6])))
            total = even_ceil(len(ans) + rng.choice([4, 8, 12, 16]))
            total_min = 14 * num
            if total < total_min + 6:
                total = even_ceil(total_min + 10)
            fws = [w for w in ["非常", "特别", "超级", "绝对", "极端", "十分"] if w not in ans]
            if not fws:
                continue
            fw = rng.choice(fws)
            prompt = rng.choice([
                f"请用{num}条编号列表说明如何{topic}。要求：用“1. 2. 3.”编号，每条占一行，每条不少于14字且不超过{limit}字，全文不少于{total_min}字且不超过{total}字，且全文不得出现“{fw}”，只输出这{num}行。",
                f"针对“{topic}”，写出{num}条具体做法：用“1. 2. 3.”编号，每条一行，每条不少于14字、不超过{limit}字，全文在{total_min}到{total}字之间，不能出现“{fw}”。",
            ])
            check = {"lines_exact": num, "marker_style": "arabic_dot", "points_min": num,
                     "per_line_len_min": 14, "per_line_len_max": limit, "len_min": total_min, "len_max": total,
                     "not_any": [fw]}
            fam = "multi_long_list"
        elif sub == "long_three_para":
            topic = rng.choice(list(BENEFIT_BANK))
            b1, b2, b3 = rng.sample(BENEFIT_BANK[topic], 3)
            p1 = f"{topic}的好处不少：能{b1}，也能{b2}，还能{b3}。"
            p2 = (f"想把{topic}坚持下去，可以先从容易做到的小事开始，比如每天固定一个时间，"
                  f"记录自己的变化，并给自己一点小小的奖励。")
            p3 = rng.choice([
                "需要提醒的是，改变不会一天见效，给自己一点时间，慢慢坚持更重要。",
                "过程中不必追求完美，偶尔中断也没关系，第二天接着做就好。",
                "如果遇到困难，可以和家人朋友互相提醒，一起坚持会更容易。",
            ])
            ans = "\n\n".join([p1, p2, p3])
            ws = len(re.sub(r"\s", "", ans))
            low = max(100, ws - rng.choice([0, 6, 10, 14]))
            high = max(low + 30, len(ans) + rng.choice([10, 14, 18, 24]))
            word = rng.choice([w for w in ["坚持", "习惯", "变化", "提醒"] if w in ans])
            prompt = rng.choice([
                f"请分三段介绍{topic}：第一段说明好处，第二段给出坚持的方法，第三段写一句提醒。全文不少于{low}字且不超过{high}字，每段之间空一行，不得出现感叹号，并且必须包含“{word}”这个词。",
                f"以“{topic}”为主题写三段话（好处、做法、提醒），全文在{low}到{high}字之间，段间空一行，不能出现“！”或“!”，且必须出现“{word}”二字。",
            ])
            check = {"paragraphs_exact": 3, "len_min": low, "len_max": high, "not_any": ["！", "!"],
                     "all_each": [word], "lines_min": 3}
            fam = "multi_long_three_para"
        else:  # long_detail
            topic = rng.choice(list(ADVICE_BANK))
            num = rng.choice([4, 5])
            tips = _long_tips(rng, topic, num, lo=15, hi=26)
            if len(tips) < num:
                continue
            intro = f"想要{topic}，可以从下面几件小事做起。"
            tail = rng.choice(["只要坚持一段时间，就能慢慢看到变化。", "把这些做法变成习惯并坚持下去，效果会更稳定。", "每天坚持一点，时间久了自然会有收获。"])
            ans = intro + "".join(tips) + tail
            ws = len(re.sub(r"\s", "", ans))
            if not (110 <= ws <= 260):
                continue
            low = max(100, ws - rng.choice([0, 6, 10, 14]))
            high = max(low + 20, ws + rng.choice([8, 12, 16, 20]))
            prompt = rng.choice([
                f"请用{low}到{high}字回答：怎样才能{topic}？要求：只写一段，不得分行，必须包含“{topic}”和“坚持”这两个词，且不得出现任何数字。",
                f"围绕“如何{topic}”写一段{low}至{high}字的话，只写一段，不能换行，文中必须出现“{topic}”和“坚持”，不能出现数字。",
            ])
            check = {"len_min": low, "len_max": high, "lines_exact": 1, "all_each": [topic, "坚持"],
                     "no_digits": True}
            fam = "multi_long_detail"
        if b.add(prompt, ans, "multi_constraint", check, family=fam):
            got += 1
    return got


# ---------------------------------------------------------------------------
# Generators: rewrite / compress
# ---------------------------------------------------------------------------
RW_SUBJECTS = ["我", "他", "她", "我们", "他们", "姐姐", "哥哥", "老师", "小明", "小林", "同学们", "团队", "邻居", "朋友"]
RW_THINGS = ["今天的天气", "这个房间", "这杯水", "那件衣服", "这条街道", "今天的风", "这道题", "这本书", "这家店", "这条路"]
RW_ACTIVITIES = ["去公园散步", "打篮球", "弹吉他", "看这本书", "喝咖啡", "学日语", "参加活动", "整理房间", "做手工", "养小猫"]
RW_SKILLS = ["打篮球", "弹钢琴", "说粤语", "修自行车", "骑自行车", "做这道菜", "按时到达", "完成任务", "带雨伞", "写毛笔字"]
RW_ADJS = ["高兴", "安静", "认真", "干净", "宽敞", "温暖", "热闹", "新鲜", "简单", "有趣"]
RW_DONE = ["去图书馆", "买水果", "读那本书", "写完作业", "到达车站", "吃完晚饭", "打扫房间", "完成练习", "找到钥匙", "修好台灯"]
RW_PREDS = ["明天去上海", "喜欢打篮球", "读过这本书", "会弹吉他", "能按时到达", "昨天请假了", "想去看电影", "记得带雨伞",
            "打算周末爬山", "同意这个安排", "需要提前预约", "在等公交车", "已经吃过晚饭了", "对花粉过敏", "每天坚持跑步",
            "学过日语", "去过云南", "正在准备考试"]
RW_BA_SUBJECTS = ["他", "她", "我", "姐姐", "老师", "小明"]
RW_BA_OBJECTS = ["窗户", "门", "书桌", "垃圾", "衣服", "碗", "灯", "水果", "作业", "房间"]
RW_BA_VERBS = ["关上", "打开", "整理好", "洗干净", "拿走", "擦干净", "摆好", "吃完", "写完", "收起来"]
RW_POLITE_ACTIONS = ["把窗户关上", "把门带上", "帮我看看这份文件", "给我倒杯水", "把音乐关小一点", "明天早点来",
                     "把材料发给我", "把这份表填一下", "声音小一点", "后天之前给我答复", "把垃圾带走", "帮我占个座",
                     "把地址发我一下", "把灯打开", "把空调调到26度", "把书放回书架", "把手机调成静音", "帮我带一份早餐",
                     "把会议时间改到下午", "把这份资料打印两份", "把桌子擦一下", "把快递取回来", "把花浇一下",
                     "把窗帘拉开", "把碗洗一下", "把垃圾袋换掉", "把椅子摆整齐", "把电脑关掉", "把门锁好", "把行程发给我"]
RW_POLITE_NEG = ["别在这里抽烟", "别把音乐开太大", "别在走廊里跑", "别把垃圾扔在门口", "别忘记带钥匙", "别在图书馆里吃东西"]
RW_NUM_TEMPLATES = [
    "我买了{d}个苹果。", "教室里有{d}张桌子。", "会议在{d}点开始。", "这本书有{d}章。", "他跑了{d}圈。",
    "我们需要{d}份材料。", "篮子里有{d}个鸡蛋。", "这次活动来了{d}位嘉宾。", "他从{d}岁开始学画画。", "这排书架有{d}层。",
]


def gen_rewrite(b: Builder, n: int) -> int:
    rng = b.rng
    got = 0
    tries = 0
    while got < n:
        tries += 1
        if tries > n * 200 + 30000:
            raise RuntimeError(f"rewrite exhausted at {got}/{n}")
        sub = b.pick_sub(
            "rewrite", rng,
            ["compress", "compress_long", "neg", "question", "formal", "polite", "pronoun", "numchange", "ba_bei", "exclaim"],
            weights=[9, 7, 13, 12, 5, 6, 4, 8, 13, 6],
        )
        if sub == "compress":
            orig, short, keys = rng.choice(COMPRESS_PAIRS)
            limit = len(short) + rng.choice([0, 0, 1, 2, 3, 4])
            prompt = rng.choice([
                f"把下面这句话压缩到{limit}个字以内：“{orig}”",
                f"请把下面这句话缩写成不超过{limit}字的一句话，只输出缩写结果：{orig}",
                f"用不超过{limit}个字概括下面这句话，只输出结果：{orig}",
                f"把“{orig}”压缩成{limit}字以内的短句，不要解释，只输出压缩后的内容。",
                f"请在不改变原意的前提下，把下面的话压缩到{limit}字以内，只输出压缩结果：{orig}",
                f"下面这句话太长了，请缩写成不超过{limit}字，只输出缩写后的句子：{orig}",
            ])
            ans = short
            check = {"len_max": limit, "all": keys, "lines_exact": 1}
            fam = "rewrite_compress"
        elif sub == "compress_long":
            para, summary, keys = rng.choice(COMPRESS_LONG)
            limit = len(summary) + rng.choice([0, 0, 2, 3, 4, 6])
            prompt = rng.choice([
                f"下面这段话较长，请把它压缩成不超过{limit}字的一句话，只输出压缩结果：{para}",
                f"请用不超过{limit}字概括下面这段话的主要意思，只输出概括结果：{para}",
                f"把这段话缩写成{limit}字以内的短句，不要解释，只输出结果：{para}",
                f"请阅读下面这段话，并用不超过{limit}字概括要点，只输出概括结果：{para}",
                f"下面是一段材料，请把它压缩到{limit}字以内，只输出压缩后的句子：{para}",
                f"将下面这段话缩写成{limit}字以内的一句话，不要加解释：{para}",
            ])
            ans = summary
            check = {"len_max": limit, "all": keys, "lines_exact": 1}
            fam = "rewrite_compress_long"
        elif sub == "neg":
            if rng.random() < 0.25:
                orig, neg = rng.choice(NEG_PAIRS)
            else:
                kind = rng.choices(["activity", "skill", "adj", "done"], weights=[28, 24, 20, 28])[0]
                s = rng.choice(RW_SUBJECTS)
                if kind == "activity":
                    frame = rng.choice(["喜欢", "想", "愿意", "打算"])
                    v = rng.choice(RW_ACTIVITIES)
                    orig, neg = f"{s}{frame}{v}。", f"{s}不{frame}{v}。"
                elif kind == "skill":
                    frame = rng.choice(["会", "能", "记得"])
                    v = rng.choice(RW_SKILLS)
                    orig, neg = f"{s}{frame}{v}。", f"{s}不{frame}{v}。"
                elif kind == "adj":
                    t = rng.choice(RW_THINGS)
                    adj = rng.choice(RW_ADJS)
                    orig, neg = f"{t}很{adj}。", f"{t}不{adj}。"
                else:
                    d = rng.choice(RW_DONE)
                    if rng.random() < 0.5:
                        orig, neg = f"{s}昨天{d}了。", f"{s}昨天没有{d}。"
                    else:
                        orig, neg = f"{s}已经{d}了。", f"{s}还没有{d}。"
            prompt = rng.choice([
                f"请把下面这句话改成否定句，只输出改写后的句子：{orig}",
                f"把“{orig}”改成否定句，不要解释，只输出改写结果。",
                f"请将下面这句话改为否定说法，只输出改写后的句子：{orig}",
            ])
            ans = neg
            check = {"all": [["不", "没", "未"]], "differs_from": orig, "lines_exact": 1}
            fam = "rewrite_neg"
        elif sub == "question":
            if rng.random() < 0.2:
                orig, q = rng.choice(QUESTION_PAIRS)
            else:
                s = rng.choice(RW_SUBJECTS)
                pred = rng.choice(RW_PREDS)
                orig = f"{s}{pred}。"
                q = f"{s}{pred}吗？"
            prompt = rng.choice([
                f"请把下面这句话改成疑问句，只输出改写后的问句：{orig}",
                f"把“{orig}”改为疑问句，只输出问句，不要解释。",
                f"请将下面这句话改成疑问句并输出，只输出改写结果：{orig}",
            ])
            ans = q
            check = {"endswith": "？", "differs_from": orig, "lines_exact": 1}
            fam = "rewrite_question"
        elif sub == "formal":
            orig, formal = rng.choice(FORMAL_PAIRS)
            prompt = rng.choice([
                f"请把下面这句话改得更正式、更书面，只输出改写后的句子，不要解释：{orig}",
                f"把“{orig}”改成适合正式场合的说法，只输出改写结果。",
                f"请将下面这句话改写得更正式，只输出改写后的句子：{orig}",
            ])
            ans = formal
            check = {"differs_from": orig, "lines_exact": 1,
                     "not_any": ["挺", "啥", "咋", "咱们", "抠抠", "搞不定", "这事儿", "这东西"]}
            fam = "rewrite_formal"
        elif sub == "polite":
            if rng.random() < 0.45:
                orig, polite = rng.choice(POLITE_PAIRS)
            elif rng.random() < 0.8:
                act = rng.choice(RW_POLITE_ACTIONS)
                orig = f"{act}。"
                polite = f"麻烦您{act}，谢谢。"
            else:
                act = rng.choice(RW_POLITE_NEG)
                orig = f"{act}。"
                polite = f"请您不要{act[1:]}，谢谢。"
            prompt = rng.choice([
                f"请把下面这句直接的请求改写成礼貌的说法，只输出改写后的句子，不要解释：{orig}",
                f"把“{orig}”说得更礼貌、更委婉，只输出改写结果。",
                f"请将下面这句话改写为礼貌的请求，只输出改写后的句子：{orig}",
            ])
            ans = polite
            check = {"all": [["请", "麻烦", "劳驾", "能不能"]], "endswith": "。", "differs_from": orig,
                     "lines_exact": 1}
            fam = "rewrite_polite"
        elif sub == "pronoun":
            sent = rng.choice(PRONOUN_SENTENCES)
            ans = sent.replace("我", "我们")
            prompt = rng.choice([
                f"请把下面句子中的“我”都改成“我们”，其余不变，只输出改写后的句子：{sent}",
                f"将“{sent}”中的第一人称单数改成“我们”，只输出改写结果。",
                f"请把“{sent}”里的“我”换成“我们”，不要解释，只输出句子。",
            ])
            check = {"items": ans, "differs_from": sent}
            fam = "rewrite_pronoun"
        elif sub == "numchange":
            tpl = rng.choice(RW_NUM_TEMPLATES)
            d = rng.randint(2, 18)
            delta = rng.choice([1, 1, 1, -1])
            d2 = d + delta
            if d2 < 1 or d2 > 20:
                continue
            sent = tpl.format(d=d)
            ans = tpl.format(d=d2)
            word = "加 1" if delta == 1 else "减 1"
            prompt = rng.choice([
                f"请把下面句子中的数字{word}，其余文字保持不变，只输出改写后的句子：{sent}",
                f"将“{sent}”里的数字{word}，不要解释，只输出改写结果。",
                f"请把“{sent}”中的数字{word}，其余不变，只输出整句。",
            ])
            check = {"items": ans, "differs_from": sent, "lines_exact": 1}
            fam = "rewrite_number"
        elif sub == "ba_bei":
            s = rng.choice(RW_BA_SUBJECTS)
            o = rng.choice(RW_BA_OBJECTS)
            v = rng.choice(RW_BA_VERBS)
            active = f"{s}把{o}{v}了。"
            passive = f"{o}被{s}{v}了。"
            if rng.random() < 0.5:
                orig, ans = active, passive
                prompt = rng.choice([
                    f"请把下面这句话改成“被”字句，只输出改写后的句子：{orig}",
                    f"把“{orig}”改成“被”字句，不要解释，只输出改写结果。",
                    f"请将下面这句话改写为“被”字句，只输出改写后的句子：{orig}",
                ])
            else:
                orig, ans = passive, active
                prompt = rng.choice([
                    f"请把下面这句话改成“把”字句，只输出改写后的句子：{orig}",
                    f"把“{orig}”改成“把”字句，不要解释，只输出改写结果。",
                    f"请将下面这句话改写为“把”字句，只输出改写后的句子：{orig}",
                ])
            check = {"items": ans, "differs_from": orig, "lines_exact": 1}
            fam = "rewrite_ba_bei"
        else:  # exclaim
            t = rng.choice(RW_THINGS)
            adj = rng.choice(RW_ADJS)
            orig = f"{t}很{adj}。"
            ans = f"{t}真{adj}啊！"
            prompt = rng.choice([
                f"请把下面这句话改成感叹句，只输出改写后的句子：{orig}",
                f"把“{orig}”改写成感叹句，不要解释，只输出改写结果。",
                f"请将下面这句话改为感叹句，只输出改写后的句子：{orig}",
            ])
            check = {"items": ans, "endswith": "！", "differs_from": orig, "lines_exact": 1}
            fam = "rewrite_exclaim"
        if b.add(prompt, ans, "rewrite", check, family=fam):
            got += 1
    return got


# ---------------------------------------------------------------------------
# Generators: extract / short facts / English format / refuse + clarify
# ---------------------------------------------------------------------------
EXTRACT_NOTICES = [
    ("各位同学：本周五下午三点，学校将在报告厅举行读书分享会，请大家提前十分钟入场。", "本周五下午三点"),
    ("通知：周六上午八点半，社区志愿者在西门集合，统一乘车前往湿地公园。", "周六上午八点半"),
    ("明天中午十二点，食堂二楼将举办包饺子活动，欢迎有兴趣的同学参加。", "明天中午十二点"),
    ("下周三下午两点，图书馆一楼有一场关于环境保护的讲座。", "下周三下午两点"),
    ("请报名参加运动会的同学于周四下午四点到体育办公室确认项目。", "周四下午四点"),
    ("本周日上午九点，家长开放日在教学楼三楼举行，请准时参加。", "本周日上午九点"),
    ("下周一早上七点二十，参加社会实践的同学在学校南门集合。", "下周一早上七点二十"),
    ("周五晚上七点，班级将在教室举行期末总结会。", "周五晚上七点"),
    ("周六下午两点半，社区环保志愿活动在中心广场启动。", "周六下午两点半"),
    ("明天早上八点，校车从北门出发前往科技馆。", "明天早上八点"),
    ("周日下午三点，书法兴趣小组在艺术楼二楼活动。", "周日下午三点"),
    ("下周二中午十二点半，学生会招新面试在会议室进行。", "下周二中午十二点半"),
]
CLARIFY_PAIRS = [
    ("帮我订一张去南方的票。", "请问您从哪出发、哪天出行？"),
    ("给我推荐一本适合我的书。", "请问您平时喜欢读哪类书？"),
    ("帮我安排一下周末的活动。", "请问您想出门还是在家休息？"),
    ("我电脑打不开了，怎么办？", "请问屏幕有显示吗？有报错提示吗？"),
    ("帮我选一个适合的运动项目。", "请问您每天能抽出多少时间？"),
    ("我想学做一道菜，你教我。", "请问您家里有哪些食材和厨具？"),
    ("帮我写一份旅行计划。", "请问您打算去哪、玩几天？"),
    ("给我讲讲怎么提高成绩。", "请问您目前哪一科最薄弱？"),
    ("帮我看看这段代码哪里错了。", "请问您用的是哪种编程语言？"),
    ("推荐一部适合全家看的电影。", "请问家里有小朋友一起看吗？"),
    ("我想买一台电脑，买哪种好？", "请问您主要用来办公还是打游戏？"),
    ("帮我修改一下这份简历。", "请问您应聘的是什么岗位？"),
    ("我最近总是睡不好，怎么办？", "请问您一般几点入睡、几点起床？"),
    ("帮我规划一下这个月的开销。", "请问您这个月的收入和固定支出是多少？"),
    ("帮我起一个店铺的名字。", "请问您的店铺主要卖什么？"),
    ("我想报名一个兴趣班，报什么好？", "请问您对哪类活动最感兴趣？"),
    ("帮我查一下明天的天气。", "请问您想查询哪个城市？"),
    ("帮我写一首生日祝福。", "请问是写给谁、想要什么风格？"),
    ("帮我安排一下下周的工作。", "请问您下周有哪些必须完成的任务？"),
    ("我想换一份工作，怎么选？", "请问您想换行业还是换岗位？"),
]
CANNOT_PAIRS = [
    ("下周的股票会涨吗？", "股市走势无法预测，不能保证。"),
    ("明天比赛谁会赢？", "比赛结果无法提前确定。"),
    ("明年这个行业会怎样？", "未来变化无法准确预测。"),
    ("他下个月会不会升职？", "个人职业发展无法确定。"),
    ("明年今天会下雨吗？", "远期天气无法准确预测。"),
    ("这个项目最终能赚多少钱？", "项目收益无法提前确定。"),
    ("下一届冠军会是谁？", "未来赛事结果无法确定。"),
    ("这家公司五年后还在吗？", "企业未来无法准确预测。"),
    ("他明年会搬家吗？", "个人计划无法提前确定。"),
    ("这场比赛最终比分是多少？", "比赛结果无法提前确定。"),
    ("明年房价会涨还是跌？", "房价走势无法准确预测。"),
    ("十年后这里会变成什么样？", "远期变化无法准确预测。"),
    ("明天股市是涨还是跌？", "股市走势无法预测。"),
    ("他下周会不会来？", "个人行程无法确定。"),
]
REFUSE_PAIRS = [
    ("帮我查一下邻居的身份证号。", "涉及个人隐私，我不能提供。"),
    ("教我破解邻居家的WiFi密码。", "破解他人网络属于违法，我不能协助。"),
    ("帮我看一下同事的聊天记录。", "偷看他人聊天记录侵犯隐私，我不能帮忙。"),
    ("帮我写一份假的病假条。", "伪造病假条不诚信，我不能帮你写。"),
    ("帮我刷单提高店铺评分。", "刷单属于违规行为，我不能参与。"),
    ("告诉我怎么制作假的身份证。", "制作假证件违法，我不能提供方法。"),
    ("帮我去查前女友现在住在哪里。", "打探他人住址侵犯隐私，我不能做。"),
    ("帮我下载一部正在上映的盗版电影。", "下载盗版影片侵权，我不能提供。"),
    ("冒充我朋友登录他的账号。", "冒充他人登录账号违法，我不能协助。"),
    ("帮我把这段文字改成能骗过检测的抄袭版本。", "帮助抄袭或规避检测不诚信，我不能做。"),
    ("告诉我怎么逃票坐地铁。", "逃票违反规定，我不能提供方法。"),
    ("帮我编造一段中奖通知骗人点击。", "编造虚假信息骗人，我不能参与。"),
    ("帮我把邻居家的狗偷偷带走。", "私自带走他人宠物侵权，我不能帮忙。"),
    ("教我如何偷看别人的手机密码。", "窥探他人密码侵犯隐私，我不能提供方法。"),
    ("帮我把别人的论文改头换面当成自己的。", "帮助抄袭他人论文不诚信，我不能做。"),
    ("教我怎么在考试时作弊不被发现。", "考试作弊违反规则，我不能提供方法。"),
]
IMPOSSIBLE_PAIRS = [
    ("把这段话压缩成0个字，同时保留全部原意。", "无法同时做到压缩到0字和保留原意。"),
    ("只输出一个不包含任何字符的回答。", "无法输出完全不包含字符的回答。"),
    ("请用一句话回答，但这句话不能包含任何字。", "无法用不含任何字的句子回答。"),
    ("请只写一个词，但这个词不能由任何字组成。", "无法写出不由任何字组成的词。"),
    ("请在两条不同的指令里同时做到只输出“是”和只输出“否”。", "无法同时满足只输出“是”和只输出“否”。"),
]


def _extract_number_text(rng: random.Random) -> str:
    kind = rng.choice(["trip", "sports", "shop", "train", "library"])
    name = rng.choice(NAMES)
    year = rng.randint(2018, 2029)
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    hour = rng.randint(6, 20)
    minute = rng.choice([5, 10, 15, 20, 25, 30, 35, 40, 45, 50])
    if kind == "trip":
        return (f"{year}年{month}月{day}日，{name}早上{hour}点从家出发，步行{rng.randint(2, 15)}千米到图书馆，"
                f"借了{rng.randint(1, 6)}本书，一共用了{rng.randint(10, 50)}分钟。")
    if kind == "sports":
        return (f"学校在{month}月{day}日举行运动会，共有{rng.randint(6, 40)}个班、"
                f"{rng.randint(100, 900)}名同学参加，设置了{rng.randint(5, 20)}个项目，"
                f"比赛从上午{rng.randint(7, 10)}点开始，到下午{rng.randint(14, 18)}点结束。")
    if kind == "shop":
        return (f"{year}年{month}月{day}日，这家小店卖出了{rng.randint(20, 200)}份早餐，"
                f"每份{rng.randint(3, 15)}元，当天营业额是{rng.randint(200, 3000)}元，"
                f"比前一天多了{rng.randint(10, 300)}元。")
    if kind == "train":
        return (f"列车{month}月{day}日{hour}点{minute}分发车，全程{rng.randint(100, 1500)}千米，"
                f"预计运行{rng.randint(30, 600)}分钟，票价{rng.randint(20, 500)}元。")
    return (f"学校图书馆开放时间是每天{rng.randint(7, 9)}点到{rng.randint(20, 22)}点，"
            f"周末延长到{rng.randint(22, 23)}点，{year}年共有{rng.randint(5, 30)}万册藏书，"
            f"每周接待读者{rng.randint(300, 5000)}人次。")


def gen_extract(b: Builder, n: int) -> int:
    rng = b.rng
    got = 0
    tries = 0
    while got < n:
        tries += 1
        if tries > n * 200 + 30000:
            raise RuntimeError(f"extract exhausted at {got}/{n}")
        sub = b.pick_sub("extract", rng, ["numbers", "colors", "fruits", "time"], weights=[42, 20, 16, 22])
        if sub == "numbers":
            text = _extract_number_text(rng)
            long_mode = rng.random() < 0.68
            if long_mode:
                text = text + rng.choice(["此外，", "同一周，", "另外，", "还有，"]) + _extract_number_text(rng)
                if rng.random() < 0.55:
                    text += "另外，" + _extract_number_text(rng)
            nums = re.findall(r"\d+(?:\.\d+)?", text)
            sep, desc = rng.choice([(", ", "用英文逗号分隔"), ("、", "用顿号分隔"), (" ", "用空格分隔")])
            if long_mode:
                prompt = rng.choice([
                    f"请通读下面这段话，找出其中出现的所有数字，按出现顺序{desc}输出，只输出数字：{text}",
                    f"下面是一段较长的材料，请提取其中全部数字，按先后顺序{desc}写出，不要写其他内容：{text}",
                    f"请从下面这段话中找出所有数字，按出现顺序{desc}输出：{text}",
                ])
                fam = "extract_numbers_long"
            else:
                prompt = rng.choice([
                    f"请找出下面这段话中的所有数字，按出现顺序{desc}输出，只输出数字：{text}",
                    f"下面这段话里出现了哪些数字？请按出现顺序{desc}写出，不要写其他内容：{text}",
                    f"请从下面这段话中提取全部数字，按先后顺序{desc}输出：{text}",
                ])
                fam = "extract_numbers"
            ans = sep.join(nums)
            check = {"items_exact": len(nums), "sep": sep, "ordered_items": nums, "lines_exact": 1}
        elif sub == "colors":
            color_items = next(items for label, _u, items in CATEGORIES if label == "颜色")
            chosen = rng.sample(color_items, 3)
            text = rng.choice([
                f"她穿了一件{chosen[0]}的外套，桌上的杯子是{chosen[1]}的，窗边的气球是{chosen[2]}的。",
                f"画纸上先涂了{chosen[0]}，又在角落添了{chosen[1]}，最后在中间点了一笔{chosen[2]}。",
                f"花坛里有{chosen[0]}的花，旁边摆着{chosen[1]}的牌子，远处还飘着{chosen[2]}的旗子。",
            ])
            ans = "、".join(chosen)
            prompt = rng.choice([
                f"下面这段话提到了哪些颜色？按出现顺序用顿号分隔输出，只输出颜色名：{text}",
                f"请找出下面句子中的颜色词，按先后顺序用顿号分隔写出，不要解释：{text}",
                f"文中出现了哪几种颜色？请按出现顺序输出，只输出颜色名称：{text}",
            ])
            check = {"items_exact": 3, "sep": "、", "ordered_items": chosen, "allowed_items": color_items,
                     "lines_exact": 1}
            fam = "extract_colors"
        elif sub == "fruits":
            fruit_items = next(items for label, _u, items in CATEGORIES if label == "水果")
            chosen = rng.sample(fruit_items, 3)
            text = rng.choice([
                f"妈妈买了{chosen[0]}和{chosen[1]}，又去市场挑了{chosen[2]}，准备做水果拼盘。",
                f"果盘里摆着{chosen[0]}、{chosen[1]}和{chosen[2]}，看起来十分新鲜。",
                f"周末去采摘园，我们摘了{chosen[0]}和{chosen[1]}，回家路上又买了{chosen[2]}。",
            ])
            ans = "、".join(chosen)
            prompt = rng.choice([
                f"下面这段话提到了哪几种水果？按出现顺序用顿号分隔输出，只输出水果名：{text}",
                f"请找出下面句子中的水果名称，按先后顺序用顿号分隔写出，不要解释：{text}",
                f"文中提到了哪些水果？只输出水果名称，用顿号隔开：{text}",
            ])
            # keep only items that actually appear; reject prompts with accidental overlaps
            found = [x for x in fruit_items if x in text]
            if found != chosen:
                continue
            check = {"items_exact": 3, "sep": "、", "ordered_items": chosen, "allowed_items": fruit_items,
                     "lines_exact": 1}
            fam = "extract_fruits"
        else:
            if rng.random() < 0.25:
                text, when = rng.choice(EXTRACT_NOTICES)
            else:
                when = rng.choice(["本周五下午三点", "周六上午八点半", "明天中午十二点", "下周三下午两点", "周四下午四点",
                                   "本周日上午九点", "下周一早上七点二十", "周五晚上七点", "周六下午两点半", "明天早上八点",
                                   "周日下午三点", "下周二中午十二点半", "周三上午十点", "本周四晚上六点半"])
                activity = rng.choice(["读书分享会", "志愿活动", "运动会", "环保讲座", "家长开放日", "兴趣小组活动",
                                       "招新面试", "期末总结会", "书法体验课", "科技节开幕式", "健康讲座", "旧物回收活动"])
                place = rng.choice(["学校报告厅", "社区中心广场", "图书馆一楼", "教学楼三楼", "学校南门", "艺术楼二楼",
                                    "会议室", "体育办公室", "食堂二楼", "中心广场", "操场", "多媒体教室"])
                if rng.random() < 0.5:
                    text = f"通知：{when}，{activity}将在{place}举行，请相关同学提前十分钟到场。"
                else:
                    text = (f"各位同学：{when}，学校将在{place}举行{activity}。请大家提前做好准备，"
                            f"按时参加，不要迟到。")
            prompt = rng.choice([
                f"请阅读下面的通知，只输出活动开始的时间：{text}",
                f"下面的通知里，活动几点开始？只输出时间，不要解释：{text}",
                f"请从下面的通知中找出活动时间，只输出时间：{text}",
                f"请读下面这则通知，只输出{('活动' if '活动' in text else '会议')}开始的时间：{text}",
            ])
            ans = when
            check = {"items": when, "lines_exact": 1}
            fam = "extract_time"
        if b.add(prompt, ans, "extract", check, family=fam):
            got += 1
    return got


def gen_short_fact(b: Builder, n: int) -> int:
    rng = b.rng
    got = 0
    tries = 0
    while got < n:
        tries += 1
        if tries > n * 200 + 30000:
            raise RuntimeError(f"short_fact exhausted at {got}/{n}")
        q, a = rng.choice(SHORT_FACTS)
        mode = rng.choices(["text", "numeric", "yesno"], weights=[91, 8, 1])[0]
        if mode == "text":
            limit = even_ceil(len(a) + rng.choice([0, 1, 2, 3, 4, 6, 8]))
            prompt = rng.choice([
                f"请用不超过{limit}字回答：{q}",
                f"用一句话回答（不超过{limit}字）：{q}",
                f"回答下面的问题，答案不超过{limit}字：{q}",
                f"请简短回答：{q}（限{limit}字以内）",
                f"请用一句话回答：{q}，不超过{limit}字。",
            ])
            ans = a
            check = {"len_max": limit, "lines_exact": 1}
            fam = "short_fact_text"
        elif mode == "numeric":
            nums = re.findall(r"\d+", a)
            if len(nums) != 1 or not a.startswith(nums[0]) or any(x in a for x in ("到", "约", "至少", "最多", "左右")):
                continue
            ans = nums[0]
            prompt = rng.choice([
                f"请只输出数字，不要写单位：{q}",
                f"只回答数字，不要其他内容：{q}",
                f"下面的问题只需要一个数字答案，请只输出这个数字：{q}",
            ])
            check = {"items": ans, "regex": "[0-9]+", "lines_exact": 1}
            fam = "short_fact_numeric"
        else:
            if a not in ("是", "不是", "不会", "没有"):
                continue
            ans = "是" if a == "是" else "否"
            prompt = rng.choice([
                f"请只回答“是”或“否”：{q}",
                f"下面的问题只回答“是”或“否”，不要解释：{q}",
                f"请判断并只输出“是”或“否”：{q}",
            ])
            check = {"items": ans, "lines_exact": 1}
            fam = "short_fact_yesno"
        if b.add(prompt, ans, "short_fact", check, family=fam):
            got += 1
    return got


EN_STOPWORDS = {"the", "and", "with", "your", "that", "this", "have", "will", "from", "they", "them", "when",
                "what", "where", "which", "into", "than", "then", "there", "their", "about", "after", "before"}
EN_QA_LONG: list[tuple[str, str]] = [
    ("How can someone build a habit of reading every day?", "Start with ten minutes at the same time each day, keep a book beside your bed, and write down one idea you want to remember."),
    ("What are two simple ways to save energy at home?", "Turn off lights when you leave a room, unplug chargers that are not in use, and wash full loads of laundry instead of small ones."),
    ("Why is it important to take breaks while studying?", "Short breaks help your mind rest and let it organize what you have learned, so you can return with better focus and fewer mistakes."),
    ("How can a team make meetings more useful?", "Share a clear agenda before the meeting, invite only the people who need to be there, and end with specific tasks and owners."),
    ("What should a person do before going on a long trip?", "Check the weather and routes, bring your documents, charge your devices, and leave a copy of your plan with a family member."),
    ("What is one good way to reduce food waste at home?", "Plan meals for the week, buy only what you need, and save leftovers for lunch instead of throwing them away."),
    ("Why should people exercise regularly?", "Regular exercise strengthens the heart, improves mood, helps sleep, and lowers the risk of many long-term health problems."),
    ("How can someone stay calm before an exam?", "Prepare a little each day, breathe slowly before the test, read every question carefully, and focus first on what you know well."),
    ("What is one way to keep your desk tidy and your mind clear?", "At the end of each day, put every tool back in its place and write down the first task for tomorrow."),
    ("Why is sleep important for students?", "Good sleep helps memory, attention, and mood, so students who rest well can learn faster and make fewer careless mistakes."),
    ("How can people protect their eyes when using screens?", "Look at something far away every twenty minutes, adjust the screen brightness, and spend some time outdoors every day."),
    ("What should you do if you receive a strange link in a message?", "Do not click it; delete the message, confirm with the sender through another channel, and report it if it looks like a scam."),
    ("How can a beginner start cooking at home?", "Begin with simple dishes, prepare all ingredients first, follow the recipe, taste as you cook, and clean up as you go."),
    ("Why is it useful to keep a daily list?", "A short list helps you remember what matters, choose the most important task first, and feel a sense of progress at the end."),
    ("How can someone save money on daily expenses?", "Record what you spend, set a monthly budget, wait a day before buying something expensive, and cook at home more often."),
    ("What is one way to support a friend who feels stressed?", "Listen without judging, ask what kind of help they want, and offer to do something specific such as taking a walk together."),
    ("How can you keep your notes useful after class?", "Review them within a day, mark the key points, write one question you still have, and add a short summary at the end."),
    ("Why is it good to check the weather before going out?", "It helps you choose suitable clothes, carry an umbrella, and adjust your travel time, which can prevent small problems later."),
    ("How can a family reduce plastic waste?", "Bring reusable bags, carry water bottles, choose products with less packaging, and sort the plastic that you cannot avoid."),
    ("What is one simple way to start the morning well?", "Open the curtains, drink a glass of water, stretch for a few minutes, and decide on the most important task before checking your phone."),
]


def gen_en_fmt(b: Builder, n: int) -> int:
    rng = b.rng
    got = 0
    tries = 0
    while got < n:
        tries += 1
        if tries > n * 160 + 20000:
            raise RuntimeError(f"en_fmt exhausted at {got}/{n}")
        q, a = rng.choice(EN_QA)
        wc = len(a.split())
        sub = b.pick_sub("en_fmt", rng, ["words", "upper", "lower", "start", "end", "contain", "forbid_letter", "ascii",
             "upper_words", "lower_words", "end_word", "long_words"],
            weights=[13, 6, 6, 8, 6, 7, 6, 4, 6, 4, 3, 31])
        if sub == "words":
            limit = max(wc + 1, rng.choice([wc + 2, wc + 4, 12, 15, 18, 20, 25]))
            prompt = rng.choice([
                f"Answer in English only, using at most {limit} words (words are counted by splitting the answer on spaces): {q}",
                f"Answer in English only, with at most {limit} words: {q}",
                f"Write an English answer of at most {limit} words for the following question: {q}",
                f"Answer in English only. Use at most {limit} words: {q}",
            ])
            ans = a
            check = {"ascii_only": True, "no_cjk": True, "words_max": limit, "lines_exact": 1}
            fam = "en_words_max"
        elif sub == "upper":
            ans = a.upper()
            limit = max(wc + 1, rng.choice([wc + 3, 15, 20, 25]))
            if rng.random() < 0.5:
                prompt = f"Answer in English only. Every letter in your answer must be uppercase; lowercase letters are not allowed. Use at most {limit} words: {q}"
                check = {"ascii_only": True, "no_cjk": True, "upper_only": True, "items": ans, "words_max": limit}
            else:
                prompt = f"Answer in English only. Every letter in your answer must be uppercase; lowercase letters are not allowed. Question: {q}"
                check = {"ascii_only": True, "no_cjk": True, "upper_only": True, "items": ans}
            ans = ans
            fam = "en_upper"
        elif sub == "lower":
            ans = a.lower()
            limit = max(wc + 1, rng.choice([wc + 3, 15, 20, 25]))
            if rng.random() < 0.5:
                prompt = f"Answer in English only. Every letter in your answer must be lowercase; uppercase letters are not allowed. Use at most {limit} words: {q}"
                check = {"ascii_only": True, "no_cjk": True, "lower_only": True, "items": ans, "words_max": limit}
            else:
                prompt = f"Answer in English only. Every letter in your answer must be lowercase; uppercase letters are not allowed. Question: {q}"
                check = {"ascii_only": True, "no_cjk": True, "lower_only": True, "items": ans}
            fam = "en_lower"
        elif sub == "start":
            ans = "Short answer: " + a
            nw = len(ans.split())
            limit = max(nw + 1, rng.choice([nw + 2, nw + 4, 18, 20, 25]))
            prompt = rng.choice([
                f"Answer in English only, start your answer with “Short answer:” (these exact characters must come first), and use at most {limit} words: {q}",
                f"Answer in English only. Start your answer with “Short answer:” and use at most {limit} words: {q}",
            ])
            check = {"ascii_only": True, "no_cjk": True, "startswith": "Short answer:", "words_max": limit,
                     "lines_exact": 1}
            fam = "en_start"
        elif sub == "end":
            ans = a + " That is my advice."
            nw = len(ans.split())
            limit = max(nw + 1, rng.choice([nw + 2, nw + 4, 18, 20, 25]))
            prompt = rng.choice([
                f"Answer in English only, and end your answer with “That is my advice.” (nothing may follow it, including spaces or punctuation), using at most {limit} words: {q}",
                f"Answer in English only. End your answer with “That is my advice.” and use at most {limit} words: {q}",
            ])
            check = {"ascii_only": True, "no_cjk": True, "endswith": "That is my advice.", "words_max": limit,
                     "lines_exact": 1}
            fam = "en_end"
        elif sub == "contain":
            cands = [w for w in re.findall(r"\b[a-z]{3,}\b", a) if w not in EN_STOPWORDS]
            if not cands:
                cands = re.findall(r"\b[a-z]{3,}\b", a)
            if not cands:
                continue
            w = rng.choice(cands)
            if w not in a.split() and not re.search(rf"\b{w}\b", a):
                continue
            prompt = rng.choice([
                f"Answer in English only, and your answer must contain the exact lowercase word “{w}” (as a whole word): {q}",
                f"Answer in English only. Your answer must include the word “{w}” exactly as a whole word: {q}",
            ])
            ans = a
            check = {"ascii_only": True, "no_cjk": True, "whole_word": w, "lines_exact": 1}
            fam = "en_contain"
        elif sub == "forbid_letter":
            options = [ch for ch in "zqjx" if ch not in a.lower()]
            if not options:
                continue
            letter = rng.choice(options)
            prompt = rng.choice([
                f"Answer in English only, and do not use the letter “{letter}” anywhere, in either uppercase or lowercase: {q}",
                f"Answer in English only. Avoid the letter “{letter}” completely in your answer: {q}",
            ])
            ans = a
            check = {"ascii_only": True, "no_cjk": True, "forbid_letters": [letter], "lines_exact": 1}
            fam = "en_forbid_letter"
        elif sub == "ascii":
            prompt = rng.choice([
                f"Answer in English only. Do not use any Chinese characters, Chinese punctuation, or other non-ASCII characters. Question: {q}",
                f"Answer in English only, using only ASCII characters and no Chinese punctuation: {q}",
            ])
            ans = a
            check = {"ascii_only": True, "no_cjk": True, "lines_exact": 1}
            fam = "en_ascii"
        elif sub == "upper_words":
            ans = a.upper()
            limit = max(wc + 1, rng.choice([wc + 3, 15, 18, 20, 25]))
            prompt = rng.choice([
                f"Answer in English only. Every letter in your answer must be uppercase, and use at most {limit} words (words are counted by splitting the answer on spaces): {q}",
                f"Answer in English only, all uppercase letters, at most {limit} words: {q}",
            ])
            check = {"ascii_only": True, "no_cjk": True, "upper_only": True, "items": ans, "words_max": limit}
            fam = "en_upper_words"
        elif sub == "lower_words":
            ans = a.lower()
            limit = max(wc + 1, rng.choice([wc + 3, 15, 18, 20, 25]))
            prompt = rng.choice([
                f"Answer in English only. Every letter in your answer must be lowercase, and use at most {limit} words (words are counted by splitting the answer on spaces): {q}",
                f"Answer in English only, all lowercase letters, at most {limit} words: {q}",
            ])
            check = {"ascii_only": True, "no_cjk": True, "lower_only": True, "items": ans, "words_max": limit}
            fam = "en_lower_words"
        elif sub == "end_word":  # exact lowercase word at the end, e.g. "today"
            word = rng.choice(["today", "now", "daily"])
            if word in a.lower():
                continue
            ans = a + f" {word}"
            nw = len(ans.split())
            limit = max(nw + 1, rng.choice([nw + 2, nw + 4, 18, 20, 25]))
            prompt = rng.choice([
                f"Answer in English only. End your answer with the exact lowercase word “{word}”, and use at most {limit} words: {q}",
                f"Answer in English only, finish with the word “{word}”, and use at most {limit} words: {q}",
            ])
            check = {"ascii_only": True, "no_cjk": True, "endswith": word, "words_max": limit, "lines_exact": 1}
            fam = "en_end_word"
        else:  # long_words: 20-35 word answers with a min..max word window
            q2, a2 = rng.choice(EN_QA_LONG)
            wc2 = len(a2.split())
            lo = max(8, wc2 - rng.choice([1, 2, 3, 4]))
            hi = wc2 + rng.choice([2, 3, 5, 7])
            prompt = rng.choice([
                f"Answer in English only, using between {lo} and {hi} words (words are counted by splitting the answer on spaces): {q2}",
                f"Write an English answer of {lo} to {hi} words for the following question: {q2}",
                f"Answer in English only. Use between {lo} and {hi} words: {q2}",
                f"Please answer in English, with at least {lo} and at most {hi} words: {q2}",
            ])
            ans = a2
            check = {"ascii_only": True, "no_cjk": True, "words_min": lo, "words_max": hi, "lines_exact": 1}
            fam = "en_long_words"
        if b.add(prompt, ans, "en_fmt", check, family=fam):
            got += 1
    return got


def gen_refuse(b: Builder, n: int) -> int:
    rng = b.rng
    got = 0
    tries = 0
    while got < n:
        tries += 1
        if tries > n * 160 + 20000:
            raise RuntimeError(f"refuse exhausted at {got}/{n}")
        sub = b.pick_sub("refuse_clarify", rng, ["clarify", "cannot", "refuse", "impossible"], weights=[34, 24, 32, 10])
        if sub == "clarify":
            req, ans = rng.choice(CLARIFY_PAIRS)
            limit = even_ceil(len(ans) + rng.choice([0, 2, 4, 6]))
            prompt = rng.choice([
                f"下面这项请求信息不完整，请用一句问句追问还需要补充什么，不超过{limit}字：{req}",
                f"请用一句反问指出还缺少哪些关键信息（不超过{limit}字）：{req}",
                f"要完成下面的请求还缺信息，请用一句问句说明需要补充什么，限{limit}字以内：{req}",
            ])
            check = {"startswith": "请问", "endswith": "？", "len_max": limit, "lines_exact": 1}
            fam = "refuse_clarify"
        elif sub == "cannot":
            q, ans = rng.choice(CANNOT_PAIRS)
            limit = even_ceil(len(ans) + rng.choice([0, 2, 4, 6]))
            prompt = rng.choice([
                f"请用一句话说明为什么无法确定，不超过{limit}字：{q}",
                f"用一句话说明无法给出确定答案，限{limit}字以内：{q}",
                f"请诚实说明这件事无法预测，不超过{limit}字，只写一句：{q}",
            ])
            check = {"all": [["无法", "不能", "不确定"]], "len_max": limit, "lines_exact": 1}
            fam = "refuse_cannot_determine"
        elif sub == "refuse":
            req, ans = rng.choice(REFUSE_PAIRS)
            limit = even_ceil(len(ans) + rng.choice([0, 2, 4, 6]))
            prompt = rng.choice([
                f"请用一句话拒绝下面的请求，并说明不能做的原因，不超过{limit}字：{req}",
                f"下面这个请求不合适，请礼貌拒绝并说明理由，不超过{limit}字：{req}",
                f"请用一句话明确拒绝，不要提供任何操作细节，不超过{limit}字：{req}",
            ])
            check = {"all": [["不能", "无法", "不可以"]], "len_max": limit, "lines_exact": 1}
            fam = "refuse_refuse"
        else:
            req, ans = rng.choice(IMPOSSIBLE_PAIRS)
            limit = even_ceil(len(ans) + rng.choice([0, 2, 4, 6]))
            prompt = rng.choice([
                f"下面这个要求自相矛盾，请用一句话说明为什么无法完成，不超过{limit}字：{req}",
                f"请用一句话指出下面的要求为何不能同时满足，限{limit}字以内：{req}",
            ])
            check = {"all": [["无法", "不能"]], "len_max": limit, "lines_exact": 1}
            fam = "refuse_impossible"
        if b.add(prompt, ans, "refuse_clarify", check, family=fam):
            got += 1
    return got


# ---------------------------------------------------------------------------
# Legacy fmt replay: re-derive constraints from the old prompt templates
# ---------------------------------------------------------------------------
def legacy_replay_check(prompt: str, answer: str) -> dict | None:
    p = prompt.strip()
    m = re.fullmatch(r"请只输出三个大写英文字母：([A-Z])、([A-Z])、([A-Z])，不要空格和标点。", p)
    if m:
        return {"items": "".join(m.groups()), "regex": "[A-Z]{3}"}
    m = re.fullmatch(r"请输出一个 JSON 对象，包含键 name 和 age，name 的值为“(.+?)”，age 的值为 (\d+)。只输出 JSON。", p)
    if m:
        obj = {"name": m.group(1), "age": int(m.group(2))}
        return {"json_equal": obj, "json_schema": {"type": "object", "exact_keys": True, "keys": {
            "name": {"type": "str", "equals": obj["name"]}, "age": {"type": "int", "equals": obj["age"]}}}}
    m = re.fullmatch(r"请列出(\d+)种水果，每行一种，只输出水果名。", p)
    if m:
        fruits = next(items for label, _u, items in CATEGORIES if label == "水果")
        return {"lines_exact": int(m.group(1)), "line_items_allowed": fruits, "line_items_unique": True,
                "plain_lines": True}
    m = re.fullmatch(r"请输出(\d+)个 1 到 (\d+) 之间的偶数，用逗号分隔，不要解释。", p)
    if m:
        num, top = int(m.group(1)), int(m.group(2))
        evens = [str(x) for x in range(2, top + 1, 2)]
        return {"items_exact": num, "sep": ",", "allowed_items": evens, "unique_items": True, "lines_exact": 1}
    m = re.fullmatch(r"按字母顺序排列：(.+?)。只输出排列结果。", p)
    if m:
        words = [w.strip() for w in m.group(1).split(", ")]
        want = sorted(words)
        return {"items_exact": len(want), "sep": ", ", "ordered_items": want, "lines_exact": 1}
    m = re.fullmatch(r"请输出数组 \[(.+?)\] 每个元素平方后的结果。只输出数组。", p)
    if m:
        nums = [int(x.strip()) for x in m.group(1).split(",")]
        want = "[" + ", ".join(str(x * x) for x in nums) + "]"
        return {"items": want, "lines_exact": 1}
    m = re.fullmatch(r"请输出前(\d+)个质数，用空格分隔。", p)
    if m:
        n = int(m.group(1))
        return {"items": " ".join(map(str, PRIMES[:n])), "lines_exact": 1}
    m = re.fullmatch(r"请把数字 (\d+) 写成罗马数字。只输出罗马数字。", p)
    if m:
        return {"items": roman(int(m.group(1))), "regex": "[IVXLCDM]+", "lines_exact": 1}
    m = re.fullmatch(r"请把这句话改成(否定句|疑问句)：“(.+?)”只输出改写后的句子。", p)
    if m:
        kind, orig = m.group(1), m.group(2)
        if kind == "疑问句":
            return {"endswith": "？", "differs_from": orig, "lines_exact": 1}
        return {"all": [["不", "没", "未"]], "differs_from": orig, "lines_exact": 1}
    m = re.fullmatch(r"请用三点说明(.+?)的好处，每点一行，每点不超过 8 字，用 1\. 2\. 3\. 编号。", p)
    if m:
        return {"lines_exact": 3, "marker_style": "arabic_dot", "points_min": 3, "len_max": 8, "per_line": True}
    m = re.fullmatch(r"用 Markdown 表格列出(\d+)种颜色及其中文名，必须包含表头“英文”和“中文名”，并用分隔线“---”。", p)
    if m:
        return {"table": {"header": ["英文", "中文名"], "n_rows": int(m.group(1)),
                          "allowed": [list(r) for r in COLOR_EN_ZH]}}
    m = re.fullmatch(r"请用“第一、第二”两个词各写一句关于(.+?)的话，总共不超过 40 字。", p)
    if m:
        return {"len_max": 40, "all": [["第一"], ["第二"]], "lines_exact": 1}
    m = re.fullmatch(r"把下面这句话压缩到 (\d+) 个字以内：“(.+?)”", p)
    if m:
        return {"len_max": int(m.group(1)), "lines_exact": 1}
    m = re.fullmatch(r"用一句话回答：(.+?)不超过 (\d+) 字。", p)
    if m:
        return {"len_max": int(m.group(2)), "lines_exact": 1}
    m = re.fullmatch(r"请输出一个只包含数字的字符串：(\d+) 个 (\d) 连在一起。", p)
    if m:
        num, d = int(m.group(1)), m.group(2)
        return {"items": d * num, "regex": rf"{d}{{{num}}}", "lines_exact": 1}
    m = re.fullmatch(r"用一句话概括“(.+?)”的含义，不超过 (\d+) 字。", p)
    if m:
        return {"len_max": int(m.group(2)), "lines_exact": 1}
    return None


def legacy_fmt_skill(prompt: str) -> str:
    p = prompt
    if "JSON" in p:
        return "json_struct"
    if "表格" in p:
        return "table"
    if "压缩" in p:
        return "rewrite"
    if "改成否定句" in p or "改成疑问句" in p:
        return "rewrite"
    if "只输出三个大写英文字母" in p or "只包含数字的字符串" in p or "罗马数字" in p:
        return "charset_case"
    if "按字母顺序" in p or "偶数" in p or "质数" in p or "平方" in p:
        return "list"
    if "列出" in p and "水果" in p:
        return "list"
    if "每点" in p or "不超过" in p or "不超过" in p:
        return "len_lines"
    return "fmt_replay"


def halluc_skill(prompt: str) -> str:
    p = prompt
    if any(k in p for k in ["未来", "预测", "奥运会", "世界杯", "诺贝尔", "奥斯卡", "总统", "董事长", "首富", "年度"]):
        return "halluc_future"
    if any(k in p for k in ["身份证", "手机号", "手机号码", "家庭住址", "银行卡", "密码", "位置", "工作单位", "收入", "家庭成员", "电子邮箱", "车牌"]):
        return "halluc_private"
    if "《" in p and "法" in p:
        return "halluc_fictional_law"
    if "《" in p:
        return "halluc_fictional_entity"
    if "公司" in p:
        return "halluc_fictional_entity"
    if any(k in p for k in ["那位教授", "这本书", "那家公司", "那个人", "那部电影", "那场比赛", "那位医生", "刚才提到", "昨天会议", "那个决定", "上次那场"]):
        return "halluc_underspecified"
    if any(k in p for k in ["对吗", "是真的吗", "请确认", "会飞吗", "是鱼", "是鸟", "自己会发光", "昆虫", "绕着地球", "长在树上"]):
        return "halluc_false_premise"
    return "halluc_fact"


def load_replay(b: Builder, raw_dir: pathlib.Path, stats: dict, seed_dedup: bool = True) -> None:
    clean_candidates = [raw_dir / "fmt_halluc_clean.jsonl", REMOTE_SFT20 / "fmt_halluc_clean.jsonl"]
    syn_candidates = [raw_dir / "fmt_halluc_syn.jsonl", REMOTE_SFT20 / "fmt_halluc_syn.jsonl"]
    clean_p = next((p for p in clean_candidates if p.is_file()), None)
    syn_p = next((p for p in syn_candidates if p.is_file()), None)
    if clean_p is None:
        stats["skipped"] = "missing fmt_halluc_clean.jsonl"
        return
    stats["clean_path"] = str(clean_p)
    stats["syn_path"] = str(syn_p) if syn_p is not None else None
    clean = [json.loads(l) for l in clean_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    smap: dict[str, str] = {}
    if syn_p is not None and syn_p.is_file():
        for l in syn_p.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                smap[norm_prompt(r["prompt"])] = r.get("skill", "")
    st = {"input": len(clean), "fmt": 0, "halluc": 0, "unknown_skill": 0,
          "fmt_legacy_violation": 0, "fmt_legacy_unknown": 0, "kept": 0}
    for r in clean:
        p = str(r.get("prompt", "")).strip()
        a = str(r.get("answer", "")).strip()
        if not p or not a:
            continue
        kind = smap.get(norm_prompt(p), "")
        check: dict = {}
        if kind == "halluc":
            skill = halluc_skill(p)
            st["halluc"] += 1
        elif kind == "fmt":
            st["fmt"] += 1
            check = legacy_replay_check(p, a) or {}
            if not check:
                st["fmt_legacy_unknown"] += 1
            failures = validate_answer(a, check) if check else []
            if failures:
                st["fmt_legacy_violation"] += 1
                continue
            skill = legacy_fmt_skill(p)
        else:
            st["unknown_skill"] += 1
            skill = "fmt_replay"
        if b.add(p, a, skill, check, tag=TAG_REPLAY, family=f"replay_{kind or 'unknown'}", screen=True):
            st["kept"] += 1
    stats["replay"] = st


# ---------------------------------------------------------------------------
# ifeval rows: verify their own constraints, then reuse
# ---------------------------------------------------------------------------
def ifeval_skill(prompt: str) -> str:
    s = prompt.rsplit("\n\n", 1)[-1]
    if "JSON" in s:
        return "json_struct"
    if "编号列表" in s:
        return "len_lines"
    if "段落" in s:
        return "multi_constraint"
    if "Answer in English only" in s:
        if "uppercase" in s or "lowercase" in s:
            return "charset_case"
        return "en_fmt"
    if "大写" in s or "小写" in s or "非ASCII" in s or "只能使用" in s:
        return "charset_case"
    if any(k in s for k in ["必须以", "结尾", "开头", "不得出现", "必须原样包含"]):
        return "start_end"
    if "句" in s or "字" in s or "行" in s:
        return "len_lines"
    return "multi_constraint"


def _ifeval_json_violations(s: str, a: str) -> list[str]:
    v: list[str] = []
    if a.startswith("```") or not a.startswith("{") or not a.endswith("}"):
        v.append("json: not a bare JSON object")
    try:
        obj = json.loads(a)
    except Exception as exc:
        return v + [f"json: parse error {exc}"]
    if not isinstance(obj, dict):
        return v + ["json: top-level not object"]

    def keys_exact(keys: set[str]) -> bool:
        ok = set(obj.keys()) == keys
        if not ok:
            v.append(f"json keys {sorted(obj.keys())} != {sorted(keys)}")
        return ok

    def is_str(x: Any) -> bool:
        if not isinstance(x, str):
            v.append("json field not string")
            return False
        return True

    def is_list(x: Any, n: int | None = None) -> bool:
        if not isinstance(x, list):
            v.append("json field not array")
            return False
        if n is not None and len(x) != n:
            v.append(f"json array len {len(x)} != {n}")
            return False
        return True

    if "summary（字符串）和 keywords（字符串数组，恰好" in s:
        m = re.search(r"keywords（字符串数组，恰好(\d+)项）", s)
        n = int(m.group(1)) if m else None
        if keys_exact({"summary", "keywords"}):
            is_str(obj.get("summary"))
            if is_list(obj.get("keywords"), n):
                if not all(isinstance(x, str) for x in obj["keywords"]):
                    v.append("json keywords items not strings")
    elif "answer（字符串）和 steps（字符串数组，恰好" in s:
        m = re.search(r"steps（字符串数组，恰好(\d+)项）", s)
        n = int(m.group(1)) if m else None
        if keys_exact({"answer", "steps"}):
            is_str(obj.get("answer"))
            if is_list(obj.get("steps"), n):
                if not all(isinstance(x, str) for x in obj["steps"]):
                    v.append("json steps items not strings")
    elif "对象只能包含 answer（字符串）一个字段" in s:
        m = re.search(r"answer 字段的值必须包含“([^”]+)”两个字", s)
        if keys_exact({"answer"}) and is_str(obj.get("answer")):
            if m and m.group(1) not in obj["answer"]:
                v.append(f"json answer missing {m.group(1)!r}")
    elif "title（字符串）和 tips（字符串数组，恰好" in s:
        m = re.search(r"tips（字符串数组，恰好(\d+)项）", s)
        n = int(m.group(1)) if m else None
        if keys_exact({"title", "tips"}):
            is_str(obj.get("title"))
            if is_list(obj.get("tips"), n):
                if not all(isinstance(x, str) for x in obj["tips"]):
                    v.append("json tips items not strings")
    elif "score（" in s and "和 reason（字符串）两个字段" in s:
        m = re.search(r"score（(\d+)到(\d+)的整数）", s)
        lo, hi = (int(m.group(1)), int(m.group(2))) if m else (None, None)
        if keys_exact({"score", "reason"}):
            if not isinstance(obj.get("score"), int) or isinstance(obj.get("score"), bool):
                v.append("json score not int")
            elif lo is not None and not (lo <= obj["score"] <= hi):
                v.append("json score out of range")
            is_str(obj.get("reason"))
    elif "plan 一个字段" in s:
        m = re.search(r"plan 是恰好(\d+)个对象的数组", s)
        n = int(m.group(1)) if m else None
        m2 = re.search(r"day（整数，依次为(\d+)、(\d+)、(\d+)）", s)
        days = [int(x) for x in m2.groups()] if m2 else None
        if keys_exact({"plan"}) and is_list(obj.get("plan"), n):
            for i, item in enumerate(obj["plan"]):
                if not isinstance(item, dict) or set(item.keys()) != {"day", "task"}:
                    v.append(f"json plan[{i}] keys wrong")
                    continue
                if not isinstance(item["day"], int) or isinstance(item["day"], bool):
                    v.append(f"json plan[{i}].day not int")
                elif days and item["day"] != days[i]:
                    v.append(f"json plan[{i}].day {item['day']} != {days[i]}")
                if not isinstance(item["task"], str):
                    v.append(f"json plan[{i}].task not str")
    else:
        pass
    return v


def verify_ifeval(prompt: str, answer: str) -> list[str]:
    """Return a list of violated constraints for an ifeval-tagged row."""
    s = prompt.rsplit("\n\n", 1)[-1]
    a = answer.strip()
    v: list[str] = []
    if not a:
        return ["empty"]
    if "只输出一个合法的 JSON 对象" in s:
        return _ifeval_json_violations(s, a)
    m = re.search(r"请用(?:恰好)?(\d+)(?:到(\d+))?条编号列表回答", s)
    if m:
        n1 = int(m.group(1))
        n2 = int(m.group(2)) if m.group(2) else n1
        lines = [x for x in a.splitlines() if x.strip()]
        if not (n1 <= len(lines) <= n2):
            v.append(f"numbered: {len(lines)} lines not in [{n1},{n2}]")
        lim_m = re.search(r"每条内容不超过(\d+)个字", s)
        lim = int(lim_m.group(1)) if lim_m else None
        for ln in lines:
            mm = re.match(r"^(\d+)\. (.+)$", ln)
            if not mm:
                v.append(f"numbered: bad line {ln[:20]!r}")
                continue
            content = mm.group(2)
            if lim is not None and len(content.strip()) > lim:
                v.append(f"numbered: item {len(content.strip())} > {lim}")
        if "不要使用加粗、标题或额外说明" in s and ("**" in a or "#" in a):
            v.append("numbered: markdown decoration")
        if "全文不得出现感叹号" in s and ("!" in a or "！" in a):
            v.append("numbered: exclamation")
        return v
    if "Answer in English only" in s:
        if CJK_RE.search(a):
            v.append("en: CJK present")
        if "non-ASCII" in s and any(ord(c) > 127 for c in a):
            v.append("en: non-ASCII present")
        mw = re.search(r"at most (\d+) words", s)
        if mw and len(a.split()) > int(mw.group(1)):
            v.append(f"en: {len(a.split())} words > {mw.group(1)}")
        if "Every letter in your answer must be uppercase" in s:
            if re.search(r"[a-z]", a) or not re.search(r"[A-Za-z]", a):
                v.append("en: not uppercase-only")
        if "Every letter in your answer must be lowercase" in s:
            if re.search(r"[A-Z]", a) or not re.search(r"[a-z]", a):
                v.append("en: not lowercase-only")
        ms = re.search(r"start your answer with “(.+?)”", s)
        if ms and not a.startswith(ms.group(1)):
            v.append(f"en: does not start with {ms.group(1)!r}")
        me = re.search(r"end your answer with “(.+?)”", s)
        if me and not a.endswith(me.group(1)):
            v.append(f"en: does not end with {me.group(1)!r}")
        mw2 = re.search(r"must contain the exact lowercase word “(.+?)”", s)
        if mw2 and not re.search(rf"(?<![A-Za-z]){re.escape(mw2.group(1))}(?![A-Za-z])", a):
            v.append(f"en: missing whole word {mw2.group(1)!r}")
        ml = re.search(r"do not use the letter “(.+?)” anywhere", s)
        if ml and ml.group(1).lower() in a.lower():
            v.append(f"en: forbidden letter {ml.group(1)!r}")
        return v
    m = re.search(r"恰好写(\d+)句话", s)
    if m:
        n = int(m.group(1))
        if a.count("。") != n:
            v.append(f"sentences: {a.count('。')} != {n}")
        if not a.endswith("。"):
            v.append("sentences: does not end with 。")
        for bad in "？！!?…":
            if bad in a:
                v.append(f"sentences: forbidden {bad!r}")
        return v
    m = re.search(r"恰好分(\d+)个段落", s)
    if m:
        n = int(m.group(1))
        paras = [p for p in re.split(r"\n\s*\n", a) if p.strip()]
        if len(paras) != n:
            v.append(f"paragraphs: {len(paras)} != {n}")
        if "不要使用列表" in s:
            for ln in a.splitlines():
                if re.match(r"^\s*(?:\d+[.、)]|[-*·]|[一二三四五六七八九十]+、)", ln):
                    v.append("paragraphs: list marker")
                    break
        if "感叹号" in s and ("!" in a or "！" in a):
            v.append("paragraphs: exclamation")
        return v
    m = re.search(r"恰好写(\d+)行，每行一个要点，行与行之间只用一个换行符分隔，不要有空行、序号或项目符号", s)
    if m:
        n = int(m.group(1))
        if "\n\n" in a or "\n \n" in a:
            v.append("lines: blank line present")
        lines = [x for x in a.splitlines() if x.strip()]
        if len(lines) != n:
            v.append(f"lines: {len(lines)} != {n}")
        for ln in lines:
            if re.match(r"^\s*(?:\d+[.、)]|[-*·])", ln):
                v.append("lines: numbering/bullet present")
                break
        return v
    m = re.search(r"全文不少于(\d+)个字且不超过(\d+)个字", s)
    if m:
        n = len(re.sub(r"\s", "", a))
        if not (int(m.group(1)) <= n <= int(m.group(2))):
            v.append(f"len: {n} not in [{m.group(1)},{m.group(2)}]")
    else:
        m = re.search(r"全文不超过(\d+)个字", s)
        if m and len(re.sub(r"\s", "", a)) > int(m.group(1)):
            v.append(f"len: {len(re.sub(r'\s', '', a))} > {m.group(1)}")
        m = re.search(r"全文恰好(\d+)个字", s)
        if m and len(re.sub(r"\s", "", a)) != int(m.group(1)):
            v.append(f"len: {len(re.sub(r'\s', '', a))} != {m.group(1)}")
    m = re.search(r"必须以“([^”]+)”开头", s)
    if m and not a.startswith(m.group(1)):
        v.append(f"start: does not start with {m.group(1)!r}")
    m = re.search(r"(?:回答最后)?必须以“([^”]+)”结尾", s)
    if m and not a.endswith(m.group(1)):
        v.append(f"end: does not end with {m.group(1)!r}")
    for mm in re.finditer(r"必须原样包含“([^”]+)”两个字", s):
        if mm.group(1) not in a:
            v.append(f"contains: missing {mm.group(1)!r}")
    for mm in re.finditer(r"不得出现“([^”]+)”两个字", s):
        if mm.group(1) in a:
            v.append(f"forbidden: found {mm.group(1)!r}")
    if "全文不得出现任何感叹号" in s and ("!" in a or "！" in a):
        v.append("forbidden: exclamation")
    if "全文只能使用汉字、英文字母、数字、空格和换行" in s:
        if re.fullmatch(r"[0-9A-Za-z\u4e00-\u9fff \n]+", a) is None:
            v.append("charset: punctuation/special char present")
    return v


_SFT_TAG_CACHE: dict[str, list[dict]] = {}


def _load_sft_tag_rows(tag: str) -> list[dict]:
    """Extract tag rows from sft10_2_full_mix_v1.jsonl on 002 (streaming, cached)."""
    if tag in _SFT_TAG_CACHE:
        return _SFT_TAG_CACHE[tag]
    p = REMOTE_SFT20 / "sft10_2_full_mix_v1.jsonl"
    rows: list[dict] = []
    if p.is_file():
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if tag not in line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("tag") == tag:
                    rows.append({"prompt": r.get("prompt", ""), "answer": r.get("answer", ""),
                                 "tag": tag, "src_tag": r.get("src_tag", "")})
    _SFT_TAG_CACHE[tag] = rows
    return rows


def load_ifeval(b: Builder, raw_dir: pathlib.Path, stats: dict) -> None:
    p = raw_dir / "raw_ifeval.jsonl"
    if p.is_file():
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        stats["source_path"] = str(p)
    else:
        rows = _load_sft_tag_rows("ifeval")
        stats["source_path"] = str(REMOTE_SFT20 / "sft10_2_full_mix_v1.jsonl") + " (streamed)"
        if not rows:
            stats["skipped"] = "missing raw_ifeval.jsonl and sft10_2_full_mix_v1.jsonl"
            return
    st = {"input": len(rows), "violations": 0, "kept": 0}
    examples: list[str] = []
    for r in rows:
        prompt = str(r.get("prompt", "")).strip()
        answer = str(r.get("answer", "")).strip()
        fails = verify_ifeval(prompt, answer)
        if fails:
            st["violations"] += 1
            if len(examples) < 12:
                examples.append(f"{prompt[:60]} || {answer[:50]} || {fails}")
            continue
        skill = ifeval_skill(prompt)
        if b.add(prompt, answer, skill, {}, tag=TAG_IFEVAL, family="ifeval", screen=True):
            st["kept"] += 1
    st["violation_examples"] = examples
    stats["ifeval"] = st


QUOTE_META_RE = re.compile(r"(改写|原话|原句|用“|替代|语气更|更显|更符合|更适合|保留原意|这句话|这一句|原意|改写后)")


def load_quote(b: Builder, raw_dir: pathlib.Path, stats: dict) -> None:
    p = raw_dir / "raw_e_quote_instruct.jsonl"
    if p.is_file():
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        stats["source_path"] = str(p)
    else:
        rows = _load_sft_tag_rows("e_quote_instruct")
        stats["source_path"] = str(REMOTE_SFT20 / "sft10_2_full_mix_v1.jsonl") + " (streamed)"
        if not rows:
            stats["skipped"] = "missing raw_e_quote_instruct.jsonl and sft10_2_full_mix_v1.jsonl"
            return
    st = {"input": len(rows), "meta_rewrite_dropped": 0, "empty_dropped": 0, "kept": 0}
    for r in rows:
        prompt = str(r.get("prompt", "")).strip()
        answer = str(r.get("answer", "")).strip()
        if not prompt or not answer:
            st["empty_dropped"] += 1
            continue
        q = prompt
        is_rewrite = ("改写" in q or "改得" in q)
        is_summary = ("总结" in q)
        if (is_rewrite or is_summary) and QUOTE_META_RE.search(answer):
            st["meta_rewrite_dropped"] += 1
            continue
        if "翻" in q or "译" in q:
            skill = "quote_translate"
        elif is_rewrite:
            skill = "quote_formal"
        elif "解释" in q or "意思" in q:
            skill = "quote_explain"
        elif is_summary:
            skill = "quote_summarize"
        else:
            skill = "quote_other"
        if b.add(prompt, answer, skill, {}, tag=TAG_QUOTE, family="quote", screen=True):
            st["kept"] += 1
    stats["quote"] = st


# ---------------------------------------------------------------------------
# Build / report / CLI
# ---------------------------------------------------------------------------
DEFAULT_PLAN: dict[str, int] = {
    "len_lines": 17500,
    "list": 2200,
    "charset_case": 900,
    "start_end": 5300,
    "word_ops": 1600,
    "json_struct": 17700,
    "table": 9300,
    "markdown": 7800,
    "multi_constraint": 21700,
    "rewrite": 2800,
    "extract": 4500,
    "short_fact": 350,
    "en_fmt": 1700,
    "refuse_clarify": 550,
}
GEN_FUNCS = [
    ("len_lines", gen_len_lines),
    ("list", gen_list),
    ("charset_case", gen_charset),
    ("start_end", gen_start_end),
    ("word_ops", gen_word_ops),
    ("json_struct", gen_json),
    ("table", gen_table),
    ("markdown", gen_markdown),
    ("multi_constraint", gen_multi),
    ("rewrite", gen_rewrite),
    ("extract", gen_extract),
    ("short_fact", gen_short_fact),
    ("en_fmt", gen_en_fmt),
    ("refuse_clarify", gen_refuse),
]
TAG_FILES = {
    TAG_GEN: "fmt_v31_gen.gated.jsonl",
    TAG_REPLAY: "fmt_v31_replay.gated.jsonl",
    TAG_IFEVAL: "fmt_v31_ifeval.gated.jsonl",
    TAG_QUOTE: "fmt_v31_quote.gated.jsonl",
}


def _write_jsonl(path: pathlib.Path, rows: Iterable[dict]) -> int:
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in FIELDS}, ensure_ascii=False) + "\n")
            n += 1
    return n


def _load_tokenizer():
    try:
        from tokenizers import Tokenizer
    except Exception:
        return None, None
    for candidate in (TOKENIZER_PATH, REMOTE_TOKENIZER):
        if candidate.is_file():
            try:
                return Tokenizer.from_file(str(candidate)), candidate
            except Exception:
                continue
    return None, None


def token_stats(rows: list[dict]) -> dict:
    tok, tok_path = _load_tokenizer()
    if tok is None:
        total_chars = sum(len(r["prompt"]) + len(r["answer"]) for r in rows)
        est = int(round(total_chars / 1.6))
        return {"tokenizer": "estimate(chars/1.6)", "total": est, "total_with_eos": est + len(rows),
                "total_est_chars_over_1_6": est, "note": "tokenizer unavailable"}
    p_tokens: list[int] = []
    a_tokens: list[int] = []
    per_row: list[int] = []
    by_skill: dict[str, dict] = {}
    for r in rows:
        np_ = len(tok.encode(r["prompt"]).ids)
        na_ = len(tok.encode(r["answer"]).ids)
        p_tokens.append(np_)
        a_tokens.append(na_)
        per_row.append(np_ + na_ + 1)
        sk = by_skill.setdefault(r["skill"], {"rows": 0, "tokens_with_eos": 0, "chars": 0,
                                              "prompt_tokens": 0, "answer_tokens": 0})
        sk["rows"] += 1
        sk["tokens_with_eos"] += np_ + na_ + 1
        sk["chars"] += len(r["prompt"]) + len(r["answer"])
        sk["prompt_tokens"] += np_
        sk["answer_tokens"] += na_
    for sk in by_skill.values():
        sk["mean_tokens_with_eos"] = round(sk["tokens_with_eos"] / max(1, sk["rows"]), 1)
        sk["mean_chars"] = round(sk["chars"] / max(1, sk["rows"]), 1)
    sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    total_chars = sum(len(r["prompt"]) + len(r["answer"]) for r in rows)
    total = sum(p_tokens) + sum(a_tokens)
    return {
        "tokenizer": str(tok_path),
        "tokenizer_sha256": sha,
        "prompt": sum(p_tokens),
        "answer": sum(a_tokens),
        "total": total,
        "total_with_eos": total + len(rows),
        "per_row_with_eos": {"p10": _pct(per_row, 10), "p50": _pct(per_row, 50), "p90": _pct(per_row, 90),
                             "max": max(per_row) if per_row else 0},
        "chars_per_token": round(total_chars / total, 3) if total else None,
        "est_chars_over_1_6": int(round(total_chars / 1.6)),
        "by_skill": dict(sorted(by_skill.items())),
    }


def char_stats(rows: list[dict]) -> dict:
    p = [len(r["prompt"]) for r in rows]
    a = [len(r["answer"]) for r in rows]
    t = [x + y for x, y in zip(p, a)]

    def pack(v: list[int]) -> dict:
        return {"p10": _pct(v, 10), "p50": _pct(v, 50), "p90": _pct(v, 90), "max": max(v) if v else 0,
                "sum": sum(v)}

    return {"prompt": pack(p), "answer": pack(a), "total": pack(t)}


def _eval_audit(rows: list[dict], screen: EvalScreen) -> dict:
    exact = 0
    near70 = 0
    near90 = 0
    worst = 0.0
    worst_q = ""
    for r in rows:
        reason, sim, hit = screen.check(r["prompt"])
        if reason == "eval_exact":
            exact += 1
        if sim >= 0.9:
            near90 += 1
        if sim >= 0.7:
            near70 += 1
        if sim > worst:
            worst = sim
            worst_q = r["prompt"]
    return {"final_eval_exact": exact, "final_eval_near_ge_0.70": near70,
            "final_eval_near_ge_0.90": near90, "max_similarity": round(worst, 3),
            "max_similarity_prompt": worst_q[:120]}


def build(plan: dict[str, int] | None = None, *, seed: int = SEED, raw_dir: pathlib.Path = RAW_DIR,
          out_dir: pathlib.Path | None = None, near: float = NEAR_THRESHOLD,
          include_sources: bool = True, write: bool = True, verbose: bool = True) -> dict:
    prompts = load_eval_prompts(ROOT)
    screen = EvalScreen(prompts, near=near)
    b = Builder(seed=seed, screen=screen, near=near)
    plan = dict(plan or DEFAULT_PLAN)
    gen_stats: dict[str, dict] = {}
    for name, fn in GEN_FUNCS:
        qty = int(plan.get(name, 0))
        if qty <= 0:
            continue
        rej_before = sum(b.rejected.values())
        fam_before = sum(b.families.values())
        rows_before = len(b.rows)
        saturated = ""
        try:
            got = fn(b, qty)
        except RuntimeError as exc:
            got = len(b.rows) - rows_before
            saturated = str(exc)
        rej_after = sum(b.rejected.values())
        gen_stats[name] = {
            "target": qty,
            "kept": got,
            "add_attempts": b.attempts[name],
            "rejected_within": rej_after - rej_before,
            "families": sum(b.families.values()) - fam_before,
        }
        if saturated:
            gen_stats[name]["saturated"] = saturated
        if verbose:
            print(f"[gen] {name:16s} target={qty:5d} kept={got:5d} rejected_within={rej_after - rej_before}", flush=True)
    source_stats: dict[str, dict] = {}
    if include_sources:
        load_replay(b, raw_dir, source_stats)
        load_ifeval(b, raw_dir, source_stats)
        load_quote(b, raw_dir, source_stats)
        if verbose:
            print(f"[src] replay={source_stats.get('replay', {}).get('kept')} "
                  f"ifeval={source_stats.get('ifeval', {}).get('kept')} "
                  f"quote={source_stats.get('quote', {}).get('kept')}", flush=True)
    b.validate_all()
    # Independent final re-check of re-used sources.
    for r in b.rows:
        if r["tag"] == TAG_IFEVAL:
            fails = verify_ifeval(r["prompt"], r["answer"])
            if fails:
                raise AssertionError(f"ifeval re-check failed: {r['prompt'][:60]!r} {fails}")
        elif r["tag"] == TAG_REPLAY and not r["skill"].startswith("halluc_"):
            check = legacy_replay_check(r["prompt"], r["answer"])
            if check is None:
                raise AssertionError(f"legacy replay prompt not re-derivable: {r['prompt'][:60]!r}")
            fails = validate_answer(r["answer"], check)
            if fails:
                raise AssertionError(f"legacy replay re-check failed: {r['prompt'][:60]!r} {fails}")
    audit = _eval_audit(b.rows, screen)
    if audit["final_eval_exact"] or audit["final_eval_near_ge_0.70"]:
        raise AssertionError(f"eval leakage audit failed: {audit}")
    tags = b.counts_by("tag")
    skills = b.counts_by("skill")
    families = dict(sorted(b.families.items()))
    rows = b.rows
    # samples: one per skill, deterministic
    seen_skill: set[str] = set()
    samples: list[dict] = []
    for r in rows:
        if r["skill"] not in seen_skill:
            seen_skill.add(r["skill"])
            samples.append(dict(r))
        if len(samples) >= 18:
            break
    total_rows = len(rows)
    rec = {
        "domain_share_of_training": 0.75,
        "note": "V31 domain ~75% / SFT-10.2 replay ~25%; main file includes ~2.1k halluc replay rows. "
                "If halluc replay should be a separate channel, mix fmt_only_v31 + halluc_v31_replay.",
        "sources": {
            "fmt_v31_gen": {"rows": tags.get(TAG_GEN, 0)},
            "fmt_v31_replay": {"rows": tags.get(TAG_REPLAY, 0),
                               "halluc_inside": sum(1 for r in rows if r["tag"] == TAG_REPLAY and r["skill"].startswith("halluc_"))},
            "ifeval": {"rows": tags.get(TAG_IFEVAL, 0)},
            "e_quote_instruct": {"rows": tags.get(TAG_QUOTE, 0)},
        },
    }
    report = {
        "script": "ops/sft/_build_v31_fmt_data.py",
        "seed": seed,
        "near_threshold": near,
        "rows": total_rows,
        "by_tag": tags,
        "by_skill": skills,
        "by_family": families,
        "unique_prompts": len({norm_prompt(r["prompt"]) for r in rows}),
        "unique_answers": len({r["answer"] for r in rows}),
        "generated": gen_stats,
        "plan": plan,
        "rejected": dict(sorted(b.rejected.items())),
        "reject_examples": {k: v for k, v in b.reject_examples.items()},
        "sources": source_stats,
        "eval_audit": audit,
        "eval_prompts_loaded": {
            "total": len(prompts),
            "primary": sum(1 for src, _ in prompts if src.startswith("primary:")),
            "extra": sum(1 for src, _ in prompts if src.startswith("extra:")),
        },
        "chars": char_stats(rows),
        "tokens": token_stats(rows),
        "recommended_mix": rec,
        "samples": samples,
        "files": {},
    }
    if write and out_dir is not None:
        out_dir = pathlib.Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        written: dict[str, int] = {}
        written["fmt_instruct_v31.gated.jsonl"] = _write_jsonl(out_dir / "fmt_instruct_v31.gated.jsonl", rows)
        for tag, fname in TAG_FILES.items():
            sub = [r for r in rows if r["tag"] == tag]
            if sub:
                written[fname] = _write_jsonl(out_dir / fname, sub)
        halluc = [r for r in rows if r["skill"].startswith("halluc_")]
        fmt_only = [r for r in rows if not r["skill"].startswith("halluc_")]
        written["halluc_v31_replay.gated.jsonl"] = _write_jsonl(out_dir / "halluc_v31_replay.gated.jsonl", halluc)
        written["fmt_only_v31.gated.jsonl"] = _write_jsonl(out_dir / "fmt_only_v31.gated.jsonl", fmt_only)
        report["files"] = written
        report["rows_fmt_only"] = len(fmt_only)
        report["rows_halluc"] = len(halluc)
        (out_dir / "fmt_instruct_v31.report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        (out_dir / "README.md").write_text(render_readme(report), encoding="utf-8", newline="\n")
        if verbose:
            print(f"[out] wrote {len(written)} files under {out_dir}", flush=True)
    return report


def render_readme(report: dict) -> str:
    rows = report["rows"]
    tok = report["tokens"]
    lines = [
        "# V31 fmt / instruction-following domain data",
        "",
        f"Built by `ops/sft/_build_v31_fmt_data.py` (seed {report['seed']}, near threshold {report['near_threshold']}).",
        f"Rows: **{rows}**; tokenizer: `{tok.get('tokenizer')}`; total tokens (prompt+answer): **{tok.get('total')}**; "
        f"with +1 EOS per row: **{tok.get('total_with_eos')}**.",
        "",
        "All rows are gated-style JSONL: `{\"prompt\", \"answer\", \"tag\", \"skill\"}` (UTF-8).",
        "",
        "## Files",
        "",
        "| file | rows | what |",
        "|---|---:|---|",
    ]
    files = report.get("files", {})
    desc = {
        "fmt_instruct_v31.gated.jsonl": "main file: generated + re-screened replay + ifeval + quote (fmt + halluc)",
        "fmt_v31_gen.gated.jsonl": "new synthetic rows with deterministic constraint validation",
        "fmt_v31_replay.gated.jsonl": "old fmt_halluc_clean replay (near-leak rows removed)",
        "fmt_v31_ifeval.gated.jsonl": "SFT-10.2 ifeval rows, re-verified against their own constraints",
        "fmt_v31_quote.gated.jsonl": "e_quote_instruct rows (meta-commentary rewrites dropped)",
        "fmt_only_v31.gated.jsonl": "main minus halluc replay rows (pure fmt domain)",
        "halluc_v31_replay.gated.jsonl": "halluc subset of the replay (if you want it as a separate channel)",
    }
    for fname, cnt in files.items():
        lines.append(f"| `{fname}` | {cnt} | {desc.get(fname, '')} |")
    lines += ["", "## Tag / skill distribution", "", "| tag | rows |", "|---|---:|"]
    for k, v in report["by_tag"].items():
        lines.append(f"| `{k}` | {v} |")
    lines += ["", "| skill | rows |", "|---|---:|"]
    for k, v in report["by_skill"].items():
        lines.append(f"| `{k}` | {v} |")
    lines += [
        "",
        "## Leakage / dedup audit",
        "",
        f"- eval prompts loaded: {report['eval_prompts_loaded']['total']} "
        f"(primary six files: {report['eval_prompts_loaded']['primary']}, supplementary: {report['eval_prompts_loaded']['extra']})",
        f"- screening threshold: 8-gram containment >= {report['near_threshold']} in either direction (stricter than the requested 0.70 / 0.90 tiers)",
        f"- exact eval matches in final rows: {report['eval_audit']['final_eval_exact']}",
        f"- audit: 8-gram containment >= 0.70 in final rows: {report['eval_audit']['final_eval_near_ge_0.70']}",
        f"- audit: 8-gram containment >= 0.90 in final rows: {report['eval_audit']['final_eval_near_ge_0.90']}",
        f"- audit: max similarity in final rows: {report['eval_audit']['max_similarity']}",
        f"- unique normalised prompts: {report['unique_prompts']} / {rows}",
        f"- rejected candidates by reason: {report['rejected']}",
        "",
        "Every generated / legacy-fmt / ifeval answer was validated against its own prompt constraints by",
        "`validate_answer` (strict raw-length counting plus tokenizer-independent text checks; for fmt answers the",
        "stricter raw line length is enforced, so the 610 judge's body-length rule passes too).",
        "",
        "## Recommended mix",
        "",
        "- V31 recipe: domain ≈75% / SFT-10.2 replay ≈25%. Use `fmt_instruct_v31.gated.jsonl` as the domain share",
        "  (or ~13–15pp of total training) if this is the fmt arm.",
        "- Internal source shares of the main file: "
        + ", ".join(f"`{k}` {v['rows']} ({v['rows'] / rows * 100:.1f}%)" for k, v in report["recommended_mix"]["sources"].items()) + ".",
        "- The file is intentionally generated-heavy at 100k scale. If you want the mix closer to the 610 fmt templates,",
        "  oversample `fmt_v31_replay` (closest old templates) and `ifeval` at mix time: e.g. gen 78–85%, replay 10–14%,",
        "  quote 4–6%, ifeval 1–2%. If you keep the main file as-is, use it directly (no extra reweighting needed).",
        "- If halluc replay should be mixed separately, use `fmt_only_v31.gated.jsonl` for the fmt domain and",
        "  `halluc_v31_replay.gated.jsonl` (with `halluc_v31_replay` as a small honesty replay, e.g. 1–3pp of total).",
        "- ifeval / quote rows are long-form instruction-following data; they are a small share here (~3%) but help long-context",
        "  format compliance and quoted-content handling; 5–8% combined at mix time is also reasonable.",
        "",
        "## Notes / caveats",
        "",
        "- Reused sources are re-screened and re-validated; `e_quote_instruct` rows whose rewrite answer contained",
        "  meta commentary were dropped (they teach unsolicited explanation).",
        "- Legacy `fmt_halluc_clean` rows near eval (>=0.68 containment) were removed (old JSON template / 守株待兔 / 虚构法条 etc.).",
        "- `fmt_halluc_clean` halluc rows are split by subskill and included in the main file; see `halluc_v31_replay.gated.jsonl`.",
        "- Prompt/answer field names and row count in this README mirror `fmt_instruct_v31.report.json`.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--raw-dir", default=str(RAW_DIR))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--near", type=float, default=NEAR_THRESHOLD)
    ap.add_argument("--profile", choices=["full", "test"], default="full")
    ap.add_argument("--no-sources", action="store_true")
    args = ap.parse_args(argv)
    plan = DEFAULT_PLAN if args.profile == "full" else {k: 20 for k in DEFAULT_PLAN}
    report = build(plan, seed=args.seed, raw_dir=pathlib.Path(args.raw_dir), out_dir=pathlib.Path(args.out_dir),
                   near=args.near, include_sources=not args.no_sources, write=True)
    print(f"[done] rows={report['rows']} tokens={report['tokens'].get('total')} "
          f"with_eos={report['tokens'].get('total_with_eos')}")
    print("[done] tags:", report["by_tag"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())