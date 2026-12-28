#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V31 English + translation domain data builder (new seed, new content banks).

What this builds
----------------
A fresh English + translation domain pool for the V31 experiment:

  * translation  (skill=translation): the 4,000 gated translation rows with the
    trailing "说明：…" (and similar note tails) stripped to pure translations,
    the deduplicated / quality-filtered extras from the SFT-10.2 translation
    rows, and a NEW synthetic batch (seed 20261229, new sentence banks) with
    zh->en and en->zh directions;
  * english_vocab / english_grammar / english_qa (skill=vocab/grammar/qa): the
    existing gated explanation-style rows, deduplicated and leak screened;
  * english_syn (skill=vocab/grammar/qa): a NEW synthetic MCQ / short-answer
    batch that mirrors the probes_v26 English formats (synonym / antonym /
    definition / gap-fill / usage MCQ, grammar fill-in / "choose the correct
    sentence", short factual QA, word-form QA, arithmetic QA).

V31 scale-up (V27-2x style): the default plan emits ~56k new translations
(~5.0M tokens with the 65k tokenizer) plus ~131k new syn rows (~5M tokens:
32k vocab, 84k grammar incl. generated "choose the correct sentence" items,
15k short QA), on top of ~5.9k existing explanation rows.  That is roughly
200k rows / ~10.7M tokens; the translation share of the pool is ~46-47%.
Option order permutations (3-5 per MCQ item) are the main row multiplier,
exactly like the V28 synth batch, but with new seed / new banks / new
families.  Run with smaller `--syn-*` / `--translation-synth` targets for a
smaller pool.

Every output row is gated-style:
    {"prompt": ..., "answer": ..., "tag": "english_v31", "skill": <skill>,
     "src": <sub-source>}

Cleaning / anti-leak rules
--------------------------
  * translation answers are stripped to the pure translation, capped at 220
    characters (610 translation len_max=220), and checked for direction /
    language match (zh->en answer must be English-only; en->zh answer must be
    Chinese-dominant);
  * prompt-level exact dedupe across every source (normalised text);
  * exact + near (8-gram shingle containment, EvalScreen semantics) screen
    against every eval prompt: probes_v26, expert_suite_v23, general140_v24,
    610-v2 (bench300-v3-1123 + tool_125 + supp_200).  near>=0.70 is dropped
    (we also report the 0.90 level);
  * new synthetic rows are additionally required to be exact-new vs the
    existing gated / SFT / V28-syn prompt sets, and new translations are
    screened at near>=0.90 against the existing translation sentence bodies.

Usage (local, sources already pulled to .cache/new_expert_work/english_v31/_src):
    python ops/sft/_build_v31_english_data.py

Usage (on 002, reading the live gated dir / SFT mix / tokenizer):
    python ops/sft/_build_v31_english_data.py \
        --gated-dir /root/autodl-tmp/quality_new_experts/english \
        --sft-mix /root/autodl-tmp/sft_v20/sft10_2_full_mix_v1.jsonl \
        --tokenizer /root/autodl-tmp/tokenizer65k/tokenizer.json \
        --out-dir /root/autodl-tmp/quality_new_experts/english_v31 \
        --repo-root /root/repo
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import re
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _v31_english_banks as B  # noqa: E402

TAG = "english_v31"
SEED = 20261229
LET = "ABCD"
WS = re.compile(r"\s+")
NON_WORD = re.compile(r"[^0-9a-z\u4e00-\u9fff]+")

EVAL_FILES = [
    "docs/bench/expert_probes_v26/all.jsonl",
    "docs/bench/expert_suite_v23.jsonl",
    "docs/bench/general140_v24.jsonl",
    "docs/bench/bench300-v3-1123.json",
    "dist/20261122/bench/tool_125.json",
    "dist/20261122/bench/supp_200.json",
]
GATED_FILES = {
    "translation": "translation.gated.jsonl",
    "vocab": "english_vocab.gated.jsonl",
    "grammar": "english_grammar.gated.jsonl",
    "qa": "english_qa.gated.jsonl",
    "syn_v28": "english_syn_clean.gated.jsonl",
}
SFT_TRANSLATION_SRC_TAGS = {"translation_clean", "translation", "e_translation"}
MAX_TRANSLATION_CHARS = 220

# ===========================================================================
# small helpers
# ===========================================================================


def norm_prompt(s: str) -> str:
    return NON_WORD.sub("", str(s or "").lower())


def shingles(n: str, k: int = 8) -> set[str]:
    return {n[i:i + k] for i in range(0, max(0, len(n) - k + 1))}


def count_cjk(s: str) -> int:
    return sum(1 for c in s if "\u4e00" <= c <= "\u9fff")


def count_ascii_alpha(s: str) -> int:
    return sum(1 for c in s if c.isascii() and c.isalpha())


def read_jsonl(path: pathlib.Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def normalize_ws(text: str) -> str:
    return WS.sub(" ", str(text or "")).strip()


def load_eval_prompts(root: pathlib.Path) -> list[tuple[str, str]]:
    """Load every eval prompt (same extraction rules as _build_expert_mix_v23)."""
    out: list[tuple[str, str]] = []
    for rel in EVAL_FILES:
        p = root / rel
        if not p.is_file():
            print(f"[eval] WARNING missing {p}", flush=True)
            continue
        if p.suffix == ".jsonl":
            rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        else:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data = data.get("items") or data.get("data") or data.get("questions") or list(data.values())[0]
            rows = data if isinstance(data, list) else []
        for r in rows:
            if not isinstance(r, dict):
                continue
            q = r.get("q") or r.get("prompt") or r.get("question") or ""
            if not q:
                continue
            q = re.sub(r"^\s*问[：:]\s*", "", str(q))
            q = re.sub(r"\s*答[：:]\s*$", "", q)
            out.append((p.name, q.strip()))
    return out


class PromptScreen:
    """Exact + near (8-gram shingle) prompt screen.

    Near score = fraction of an indexed prompt's shingles contained in the
    candidate prompt (same containment direction as EvalScreen in
    _build_expert_mix_v23.py).  Short indexed prompts (< 15 normalised chars,
    which have fewer than 8 shingles) are additionally caught by substring.
    """

    def __init__(self, prompts: list[tuple[str, str]], near: float = 0.7, label: str = "eval"):
        self.near = near
        self.label = label
        self.exact: set[str] = set()
        self.sets: list[set[str]] = []
        self.index: dict[str, list[int]] = collections.defaultdict(list)
        self.short: list[str] = []
        self.max_len = 0
        self.short_re = None
        for _name, q in prompts:
            n = norm_prompt(q)
            if not n or n in self.exact:
                continue
            self.exact.add(n)
            self.max_len = max(self.max_len, len(n))
            sh = shingles(n)
            if len(sh) >= 8:
                idx = len(self.sets)
                self.sets.append(sh)
                for g in sh:
                    self.index[g].append(idx)
            elif 6 <= len(n) < 15:
                self.short.append(n)
        if self.short:
            self.short_re = re.compile("|".join(re.escape(s) for s in sorted(self.short, key=len, reverse=True)))

    def check(self, prompt: str) -> tuple[str | None, float]:
        n = norm_prompt(prompt)
        if not n:
            return "empty", 0.0
        if n in self.exact:
            return "exact", 1.0
        if self.short_re is not None and self.short_re.search(n):
            return "near", 1.0
        sh = shingles(n)
        if len(sh) < 8:
            return None, 0.0
        cand: set[int] = set()
        for g in sh:
            lst = self.index.get(g)
            if lst:
                cand.update(lst)
        best = 0.0
        sets = self.sets
        for i in cand:
            es = sets[i]
            if len(sh) + 1e-9 < self.near * len(es):
                continue
            c = len(sh & es) / len(es)
            if c > best:
                best = c
                if best >= 1.0:
                    break
        if best >= self.near:
            return "near", best
        return None, best

    def audit(self, prompts: list[str], sample: int | None = None) -> dict:
        """Full audit of a finished pool: exact / near counts and max score."""
        total = len(prompts)
        sampled = False
        if sample and total > sample:
            step = max(1, total // sample)
            prompts = prompts[::step][:sample]
            sampled = True
        res = {"n": len(prompts), "total": total, "sampled": sampled,
               "exact": 0, "near_ge_near": 0, "near_ge_090": 0,
               "max_containment": 0.0, "max_example": ""}
        for p in prompts:
            v, sc = self.check(p)
            if v == "exact":
                res["exact"] += 1
            if sc > res["max_containment"]:
                res["max_containment"] = round(sc, 4)
                res["max_example"] = str(p)[:120]
            if v is not None and v != "empty":
                if sc >= self.near:
                    res["near_ge_near"] += 1
                if sc >= 0.90:
                    res["near_ge_090"] += 1
        res["max_containment"] = round(float(res["max_containment"]), 4)
        return res


# ===========================================================================
# translation text helpers
# ===========================================================================
DIR_ZH2EN = re.compile(
    r"(?:译成英文|翻译成英文|翻成英文|翻成英语|Translate\s+(?:the\s+following\s+|this\s+)?(?:sentence\s+|paragraph\s+)?into\s+English)",
    re.I,
)
DIR_EN2ZH = re.compile(
    r"(?:译成中文|翻译成中文|翻成中文|Translate\s+(?:the\s+following\s+|this\s+)?(?:sentence\s+|paragraph\s+)?into\s+Chinese|Translate\s+into\s+Chinese)",
    re.I,
)


def detect_direction(prompt: str) -> str | None:
    p = str(prompt or "")
    if DIR_ZH2EN.search(p):
        return "zh2en"
    if DIR_EN2ZH.search(p):
        return "en2zh"
    return None


def extract_body(prompt: str) -> str:
    """Extract the source sentence/paragraph from a translation prompt."""
    p = str(prompt or "").strip()
    m = re.search(r"把[「“\"](.+?)[」”\"]\s*(?:翻成|翻译成|译成)", p, re.S)
    if m:
        return m.group(1).strip()
    m = re.search(r"Translate\s+into\s+Chinese\s*:\s*['\"](.+?)['\"]\s*$", p, re.S | re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"^(?:把下面(?:这句|这段|这段话|这句话)|把以下内容|请把下面(?:这句|这段|这段话)|请将下面(?:这句话|这段话|的句子)|请把这句|把这句话|把这段(?:中文|英文)?(?:翻译|译)?成(?:英文|中文)|译成(?:英文|中文)|Translate\s+(?:the\s+following\s+|this\s+)?(?:sentence\s+|paragraph\s+)?into\s+(?:English|Chinese)|Translate\s+into\s+(?:English|Chinese))\s*[：:]\s*(.+)$", p, re.S | re.I)
    if m:
        return m.group(1).strip()
    if "：" in p:
        return p.split("：", 1)[1].strip()
    if ":" in p:
        return p.split(":", 1)[1].strip()
    return p


_NOTE_KW = r"(?:译|对应|固定|常用|表达|原文|更自然|说法|用语|语体|体裁|直译|意译|术语|指的是|即)"


def clean_translation_answer(answer: str, zh2en: bool) -> str:
    """Strip '说明：…' / trailing Chinese explanation notes, keep pure translation."""
    a = str(answer or "").strip()
    a = re.split(r"\s*说明[：:]", a, maxsplit=1)[0].strip()
    # also a stray "说明" note introduced with a full stop and no colon, e.g. "… . 说明 "
    a = re.split(r"\s*[。.;；]\s*说明\s*(?=[^\s])", a, maxsplit=1)[0].strip() if re.search(r"\s*[。.;；]\s*说明\s*[^：:]", a) else a
    for _ in range(4):
        b = a
        b = re.sub(r"\s*[（(][^（）()]*[：:][^（）()]*[）)]\s*$", "", b).strip()
        b = re.sub(r"\s*[（(][^（）()]*" + _NOTE_KW + r"[^（）()]*[）)]\s*$", "", b).strip()
        if b == a:
            break
        a = b
    if zh2en:
        # an English translation must not contain Chinese: cut at the first CJK run
        m = re.search(r"[\u4e00-\u9fff]", a)
        if m and m.start() > 0:
            a = a[:m.start()].rstrip(" \t；;，,（(「“\"'")
    else:
        # a Chinese translation may be followed by a bare Chinese explanation
        # that quotes English terms after the last sentence terminator
        m = None
        for mm in re.finditer(r"[。！？!?]", a):
            m = mm
        if m is not None:
            tail = a[m.end():]
            if (len(tail) >= 8 and re.search(_NOTE_KW, tail)
                    and re.search(r"[A-Za-z]{2,}", tail)):
                a = a[:m.end()]
    a = WS.sub(" ", a).strip()
    return a


_BAD_TEXT = re.compile(
    r"(\{|\}|placeholder|TODO|XXX|�|\ufffd|作为(一个)?AI|as an AI|抱歉，我无法|I'm sorry, but|"
    r"^\s*[-*]\s|^\(?\s*[A-Z ]{4,}\s*\)?$|\(watch ticking\)|\(CAR UNLOCKING\)|HENS CLUCKING|"
    r"fnMicrosoft|S\.H\.I\.E\.L\.D|CEDAW|DP/DCP)"
)


def validate_translation(prompt: str, answer: str, body: str, direction: str) -> tuple[bool, str]:
    a = answer.strip()
    b = body.strip()
    if not b or not a:
        return False, "empty"
    if len(a) > MAX_TRANSLATION_CHARS:
        return False, "ans_too_long"
    if len(a) < 10:
        return False, "ans_too_short"
    if _BAD_TEXT.search(a) or _BAD_TEXT.search(b):
        return False, "bad_text"
    if direction == "zh2en":
        if count_cjk(b) < 4 or len(b) < 6 or len(b) > 260:
            return False, "body"
        if count_cjk(a) > 0:
            return False, "lang_mix"
        if count_ascii_alpha(a) < 6:
            return False, "lang"
    else:
        if count_ascii_alpha(b) < 8 or len(b.split()) < 2 or len(b) > 420:
            return False, "body"
        cjk, asc = count_cjk(a), count_ascii_alpha(a)
        if cjk < 4:
            return False, "lang"
        if cjk / max(1, cjk + asc) < 0.35:
            return False, "lang_mix"
        if re.search(r"[A-Za-z]{2,}(?:\s+[A-Za-z]{2,}){4,}", a):
            return False, "lang_mix"
    return True, "ok"


def _quote_safe(body: str, limit: int = 64) -> bool:
    if len(body) > limit:
        return False
    return not re.search(r"[「」“”‘’'\"\n]", body)


def _sft_extra_ok(prompt: str, answer: str, body: str, direction: str) -> bool:
    """Strict gate for the SFT-10.2 'translation' (subtitle / UN list) extras."""
    b = body.strip()
    if not b:
        return False
    if b.startswith(("-", "(", "（", "*", "[", "•")):
        return False
    if re.search(r"\([A-Za-z ]{3,}\)", b) or re.search(r"\b(?:CP\.|A/\d|DP/|No\.\s*\d|\d+/\d+)", b):
        return False
    if sum(c.isdigit() for c in b) > 0.25 * max(1, len(b)):
        return False
    if direction == "zh2en":
        if count_cjk(b) < 4 or len(b) < 6 or len(b) > 100:
            return False
        if not re.search(r"[\u4e00-\u9fff]", b):
            return False
        if re.search(r"[（(]\d{4}", b):
            return False
    else:
        if len(b.split()) < 3 or len(b) > 200:
            return False
        if re.search(r"\(\s*[A-Za-z ,.'-]{3,}\s*\)", b):
            return False
    return True


# ===========================================================================
# MCQ helper
# ===========================================================================
def mcq_variants(rng: random.Random, question: str, options: list[str], correct: str,
                 orders: int = 2) -> list[tuple[str, str]]:
    opts = list(dict.fromkeys(str(o) for o in options))
    if len(opts) != 4 or correct not in opts:
        return []
    orders_list: list[list[str]] = []
    seen_orders: set[tuple[str, ...]] = set()
    tries = 0
    while len(orders_list) < max(1, orders) and tries < max(1, orders) * 12:
        tries += 1
        o = opts[:]
        rng.shuffle(o)
        t = tuple(o)
        if t in seen_orders:
            continue
        seen_orders.add(t)
        orders_list.append(o)
    if not orders_list:
        o = opts[:]
        rng.shuffle(o)
        orders_list.append(o)
    out: list[tuple[str, str]] = []
    for o in orders_list:
        letter = LET[o.index(correct)]
        opt_text = " ".join(f"{LET[i]}. {x}" for i, x in enumerate(o))
        out.append((f"{question} {opt_text}. Answer with the letter only.", letter))
    return out


# ===========================================================================
# Builder
# ===========================================================================
class Builder:
    def __init__(self, args, eval_screen: PromptScreen, old_screen: PromptScreen,
                 existing: set[str], tokenizer=None):
        self.args = args
        self.screen = eval_screen
        self.old_screen = old_screen
        self.existing = existing
        self.rng = random.Random(args.seed)
        self.rows: list[dict] = []
        self.seen: set[str] = set()
        self.drops: collections.Counter = collections.Counter()
        self.drop_examples: dict[str, list[str]] = collections.defaultdict(list)
        self.got: collections.Counter = collections.Counter()
        self.tok = tokenizer

    # -- bookkeeping --------------------------------------------------------
    def _drop(self, where: str, reason: str, prompt: str = "") -> None:
        key = f"{where}:{reason}"
        self.drops[key] += 1
        if reason in ("eval_exact", "eval_near9", "eval_near7", "old_near") and len(self.drop_examples[reason]) < 8:
            self.drop_examples[reason].append(str(prompt)[:160])

    def _tokens(self, prompt: str, answer: str) -> int:
        if self.tok is not None:
            return len(self.tok.encode(prompt).ids) + len(self.tok.encode(answer).ids) + 1
        return int(round((len(prompt) + len(answer)) / 3.5)) + 1

    def emit(self, prompt: str, answer: str, skill: str, src: str, where: str,
             new: bool = True, body: str | None = None) -> bool:
        p = str(prompt).strip()
        a = str(answer).strip()
        if not p or not a:
            self._drop(where, "empty", p)
            return False
        n = norm_prompt(p)
        if new:
            if n in self.existing:
                self._drop(where, "dup_existing", p)
                return False
            if n in self.seen:
                self._drop(where, "dup_new", p)
                return False
            v, sc = self.screen.check(p)
            if v is not None:
                key = "eval_exact" if v == "exact" else ("eval_near9" if sc >= 0.9 else "eval_near7")
                self._drop(where, key, p)
                return False
            if body is not None:
                ov, _osc = self.old_screen.check(body)
                if ov is not None:
                    self._drop(where, "old_near", p)
                    return False
        else:
            if n in self.seen:
                self._drop(where, "dup", p)
                return False
            v, sc = self.screen.check(p)
            if v is not None:
                key = "eval_exact" if v == "exact" else ("eval_near9" if sc >= 0.9 else "eval_near7")
                self._drop(where, key, p)
                return False
        self.rows.append({"prompt": p, "answer": a, "tag": TAG, "skill": skill, "src": src})
        self.seen.add(n)
        self.got[where] += 1
        return True


# ---------------------------------------------------------------------------
# existing sources
# ---------------------------------------------------------------------------
def read_sft_translation_rows(path: pathlib.Path) -> list[dict]:
    out: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("src_tag") in SFT_TRANSLATION_SRC_TAGS:
                out.append(r)
    return out


def dedup_by_prompt_keep_longest(rows: list[dict]) -> list[dict]:
    best: dict[str, dict] = {}
    order: list[str] = []
    for r in rows:
        n = norm_prompt(r.get("prompt", ""))
        if n not in best:
            best[n] = r
            order.append(n)
        elif len(str(r.get("answer", ""))) > len(str(best[n].get("answer", ""))):
            best[n] = r
    return [best[n] for n in order]


def process_gated_translation(bld: Builder, rows: list[dict], src: str = "translation_gated") -> None:
    where = "gated_tr"
    for r in rows:
        prompt = normalize_ws(r.get("prompt", ""))
        direction = detect_direction(prompt)
        if direction is None:
            bld._drop(where, "direction", prompt)
            continue
        body = extract_body(prompt)
        ans = clean_translation_answer(r.get("answer", ""), direction == "zh2en")
        ok, reason = validate_translation(prompt, ans, body, direction)
        if not ok:
            bld._drop(where, reason, prompt)
            continue
        bld.emit(prompt, ans, "translation", src, where, new=False)


def process_sft_translation(bld: Builder, rows: list[dict], gated_norm: set[str]) -> None:
    where = "sft_tr"
    for r in rows:
        prompt = normalize_ws(r.get("prompt", ""))
        direction = detect_direction(prompt)
        if direction is None:
            bld._drop(where, "direction", prompt)
            continue
        body = extract_body(prompt)
        is_extra = norm_prompt(prompt) not in gated_norm
        ans = clean_translation_answer(r.get("answer", ""), direction == "zh2en")
        ok, reason = validate_translation(prompt, ans, body, direction)
        if not ok:
            bld._drop(where, reason, prompt)
            continue
        if is_extra and not _sft_extra_ok(prompt, ans, body, direction):
            bld._drop(where, "sft_extra_filter", prompt)
            continue
        bld.emit(prompt, ans, "translation", "translation_sft102", where, new=False)


def process_explain(bld: Builder, rows: list[dict], skill: str, src: str, where: str) -> None:
    for r in rows:
        prompt = normalize_ws(r.get("prompt", ""))
        ans = normalize_ws(r.get("answer", ""))
        if len(prompt) < 4 or len(ans) < 12:
            bld._drop(where, "short_or_empty", prompt)
            continue
        if _BAD_TEXT.search(prompt) or _BAD_TEXT.search(ans):
            bld._drop(where, "bad_text", prompt)
            continue
        bld.emit(prompt, ans, skill, src, where, new=False)


# ---------------------------------------------------------------------------
# NEW translation generators  (all seed-driven, all skip eval/old prompts)
# ---------------------------------------------------------------------------
def gen_pairs_single(bld: Builder, target: int) -> None:
    rng = bld.rng
    got = 0
    for zh, en, _grp in B.PAIRS:
        for direction in ("zh2en", "en2zh"):
            if got >= target:
                return
            body, ans = (zh, en) if direction == "zh2en" else (en, zh)
            if direction == "zh2en":
                pool = B.ZH2EN_SINGLE
                if _quote_safe(body) and rng.random() < 0.22:
                    pool = B.ZH2EN_QUOTE
            else:
                pool = B.EN2ZH_SINGLE
                if _quote_safe(body) and rng.random() < 0.22:
                    pool = B.EN2ZH_QUOTE
            prompt = rng.choice(pool).format(body=body)
            ok, _reason = validate_translation(prompt, ans, body, direction)
            if not ok:
                continue
            if bld.emit(prompt, ans, "translation", "translation_syn", "tr_pair_single", new=True, body=body):
                got += 1


def _compose_paragraph(rng: random.Random, groups: dict[str, list[tuple[str, str]]],
                       direction: str) -> tuple[str, str, str] | None:
    grp = rng.choice(list(groups))
    pairs = groups[grp]
    if direction == "zh2en":
        k = 3 if rng.random() < 0.88 else 2
    else:
        k = rng.choice([4, 5, 5, 6, 6])
    if k > len(pairs):
        return None
    chosen = rng.sample(pairs, k)
    zh = "".join(p[0] for p in chosen)
    en = " ".join(p[1] for p in chosen)
    if direction == "zh2en":
        if len(en) > MAX_TRANSLATION_CHARS - 6:
            return None
        if len(zh) > 240:
            return None
        return zh, en, zh
    if len(zh) > MAX_TRANSLATION_CHARS - 6 or len(en) > 400:
        return None
    return en, zh, en


def gen_pairs_para(bld: Builder, target: int) -> None:
    rng = bld.rng
    groups: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for zh, en, grp in B.PAIRS:
        groups[grp].append((zh, en))
    per_dir = target // 2
    got = 0
    for direction in ("zh2en", "en2zh"):
        want = per_dir if direction == "zh2en" else target - per_dir
        got_d = 0
        tries = 0
        max_tries = want * 40
        while got_d < want and tries < max_tries:
            tries += 1
            comp = _compose_paragraph(rng, groups, direction)
            if comp is None:
                continue
            body, ans, bkey = comp
            pool = B.ZH2EN_PARA if direction == "zh2en" else B.EN2ZH_PARA
            prompt = rng.choice(pool).format(body=body)
            ok, _reason = validate_translation(prompt, ans, body, direction)
            if not ok:
                continue
            if bld.emit(prompt, ans, "translation", "translation_syn", "tr_pair_para", new=True, body=bkey):
                got_d += 1
                got += 1
    print(f"[tr_pair_para] emitted={got} tries={tries}", flush=True)


def _emit_pair(bld: Builder, zh: str, en: str, direction: str, where: str,
               kind: str = "single", rng: random.Random | None = None) -> bool:
    rng = rng or bld.rng
    body, ans = (zh, en) if direction == "zh2en" else (en, zh)
    if kind == "para":
        pool = B.ZH2EN_PARA if direction == "zh2en" else B.EN2ZH_PARA
        prompt = rng.choice(pool).format(body=body)
    else:
        pool = B.ZH2EN_SINGLE if direction == "zh2en" else B.EN2ZH_SINGLE
        if _quote_safe(body) and rng.random() < 0.2:
            pool = B.ZH2EN_QUOTE if direction == "zh2en" else B.EN2ZH_QUOTE
        prompt = rng.choice(pool).format(body=body)
    ok, _reason = validate_translation(prompt, ans, body, direction)
    if not ok:
        return False
    return bld.emit(prompt, ans, "translation", "translation_syn", where, new=True, body=body)


def gen_daily(bld: Builder, target: int) -> None:
    rng = bld.rng
    got = 0
    tries = 0
    while got < target and tries < target * 40:
        tries += 1
        szh, sen, is3 = rng.choice(B.T_SUBJ)
        act_zh, base, past, sg = rng.choice(B.T_ACT)
        tzh, ten, tense = rng.choice(B.T_TIME)
        form = rng.choice(["aff", "aff", "q"]) if tense == "pres" else rng.choice(["aff", "neg", "q"])
        if form == "q" and sen == "I":
            continue
        if tense == "pres":
            v = sg if is3 else base
            aux = "does" if is3 else "do"
            en = f"{sen.capitalize()} {v} {ten}." if form == "aff" else f"{aux.capitalize()} {sen} {base} {ten}?"
        elif tense == "past":
            if form == "aff":
                en = f"{sen.capitalize()} {past} {ten}."
            elif form == "neg":
                en = f"{sen.capitalize()} did not {base} {ten}."
            else:
                en = f"Did {sen} {base} {ten}?"
        else:
            if form == "aff":
                en = f"{sen.capitalize()} will {base} {ten}."
            elif form == "neg":
                en = f"{sen.capitalize()} will not {base} {ten}."
            else:
                en = f"Will {sen} {base} {ten}?"
        extra = "了" if tense == "past" else ""
        if form == "q":
            zh = f"{szh}{tzh}{act_zh}{extra}吗？"
        elif form == "neg":
            neg = "没" if tense == "past" else "不会"
            zh = f"{szh}{tzh}{neg}{act_zh}。"
        else:
            zh = f"{szh}{tzh}{act_zh}{extra}。"
        direction = "zh2en" if rng.random() < 0.5 else "en2zh"
        if _emit_pair(bld, zh, en, direction, "tr_daily", rng=rng):
            got += 1
    print(f"[tr_daily] emitted={got} tries={tries}", flush=True)


def gen_imperative(bld: Builder, target: int) -> None:
    rng = bld.rng
    got = 0
    tries = 0
    vps = B.VP
    while got < target and tries < target * 40:
        tries += 1
        kind = rng.choice(["please", "please", "before", "before", "remember", "forget", "if"])
        if kind == "please":
            i, j = rng.sample(range(len(vps)), 2)
            zh = f"请{vps[i][0]}，并{vps[j][0]}。"
            en = f"Please {vps[i][1]} and {vps[j][1]}."
        elif kind == "before":
            i, j = rng.sample(range(len(vps)), 2)
            zh = f"在{vps[i][0]}之前，请{vps[j][0]}。"
            en = f"Before {vps[i][2]}, please {vps[j][1]}."
        elif kind == "remember":
            i = rng.randrange(len(vps))
            zh = f"记得{vps[i][0]}。"
            en = f"Remember to {vps[i][1]}."
        elif kind == "forget":
            i = rng.randrange(len(vps))
            zh = f"别忘了{vps[i][0]}。"
            en = f"Don't forget to {vps[i][1]}."
        else:
            ic, ir = rng.randrange(len(B.IF_CLAUSES)), rng.randrange(len(B.IF_RESPONSES))
            zh = f"如果您{B.IF_CLAUSES[ic][0]}，{B.IF_RESPONSES[ir][0]}。"
            en = f"If you {B.IF_CLAUSES[ic][1]}, {B.IF_RESPONSES[ir][1]}."
        direction = "zh2en" if rng.random() < 0.5 else "en2zh"
        if _emit_pair(bld, zh, en, direction, "tr_imperative", rng=rng):
            got += 1
    print(f"[tr_imperative] emitted={got} tries={tries}", flush=True)


_TECH_SUBJ_SKIP = {
    "任务": {"status", "auth", "notify"},
    "调度器": {"status", "auth", "notify", "cache"},
    "缓存": {"status", "auth", "notify"},
    "客户端": {"clean", "cache"},
    "数据库": {"notify", "auth"},
}


def gen_tech(bld: Builder, target: int) -> None:
    rng = bld.rng
    got = 0
    tries = 0
    cond_by_cat: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for czh, cen, cats in B.TECH_COND:
        for cat in cats:
            cond_by_cat[cat].append((czh, cen))
    while got < target and tries < target * 40:
        tries += 1
        szh, sen = rng.choice(B.TECH_SUBJ)
        vzh, ven, cat = rng.choice(B.TECH_VERB)
        if cat in _TECH_SUBJ_SKIP.get(szh, set()):
            continue
        czh, cen = rng.choice(cond_by_cat[cat])
        en = f"{sen} {ven} {cen}."
        zh = f"当{czh}，{szh}会{vzh}。"
        direction = "zh2en" if rng.random() < 0.5 else "en2zh"
        if _emit_pair(bld, zh, en, direction, "tr_tech", rng=rng):
            got += 1
    print(f"[tr_tech] emitted={got} tries={tries}", flush=True)


def gen_contract(bld: Builder, target: int) -> None:
    rng = bld.rng
    got = 0
    tries = 0
    parties = [("甲方", "Party A"), ("乙方", "Party B")]
    while got < target and tries < target * 40:
        tries += 1
        pi = rng.randrange(2)
        szh, sen = parties[pi]
        ozh, oen = parties[1 - pi]
        azh, aen = rng.choice(B.CON_ACTION)
        tzh, ten = rng.choice(B.CON_TIME)
        n, nzh, nen = rng.choice(B.CON_DUR)
        uzh, uen = rng.choice(B.CON_UNIT)
        kind = rng.choice(["obligation", "obligation", "obligation", "breach"])
        if kind == "obligation":
            en = f"{sen} shall {aen} within {nen} {uen} {ten}."
            zh = f"{szh}应在{tzh}{nzh}个{uzh}内{azh}。"
        else:
            en = (f"If {sen} fails to {aen} within the agreed period, "
                  f"{oen} shall have the right to hold it liable for breach of contract.")
            zh = f"如果{szh}未能在约定期限内{azh}，{ozh}有权要求其承担违约责任。"
        direction = "zh2en" if rng.random() < 0.5 else "en2zh"
        if _emit_pair(bld, zh, en, direction, "tr_contract", rng=rng):
            got += 1
    print(f"[tr_contract] emitted={got} tries={tries}", flush=True)


def _day_on(den: str) -> str:
    return den if den.startswith(("next ", "this ")) else "on " + den


def _place_prep(pen: str) -> str:
    if pen == "online":
        return "online"
    if pen.startswith(("the company headquarters", "the training center")):
        return "at " + pen
    return "in " + pen


def gen_schedule(bld: Builder, target: int) -> None:
    rng = bld.rng
    got = 0
    tries = 0
    while got < target and tries < target * 40:
        tries += 1
        kind = rng.choice(["postpone", "due", "moved", "moved2", "confirm", "held", "at"])
        ev_zh, ev_en = rng.choice(B.EVENTS)
        dzh, den = rng.choice(B.DAYS)
        d2zh, d2en = rng.choice(B.DAYS)
        rzh, ren = rng.choice(B.REASONS)
        if kind == "postpone":
            zh = f"{ev_zh}改到{d2zh}举行，因为{rzh}。"
            en = f"The {ev_en} has been moved to {d2en} because of {ren}."
        elif kind == "due":
            zh = f"原定{dzh}举行的{ev_zh}因{rzh}推迟到{d2zh}。"
            en = f"The {ev_en} originally scheduled for {den} has been postponed to {d2en} due to {ren}."
        elif kind == "moved":
            zh = f"由于{rzh}，{ev_zh}将改到{d2zh}。"
            en = f"Due to {ren}, the {ev_en} will be moved to {d2en}."
        elif kind == "moved2":
            zh = f"{ev_zh}推迟到{d2zh}，因为{rzh}。"
            en = f"The {ev_en} has been postponed to {d2en} because of {ren}."
        elif kind == "confirm":
            zh = f"请确认您能否参加定于{dzh}举行的{ev_zh}。"
            en = f"Please confirm whether you can attend the {ev_en} scheduled for {den}."
        elif kind == "held":
            pzh, pen = rng.choice(B.PLACES)
            zh = f"{ev_zh}将于{dzh}在{pzh}举行。"
            en = f"The {ev_en} will be held {_place_prep(pen)} {_day_on(den)}."
        else:
            tzh, ten = rng.choice(B.TIMES)
            zh = f"{ev_zh}定于{dzh}{tzh}举行。"
            en = f"The {ev_en} is scheduled for {ten} {_day_on(den)}."
        if len(en) > MAX_TRANSLATION_CHARS and kind in ("due", "postpone", "moved2"):
            # long event names: skip a few
            if rng.random() < 0.5:
                continue
        direction = "zh2en" if rng.random() < 0.5 else "en2zh"
        if _emit_pair(bld, zh, en, direction, "tr_schedule", rng=rng):
            got += 1
    print(f"[tr_schedule] emitted={got} tries={tries}", flush=True)


def gen_news(bld: Builder, target: int) -> None:
    rng = bld.rng
    got = 0
    tries = 0
    while got < target and tries < target * 30:
        tries += 1
        kind = rng.choice(["according", "according", "reported", "latest", "announce"])
        czh, cen, _isdata = rng.choice(B.NEWS_CONTENT)
        if kind == "reported":
            zh = f"据报道，{czh}。"
            en = f"It is reported that {cen}."
        elif kind == "latest":
            zh = f"最新消息显示，{czh}。"
            en = f"The latest news shows that {cen}."
        elif kind == "announce":
            srcs = [s for s in B.NEWS_SOURCE if s[2] == "announce"]
            szh, sen, _cap = rng.choice(srcs)
            zh = f"{szh}表示，{czh}。"
            en = f"{sen[0].upper() + sen[1:]} said that {cen}."
        else:
            szh, sen, _cap = rng.choice(B.NEWS_SOURCE)
            zh = f"据{szh}消息，{czh}。"
            en = f"According to {sen}, {cen}."
        direction = "zh2en" if rng.random() < 0.5 else "en2zh"
        if _emit_pair(bld, zh, en, direction, "tr_news", rng=rng):
            got += 1
    print(f"[tr_news] emitted={got} tries={tries}", flush=True)


# ---- family paragraphs: compose 3-5 sentences from one family -------------
def _daily_sentence(rng: random.Random) -> tuple[str, str] | None:
    szh, sen, is3 = rng.choice(B.T_SUBJ)
    act_zh, base, past, sg = rng.choice(B.T_ACT)
    tzh, ten, tense = rng.choice(B.T_TIME)
    form = rng.choice(["aff", "aff", "q"]) if tense == "pres" else rng.choice(["aff", "neg", "q"])
    if form == "q" and sen == "I":
        return None
    if tense == "pres":
        v = sg if is3 else base
        aux = "does" if is3 else "do"
        en = f"{sen.capitalize()} {v} {ten}." if form == "aff" else f"{aux.capitalize()} {sen} {base} {ten}?"
    elif tense == "past":
        if form == "aff":
            en = f"{sen.capitalize()} {past} {ten}."
        elif form == "neg":
            en = f"{sen.capitalize()} did not {base} {ten}."
        else:
            en = f"Did {sen} {base} {ten}?"
    else:
        if form == "aff":
            en = f"{sen.capitalize()} will {base} {ten}."
        elif form == "neg":
            en = f"{sen.capitalize()} will not {base} {ten}."
        else:
            en = f"Will {sen} {base} {ten}?"
    extra = "了" if tense == "past" else ""
    if form == "q":
        zh = f"{szh}{tzh}{act_zh}{extra}吗？"
    elif form == "neg":
        neg = "没" if tense == "past" else "不会"
        zh = f"{szh}{tzh}{neg}{act_zh}。"
    else:
        zh = f"{szh}{tzh}{act_zh}{extra}。"
    return zh, en


def _imperative_sentence(rng: random.Random) -> tuple[str, str]:
    vps = B.VP
    kind = rng.choice(["please", "please", "before", "before", "remember", "forget", "if"])
    if kind == "please":
        i, j = rng.sample(range(len(vps)), 2)
        return f"请{vps[i][0]}，并{vps[j][0]}。", f"Please {vps[i][1]} and {vps[j][1]}."
    if kind == "before":
        i, j = rng.sample(range(len(vps)), 2)
        return f"在{vps[i][0]}之前，请{vps[j][0]}。", f"Before {vps[i][2]}, please {vps[j][1]}."
    if kind == "remember":
        i = rng.randrange(len(vps))
        return f"记得{vps[i][0]}。", f"Remember to {vps[i][1]}."
    if kind == "forget":
        i = rng.randrange(len(vps))
        return f"别忘了{vps[i][0]}。", f"Don't forget to {vps[i][1]}."
    ic, ir = rng.randrange(len(B.IF_CLAUSES)), rng.randrange(len(B.IF_RESPONSES))
    return (f"如果您{B.IF_CLAUSES[ic][0]}，{B.IF_RESPONSES[ir][0]}。",
            f"If you {B.IF_CLAUSES[ic][1]}, {B.IF_RESPONSES[ir][1]}.")


def _tech_sentence(rng: random.Random) -> tuple[str, str] | None:
    cond_by_cat: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for czh, cen, cats in B.TECH_COND:
        for cat in cats:
            cond_by_cat[cat].append((czh, cen))
    for _ in range(20):
        szh, sen = rng.choice(B.TECH_SUBJ)
        vzh, ven, cat = rng.choice(B.TECH_VERB)
        if cat in _TECH_SUBJ_SKIP.get(szh, set()):
            continue
        czh, cen = rng.choice(cond_by_cat[cat])
        return f"当{czh}，{szh}会{vzh}。", f"{sen} {ven} {cen}."
    return None


def _contract_sentence(rng: random.Random) -> tuple[str, str]:
    parties = [("甲方", "Party A"), ("乙方", "Party B")]
    pi = rng.randrange(2)
    szh, sen = parties[pi]
    ozh, oen = parties[1 - pi]
    azh, aen = rng.choice(B.CON_ACTION)
    tzh, ten = rng.choice(B.CON_TIME)
    n, nzh, nen = rng.choice(B.CON_DUR)
    uzh, uen = rng.choice(B.CON_UNIT)
    if rng.random() < 0.25:
        return (f"如果{szh}未能在约定期限内{azh}，{ozh}有权要求其承担违约责任。",
                f"If {sen} fails to {aen} within the agreed period, "
                f"{oen} shall have the right to hold it liable for breach of contract.")
    return (f"{szh}应在{tzh}{nzh}个{uzh}内{azh}。",
            f"{sen} shall {aen} within {nen} {uen} {ten}.")


def _schedule_sentence(rng: random.Random) -> tuple[str, str]:
    kind = rng.choice(["postpone", "due", "moved", "moved2", "confirm", "held", "at"])
    ev_zh, ev_en = rng.choice(B.EVENTS)
    dzh, den = rng.choice(B.DAYS)
    d2zh, d2en = rng.choice(B.DAYS)
    rzh, ren = rng.choice(B.REASONS)
    if kind == "postpone":
        return f"{ev_zh}改到{d2zh}举行，因为{rzh}。", f"The {ev_en} has been moved to {d2en} because of {ren}."
    if kind == "due":
        return (f"原定{dzh}举行的{ev_zh}因{rzh}推迟到{d2zh}。",
                f"The {ev_en} originally scheduled for {den} has been postponed to {d2en} due to {ren}.")
    if kind == "moved":
        return f"由于{rzh}，{ev_zh}将改到{d2zh}。", f"Due to {ren}, the {ev_en} will be moved to {d2en}."
    if kind == "moved2":
        return f"{ev_zh}推迟到{d2zh}，因为{rzh}。", f"The {ev_en} has been postponed to {d2en} because of {ren}."
    if kind == "confirm":
        return (f"请确认您能否参加定于{dzh}举行的{ev_zh}。",
                f"Please confirm whether you can attend the {ev_en} scheduled for {den}.")
    if kind == "held":
        pzh, pen = rng.choice(B.PLACES)
        return (f"{ev_zh}将于{dzh}在{pzh}举行。",
                f"The {ev_en} will be held {_place_prep(pen)} {_day_on(den)}.")
    tzh, ten = rng.choice(B.TIMES)
    return f"{ev_zh}定于{dzh}{tzh}举行。", f"The {ev_en} is scheduled for {ten} {_day_on(den)}."


def _news_sentence(rng: random.Random) -> tuple[str, str]:
    kind = rng.choice(["according", "according", "reported", "latest", "announce"])
    czh, cen, _isdata = rng.choice(B.NEWS_CONTENT)
    if kind == "reported":
        return f"据报道，{czh}。", f"It is reported that {cen}."
    if kind == "latest":
        return f"最新消息显示，{czh}。", f"The latest news shows that {cen}."
    if kind == "announce":
        srcs = [s for s in B.NEWS_SOURCE if s[2] == "announce"]
        szh, sen, _cap = rng.choice(srcs)
        return f"{szh}表示，{czh}。", f"{sen[0].upper() + sen[1:]} said that {cen}."
    szh, sen, _cap = rng.choice(B.NEWS_SOURCE)
    return f"据{szh}消息，{czh}。", f"According to {sen}, {cen}."


_FAMILY_FNS = [
    ("daily", _daily_sentence, 0.24),
    ("imperative", _imperative_sentence, 0.18),
    ("tech", _tech_sentence, 0.24),
    ("contract", _contract_sentence, 0.14),
    ("schedule", _schedule_sentence, 0.10),
    ("news", _news_sentence, 0.10),
]


def gen_family_para(bld: Builder, target: int) -> None:
    rng = bld.rng
    names = [x[0] for x in _FAMILY_FNS]
    weights = [x[2] for x in _FAMILY_FNS]
    fns = {x[0]: x[1] for x in _FAMILY_FNS}
    got = 0
    tries = 0
    while got < target and tries < target * 30:
        tries += 1
        fam = rng.choices(names, weights=weights, k=1)[0]
        fn = fns[fam]
        direction = "zh2en" if rng.random() < 0.5 else "en2zh"
        if direction == "zh2en":
            k = 3 if rng.random() < 0.85 else 2
        else:
            k = rng.choice([4, 4, 5])
        zhs: list[str] = []
        ens: list[str] = []
        seen_zh: set[str] = set()
        for _ in range(k * 8):
            if len(zhs) >= k:
                break
            s = fn(rng)
            if s is None:
                continue
            z, e = s
            if z in seen_zh:
                continue
            seen_zh.add(z)
            zhs.append(z)
            ens.append(e)
        if len(zhs) < k:
            continue
        zh = "".join(zhs)
        en = " ".join(ens)
        if direction == "zh2en":
            if len(en) > MAX_TRANSLATION_CHARS - 6 or len(zh) > 260:
                continue
            body, ans = zh, en
        else:
            if len(zh) > MAX_TRANSLATION_CHARS - 6 or len(en) > 420:
                continue
            body, ans = en, zh
        prompt = rng.choice(B.ZH2EN_PARA if direction == "zh2en" else B.EN2ZH_PARA).format(body=body)
        okv, _reason = validate_translation(prompt, ans, body, direction)
        if not okv:
            continue
        if bld.emit(prompt, ans, "translation", "translation_syn", "tr_family_para", new=True, body=body):
            got += 1
    print(f"[tr_family_para] emitted={got} tries={tries}", flush=True)


# ---------------------------------------------------------------------------
# NEW vocabulary MCQ / QA generators
# ---------------------------------------------------------------------------
VOCAB_SYN_TMPL = [
    "The word '{w}' is closest in meaning to:",
    "Which word is closest in meaning to '{w}'?",
    "Choose the synonym of '{w}':",
    "'{w}' means:",
    "The word '{w}' means:",
    "'{w}' is closest in meaning to:",
    "Which word has the same meaning as '{w}'?",
    "Select the word that is closest in meaning to '{w}':",
    "What is the best synonym for '{w}'?",
    "Which of these words means about the same as '{w}'?",
]
VOCAB_ANT_TMPL = [
    "The word '{w}' is opposite in meaning to:",
    "Which word is opposite in meaning to '{w}'?",
    "Choose the antonym of '{w}':",
    "Which word is most nearly opposite to '{w}'?",
    "'{w}' is the opposite of:",
    "The word '{w}' means the opposite of:",
    "Which word has the opposite meaning of '{w}'?",
    "What is the best antonym for '{w}'?",
    "Which of these words means the opposite of '{w}'?",
]
VOCAB_DEF_TMPL = [
    "Which word means '{g}'?",
    "Which word is closest to the meaning '{g}'?",
    "Choose the word that means '{g}':",
    "Which word can be defined as '{g}'?",
    "Select the word that means '{g}':",
    "Which of these words means '{g}'?",
    "Pick the word that best matches the meaning '{g}':",
]
GAP_TMPL = [
    "{s}",
    "Choose the word that best completes: {s}",
    "Fill in the blank with the best option: {s}",
    "Select the word that best fits the sentence: {s}",
    "Which word best completes the sentence? {s}",
]
USAGE_TMPL = [
    "Which sentence uses '{w}' correctly?",
    "In which sentence is '{w}' used correctly?",
    "Choose the sentence in which '{w}' is used correctly:",
]
PERSON_TMPL = [
    "'{w}' describes someone who:",
    "The word '{w}' best describes someone who:",
]
MORPH_ASK = {
    "plural": ["What is the plural of '{w}'?", "What's the plural form of '{w}'?",
               "Give the plural of '{w}'."],
    "past": ["What is the past tense of '{w}'?", "What's the past tense of '{w}'?",
             "Give the past tense of '{w}'.", "The past tense of '{w}' is ___."],
    "participle": ["Give the past participle of '{w}'.", "What's the past participle of '{w}'?",
                   "The past participle of '{w}' is ___."],
    "comparative": ["What is the comparative form of '{w}'?", "Give the comparative form of '{w}'."],
}


def _wrong_forms(kind: str, word: str, form: str) -> list[str]:
    pools = {
        "plural": [word + "s", word + "es", word + "ies", word + "ves", word, word + "'s"],
        "past": [word + "ed", word + "d", word + "ied", word + "ing", word, word[:-1] + "ed"],
        "participle": [word + "ed", word + "en", word + "d", word + "ing", word, word + "n"],
        "comparative": [word + "er", "more " + word, word + "est", "most " + word, word,
                        word[:-1] + "ier" if word.endswith("y") else word + "ier"],
    }
    return list(dict.fromkeys(w for w in pools[kind] if w != form))


def _vocab_pools():
    words = sorted({w for e in B.VOCAB for w in (e[0], e[1], e[2])})
    groups: dict[str, set[str]] = {}
    for w, syn, ant, grp, _pos, _gloss in B.VOCAB:
        for x in (w, syn, ant):
            groups.setdefault(x, set()).add(grp)
    return words, groups


def _pick_distractors(rng: random.Random, pool: list[str], banned: set[str],
                      target_groups: set[str], groups: dict[str, set[str]], k: int = 3) -> list[str] | None:
    cands = [w for w in pool
             if w not in banned and not (groups.get(w, set()) & target_groups)]
    if len(cands) < k:
        return None
    return rng.sample(cands, k)


def _vocab_items(rng: random.Random) -> dict[str, list[tuple[str, list[str], str]]]:
    """Return {category: [(question, options, correct), ...]} for the vocab MCQs."""
    words, groups = _vocab_pools()
    base_words = [e[0] for e in B.VOCAB]
    out: dict[str, list[tuple[str, list[str], str]]] = collections.defaultdict(list)

    for word, syn, ant, grp, pos, gloss in B.VOCAB:
        tg = {grp}
        banned = {word, syn, ant}
        for tmpl in VOCAB_SYN_TMPL:
            wrong = _pick_distractors(rng, words, banned, tg, groups)
            if wrong:
                out["vocab_syn"].append((tmpl.format(w=word), [syn] + wrong, syn))
        for tmpl in VOCAB_ANT_TMPL:
            wrong = _pick_distractors(rng, words, banned, tg, groups)
            if wrong:
                out["vocab_ant"].append((tmpl.format(w=word), [ant] + wrong, ant))
        same_pos = [w for w in base_words if any(e[0] == w and e[4] == pos for e in B.VOCAB)]
        for tmpl in VOCAB_DEF_TMPL:
            wrong = _pick_distractors(rng, same_pos, {word}, tg, groups)
            if wrong:
                out["vocab_def"].append((tmpl.format(g=gloss), [word] + wrong, word))

    for sentence, correct, w1, w2, w3 in B.GAP_ITEMS:
        for tmpl in GAP_TMPL:
            out["vocab_gap"].append((tmpl.format(s=sentence), [correct, w1, w2, w3], correct))

    for word, correct, w1, w2, w3 in B.PERSON_ADJ:
        for tmpl in PERSON_TMPL:
            out["vocab_person"].append((tmpl.format(w=word), [correct, w1, w2, w3], correct))

    for word, correct, w1, w2, w3 in B.USAGE_ITEMS:
        for tmpl in USAGE_TMPL:
            out["vocab_usage"].append((tmpl.format(w=word), [correct, w1, w2, w3], correct))

    for kind, entries in B.MORPH.items():
        for word, form in entries:
            wrongs = _wrong_forms(kind, word, form)
            if len(wrongs) < 3:
                continue
            for tmpl in MORPH_ASK[kind]:
                out["vocab_morph"].append((tmpl.format(w=word), [form] + rng.sample(wrongs, 3), form))
    return out


def gen_vocab(bld: Builder, target: int) -> None:
    rng = bld.rng
    items_by_cat = _vocab_items(rng)
    cats = list(items_by_cat.keys())
    for c in cats:
        rng.shuffle(items_by_cat[c])
    got = 0
    # round-robin across categories so no single category dominates
    idx = {c: 0 for c in cats}
    active = [c for c in cats if items_by_cat[c]]
    while got < target and active:
        for c in list(active):
            if got >= target:
                break
            lst = items_by_cat[c]
            if idx[c] >= len(lst):
                active.remove(c)
                continue
            q, opts, correct = lst[idx[c]]
            idx[c] += 1
            orders = 5 if c in ("vocab_syn", "vocab_ant") else 4
            for prompt, letter in mcq_variants(rng, q, opts, correct, orders=orders):
                if got >= target:
                    break
                if bld.emit(prompt, letter, "vocab", "syn_vocab", c, new=True):
                    got += 1
    print(f"[syn_vocab] emitted={got} target={target}", flush=True)


def gen_grammar(bld: Builder, target: int) -> None:
    rng = bld.rng
    items: list[tuple[str, list[str], str, str]] = []
    for q, c, w1, w2, w3 in B.G_FIXED + B.G_FIXED_EXTRA:
        if "___" not in q:
            continue
        items.append((q, [c, w1, w2, w3], c, "grammar_fixed"))
    for c, w1, w2, w3 in B.G_CORRECT:
        for pref in ["Choose the correct sentence:", "Which sentence is grammatically correct?",
                     "Identify the grammatically correct sentence:",
                     "Select the grammatically correct sentence:",
                     "Which sentence has no grammar error?"]:
            items.append((pref, [c, w1, w2, w3], c, "grammar_correct"))
    rng.shuffle(items)
    got = 0
    n_fixed_cap = int(target * 0.04)
    for q, opts, c, where in items:
        if got >= n_fixed_cap:
            break
        for prompt, letter in mcq_variants(rng, q, opts, c, orders=3):
            if got >= n_fixed_cap:
                break
            if bld.emit(prompt, letter, "grammar", "syn_grammar", where, new=True):
                got += 1
    print(f"[syn_grammar] fixed+correct rows={got}", flush=True)

    # generated "Choose the correct sentence" items from the tense banks
    n_generated = int(target * 0.45)
    prefixes = ["Choose the correct sentence:", "Which sentence is grammatically correct?",
                "Identify the grammatically correct sentence:"]
    gen_got = 0
    tries = 0
    while gen_got < n_generated and tries < n_generated * 40:
        tries += 1
        kind = rng.choice(["pres", "pres", "past", "past", "fut", "fut", "cont"])
        base, sg, past, ing, comp = rng.choice(B.G_VERBS)
        s, is3 = rng.choice(B.G_SUBJ)
        v = sg if is3 else base
        v_bad = base if is3 else sg
        prefix = rng.choice(prefixes)
        if kind == "pres":
            ten = rng.choice(B.G_TIME_PRES)
            correct = f"{s} {v} {comp} {ten}."
            wrongs = [f"{s} {v_bad} {comp} {ten}.", f"{s} {ing} {comp} {ten}.",
                      f"{s} {past} {comp} {ten}."]
        elif kind == "past":
            ten = rng.choice(B.G_TIME_PAST)
            correct = f"{s} {past} {comp} {ten}."
            wrongs = [f"{s} {base} {comp} {ten}.", f"{s} {ing} {comp} {ten}.",
                      f"{s} did {past} {comp} {ten}."]
        elif kind == "fut":
            ten = rng.choice(B.G_TIME_FUT)
            correct = f"{s} will {base} {comp} {ten}."
            wrongs = [f"{s} will {sg} {comp} {ten}.", f"{s} will {past} {comp} {ten}.",
                      f"{s} will {ing} {comp} {ten}."]
        else:
            be_c = "am" if s == "I" else ("is" if is3 else "are")
            be_w = [x for x in ("am", "is", "are") if x != be_c]
            correct = f"{s} {be_c} {ing} {comp} now."
            wrongs = [f"{s} {be_w[0]} {ing} {comp} now.", f"{s} {be_w[1]} {ing} {comp} now.",
                      f"{s} {be_c} {base} {comp} now."]
        if len(set([correct] + wrongs)) < 4:
            continue
        for prompt, letter in mcq_variants(rng, prefix, [correct] + wrongs, correct, orders=3):
            if gen_got >= n_generated:
                break
            if bld.emit(prompt, letter, "grammar", "syn_grammar", "grammar_correct_gen", new=True):
                gen_got += 1
    got += gen_got
    print(f"[syn_grammar] correct_gen rows={gen_got} tries={tries}", flush=True)

    # tense / aspect families (new verb + subject + time banks)
    forms = {"pres": ["aff", "neg"], "past": ["aff", "neg"], "fut": ["aff", "neg"], "cont": ["aff"]}
    tries = 0
    while got < target and tries < target * 30:
        tries += 1
        kind = rng.choice(["pres", "pres", "past", "past", "past", "fut", "fut", "cont"])
        base, sg, past, ing, comp = rng.choice(B.G_VERBS)
        s, is3 = rng.choice(B.G_SUBJ)
        form = rng.choice(forms[kind])
        if kind == "pres":
            ten = rng.choice(B.G_TIME_PRES)
            if form == "aff":
                correct = sg if is3 else base
                wrongs = [past, ing, f"to {base}", f"was {ing}", f"is {ing}", f"are {ing}",
                          f"do {base}", f"does {base}", f"did {base}", f"will {base}", f"is {base}"]
            else:
                correct = ("does not " if is3 else "do not ") + base
                wrongs = [base, sg, past, ing, "is not " + ing, "are not " + ing, "not " + base,
                          "doesn't " + sg, "don't " + sg, "did not " + base, "will not " + base]
            q = f"{s} ___ {comp} {ten}."
        elif kind == "past":
            ten = rng.choice(B.G_TIME_PAST)
            if form == "aff":
                correct = past
                wrongs = [base, sg, ing, f"to {base}", f"is {ing}", f"are {ing}", f"was {ing}",
                          "did " + base, "have " + past, "will " + base]
            else:
                correct = "did not " + base
                wrongs = [base, sg, past, ing, f"was not {ing}", f"were not {ing}", "not " + base,
                          "does not " + base, "do not " + base, "will not " + base]
            q = f"{s} ___ {comp} {ten}."
        elif kind == "fut":
            ten = rng.choice(B.G_TIME_FUT)
            if form == "aff":
                correct = "will " + base
                wrongs = [base, sg, past, f"is {ing}", f"are {ing}", f"was {ing}", f"would {base}",
                          "shall " + past]
            else:
                correct = "will not " + base
                wrongs = [base, sg, past, f"is {ing}", f"are {ing}", f"was {ing}",
                          "do not " + base, "does not " + base, "would not " + base]
            q = f"{s} ___ {comp} {ten}."
        else:
            correct = ("am " if s == "I" else ("is " if is3 else "are ")) + ing
            wrongs = ["is " + ing, "are " + ing, "am " + ing, "was " + ing, "were " + ing,
                      ing, "be " + ing]
            q = f"Look! {s} ___ {comp} now."
        wrongs = list(dict.fromkeys(w for w in wrongs if w != correct))
        if len(wrongs) < 3:
            continue
        opts = [correct] + rng.sample(wrongs, 3)
        for prompt, letter in mcq_variants(rng, q, opts, correct, orders=3):
            if got >= target:
                break
            if bld.emit(prompt, letter, "grammar", "syn_grammar", "grammar_tense", new=True):
                got += 1
    print(f"[syn_grammar] total={got} target={target} tries={tries}", flush=True)


# ---------------------------------------------------------------------------
# NEW short-answer QA generator
# ---------------------------------------------------------------------------
def _ans(text: str) -> str:
    text = str(text).strip()
    return text if text.endswith((".", "!", "?")) else text + "."


def _qa_items(rng: random.Random) -> list[tuple[str, str, str]]:
    items: list[tuple[str, str, str]] = []
    for c, cap in B.CAPITALS:
        for tmpl in ["Which city is the capital of {c}?", "Name the capital city of {c}.",
                     "What city serves as the capital of {c}?", "The capital of {c} is ___.",
                     "What is the capital city of {c}?"]:
            items.append((tmpl.format(c=c), _ans(cap), "qa_capital"))
    for a, full in B.ACRONYMS:
        for tmpl in ["What does {a} stand for?", "What is the full form of {a}?",
                     "Give the full form of the abbreviation '{a}'.", "Expand the abbreviation {a}.",
                     "What do the letters {a} stand for?"]:
            items.append((tmpl.format(a=a), _ans(full), "qa_acronym"))
    for c, cur in B.CURRENCIES:
        for tmpl in ["What is the currency of {c}?", "Which currency is used in {c}?",
                     "What is the official currency of {c}?"]:
            items.append((tmpl.format(c=c), _ans(cur), "qa_currency"))
    for q, a in B.SCIENCE_QA:
        items.append((q, _ans(a), "qa_science"))
        if q.endswith("?"):
            for suf in (" Answer briefly.", " Give a short answer."):
                items.append((q + suf, _ans(a), "qa_science"))
    for q, a in B.HISTORY_QA:
        items.append((q, _ans(a), "qa_history"))
        if q.endswith("?"):
            for suf in (" Answer briefly.", " Give a short answer."):
                items.append((q + suf, _ans(a), "qa_history"))
    for q, a in B.TECH_QA:
        items.append((q, _ans(a), "qa_tech"))
        if q.endswith("?"):
            for suf in (" Answer briefly.", " Give a short answer."):
                items.append((q + suf, _ans(a), "qa_tech"))
    for q, a in B.MISC_QA:
        items.append((q, _ans(a), "qa_misc"))
        if q.endswith("?"):
            for suf in (" Answer briefly.", " Give a short answer."):
                items.append((q + suf, _ans(a), "qa_misc"))
    for present, past in B.REWRITE:
        items.append((f"Rewrite the sentence in the past tense: '{present}'", _ans(past), "qa_rewrite"))
        items.append((f"Change this sentence to the past tense: '{present}'", _ans(past), "qa_rewrite"))
    # word forms
    for kind, entries in B.MORPH.items():
        for word, form in entries:
            if kind == "plural":
                for tmpl in ["What is the plural of '{w}'?", "What's the plural form of '{w}'?",
                             "Give the plural of '{w}'.", "Write the plural of '{w}'."]:
                    items.append((tmpl.format(w=word), _ans(form), "qa_form"))
            elif kind == "past":
                for tmpl in ["What is the past tense of '{w}'?", "What's the past tense of '{w}'?",
                             "Give the past tense of '{w}'.", "The past tense of '{w}' is ___.",
                             "Change '{w}' to the past tense."]:
                    items.append((tmpl.format(w=word), _ans(form), "qa_form"))
            elif kind == "participle":
                for tmpl in ["Give the past participle of '{w}'.", "What's the past participle of '{w}'?",
                             "The past participle of '{w}' is ___.", "Write the past participle of '{w}'."]:
                    items.append((tmpl.format(w=word), _ans(form), "qa_form"))
            else:
                for tmpl in ["What is the comparative form of '{w}'?", "Give the comparative form of '{w}'.",
                             "What is the comparative of '{w}'?"]:
                    items.append((tmpl.format(w=word), _ans(form), "qa_form"))
    # vocabulary QA (synonym / antonym / definition)
    for word, syn, ant, _grp, pos, gloss in B.VOCAB:
        for tmpl in ["Give a synonym of '{w}'.", "Name a synonym of '{w}'.",
                     "What is a synonym of '{w}'?", "Which word is a synonym of '{w}'?",
                     "Give a word that means the same as '{w}'.", "Provide a synonym for '{w}'."]:
            items.append((tmpl.format(w=word), _ans(syn), "qa_vocab"))
        for tmpl in ["Give the antonym of '{w}'.", "Name the opposite of '{w}'.",
                     "What is the opposite of '{w}'?", "Which word is the opposite of '{w}'?",
                     "Give a word that means the opposite of '{w}'.", "Provide an antonym for '{w}'."]:
            items.append((tmpl.format(w=word), _ans(ant), "qa_vocab"))
        meaning = f"It means to {gloss}." if pos == "verb" else f"It means {gloss}."
        for tmpl in ["What does '{w}' mean?", "What is the meaning of '{w}'?",
                     "Define '{w}' in a short sentence.", "In one sentence, what does '{w}' mean?",
                     "What does the word '{w}' mean?", "Explain the meaning of '{w}'."]:
            items.append((tmpl.format(w=word), _ans(meaning), "qa_vocab"))
    # arithmetic
    for a in range(2, 31):
        for b in range(2, 31):
            for tmpl in ["What is {a} multiplied by {b}?", "What is {a} times {b}?",
                         "Calculate {a} × {b}.", "What is the product of {a} and {b}?",
                         "Multiply {a} by {b}.", "What is {a} * {b}?"]:
                items.append((tmpl.format(a=a, b=b), _ans(a * b), "qa_arith"))
    for a in range(11, 260, 7):
        for b in range(12, 260, 8):
            for tmpl in ["What is {a} plus {b}?", "Calculate {a} + {b}.",
                         "What is the sum of {a} and {b}?", "Add {a} and {b}."]:
                items.append((tmpl.format(a=a, b=b), _ans(a + b), "qa_arith"))
    for a in range(55, 420, 9):
        for b in range(10, 70, 5):
            items.append((f"What is {a} minus {b}?", _ans(a - b), "qa_arith"))
            items.append((f"Subtract {b} from {a}.", _ans(a - b), "qa_arith"))
    for p in (5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 75, 80, 90):
        for n in range(40, 601, 20):
            if p * n % 100 == 0:
                for tmpl in ["What is {p}% of {n}?", "Calculate {p} percent of {n}."]:
                    items.append((tmpl.format(p=p, n=n), _ans(p * n // 100), "qa_arith"))
    for n in [4, 9, 16, 25, 36, 49, 64, 81, 100, 121, 144, 169, 196, 225, 256, 289, 324, 361,
              400, 441, 484, 529, 576, 625, 676, 729, 784, 841, 900]:
        root = int(round(n ** 0.5))
        for tmpl in ["Compute the square root of {n}.", "Find the square root of {n}.",
                     "What number multiplied by itself equals {n}?"]:
            items.append((tmpl.format(n=n), _ans(root), "qa_arith"))
    for a in (2, 3, 4, 5, 10):
        for b in range(2, 11):
            v = a ** b
            if v > 10000:
                continue
            for tmpl in ["What is {a} raised to the power of {b}?", "Calculate {a}^{b}."]:
                items.append((tmpl.format(a=a, b=b), _ans(v), "qa_arith"))
    for a in range(2, 41):
        for tmpl in ["What is {a} squared?", "What is {a} multiplied by itself?"]:
            items.append((tmpl.format(a=a), _ans(a * a), "qa_arith"))
    for a in range(2, 17):
        items.append((f"What is {a} cubed?", _ans(a ** 3), "qa_arith"))
    for a in (2, 3, 4, 5, 6, 7, 8):
        for x in range(1, 21):
            for b in (1, 2, 3, 5, 7, 9):
                c = a * x + b
                for tmpl in ["Solve for x: {a}x + {b} = {c}.", "If {a}x + {b} = {c}, what is x?"]:
                    items.append((tmpl.format(a=a, b=b, c=c), _ans(x), "qa_arith"))
    dec_a = [0.3, 0.45, 0.6, 0.75, 0.8, 0.9, 1.05, 1.2, 1.25, 1.4]
    dec_b = [0.25, 0.4, 0.55, 0.7, 0.85, 1.0, 1.1, 1.3, 1.5]
    for a in dec_a:
        for b in dec_b:
            big = a if a > b else b
            for tmpl in ["Which is larger: {a} or {b}?", "Which number is greater, {a} or {b}?"]:
                items.append((tmpl.format(a=a, b=b), _ans(big), "qa_arith"))
    for h in range(2, 13):
        for tmpl in ["How many minutes are there in {h} hours?", "Convert {h} hours to minutes."]:
            items.append((tmpl.format(h=h), _ans(h * 60), "qa_arith"))
    for h in range(13, 25):
        items.append((f"How many minutes are there in {h} hours?", _ans(h * 60), "qa_arith"))
    for d in range(2, 21):
        for tmpl in ["How many hours are there in {d} days?", "Convert {d} days to hours."]:
            items.append((tmpl.format(d=d), _ans(d * 24), "qa_arith"))
    for k in range(2, 41):
        for tmpl in ["How many grams are in {k} kilograms?", "Convert {k} kilograms to grams."]:
            items.append((tmpl.format(k=k), _ans(k * 1000), "qa_arith"))
    for k in range(2, 41):
        for tmpl in ["How many metres are in {k} kilometres?", "Convert {k} kilometres to metres."]:
            items.append((tmpl.format(k=k), _ans(k * 1000), "qa_arith"))
    for k in range(2, 31):
        for tmpl in ["How many millilitres are in {k} litres?", "Convert {k} litres to millilitres."]:
            items.append((tmpl.format(k=k), _ans(k * 1000), "qa_arith"))
    for n in range(12, 500, 2):
        items.append((f"What is half of {n}?", _ans(n // 2), "qa_arith"))
    for div in (2, 3, 4, 5, 6, 7, 8, 9, 10, 12):
        for q in range(2, 41):
            n = div * q
            for tmpl in ["What is {n} divided by {div}?", "Calculate {n} ÷ {div}."]:
                items.append((tmpl.format(n=n, div=div), _ans(q), "qa_arith"))
    return items


def gen_qa(bld: Builder, target: int) -> None:
    rng = bld.rng
    items = _qa_items(rng)
    rng.shuffle(items)
    got = 0
    for q, a, where in items:
        if got >= target:
            break
        if _BAD_TEXT.search(q) or _BAD_TEXT.search(a):
            continue
        if len(a) > 200 or len(q) < 6:
            continue
        if bld.emit(q, a, "qa", "syn_qa", where, new=True):
            got += 1
    print(f"[syn_qa] emitted={got} target={target} pool={len(items)}", flush=True)


# ===========================================================================
# main
# ===========================================================================
def _load_tokenizer(path: pathlib.Path):
    try:
        from tokenizers import Tokenizer
        if path.is_file():
            return Tokenizer.from_file(str(path))
    except Exception as exc:  # pragma: no cover - optional dependency
        print(f"[tokenizer] unavailable ({type(exc).__name__}: {exc}); using chars/3.5 estimate", flush=True)
    return None


def _write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _token_stats(rows: list[dict], tok) -> dict:
    if tok is not None:
        toks = [len(tok.encode(r["prompt"]).ids) + len(tok.encode(r["answer"]).ids) + 1 for r in rows]
        return {"rows": len(rows), "tokens": sum(toks),
                "mean_tokens": round(sum(toks) / max(1, len(toks)), 2)}
    chars = sum(len(r["prompt"]) + len(r["answer"]) for r in rows)
    est = int(round(chars / 3.5))
    return {"rows": len(rows), "tokens": est, "chars": chars,
            "mean_tokens": round(est / max(1, len(rows)), 2), "estimated": True}


def build(args) -> dict:
    t0 = time.time()
    root = pathlib.Path(args.repo_root).resolve()
    gated = pathlib.Path(args.gated_dir).resolve()
    out_dir = pathlib.Path(args.out_dir).resolve()
    sft_path = pathlib.Path(args.sft_mix).resolve()
    tok_path = pathlib.Path(args.tokenizer).resolve()

    print(f"[v31-en] seed={args.seed} repo={root}", flush=True)
    eval_prompts = load_eval_prompts(root)
    screen = PromptScreen(eval_prompts, near=args.near, label="eval")
    print(f"[eval] prompts={len(eval_prompts)} unique_norm={len(screen.exact)} "
          f"indexed={len(screen.sets)} short={len(screen.short)} near={args.near}", flush=True)

    trans_gated = read_jsonl(gated / GATED_FILES["translation"])
    vocab_rows = read_jsonl(gated / GATED_FILES["vocab"])
    grammar_rows = read_jsonl(gated / GATED_FILES["grammar"])
    qa_rows = read_jsonl(gated / GATED_FILES["qa"])
    v28_rows = read_jsonl(gated / GATED_FILES["syn_v28"])
    sft_rows = read_sft_translation_rows(sft_path)
    print(f"[src] gated translation={len(trans_gated)} vocab={len(vocab_rows)} grammar={len(grammar_rows)} "
          f"qa={len(qa_rows)} syn_v28={len(v28_rows)} sft_translation={len(sft_rows)}", flush=True)

    # existing prompt set (for "new rows must be new")
    existing: set[str] = set()
    for rows in (trans_gated, vocab_rows, grammar_rows, qa_rows, v28_rows, sft_rows):
        for r in rows:
            n = norm_prompt(r.get("prompt", ""))
            if n:
                existing.add(n)
    # existing translation bodies (new translations must not be near-copies)
    old_bodies: list[tuple[str, str]] = []
    for r in list(trans_gated) + list(sft_rows):
        prompt = normalize_ws(r.get("prompt", ""))
        d = detect_direction(prompt)
        if d is None:
            continue
        body = extract_body(prompt)
        if body:
            old_bodies.append(("old", body))
    old_screen = PromptScreen(old_bodies, near=0.90, label="old")
    print(f"[old] translation bodies={len(old_bodies)} unique={len(old_screen.exact)}", flush=True)

    tok = _load_tokenizer(tok_path)
    bld = Builder(args, screen, old_screen, existing, tokenizer=tok)

    # ---- existing translation (gated, then SFT-10.2 extras) ----------------
    gated_norm = {norm_prompt(r.get("prompt", "")) for r in trans_gated}
    process_gated_translation(bld, trans_gated, src="translation_gated")
    print(f"[existing] translation_gated rows={bld.got['gated_tr']}", flush=True)
    process_sft_translation(bld, sft_rows, gated_norm)
    print(f"[existing] translation_sft102 rows={bld.got['sft_tr']}", flush=True)

    # ---- existing explanation rows ----------------------------------------
    for rows, skill, src, where in [
        (vocab_rows, "vocab", "vocab_explain", "exp_vocab"),
        (grammar_rows, "grammar", "grammar_explain", "exp_grammar"),
        (qa_rows, "qa", "qa_explain", "exp_qa"),
    ]:
        ded = dedup_by_prompt_keep_longest(rows)
        process_explain(bld, ded, skill, src, where)
        print(f"[existing] {where} rows={bld.got[where]} (deduped from {len(rows)})", flush=True)

    # ---- NEW translation ---------------------------------------------------
    t_target = args.translation_synth
    n_single = int(round(t_target * 0.16))
    n_para = t_target - n_single
    n_pairs_single = min(2 * len(B.PAIRS), n_single)
    family_single = max(0, n_single - n_pairs_single)
    plan_single = [
        ("tr_pair_single", gen_pairs_single, n_pairs_single),
        ("tr_daily", gen_daily, int(family_single * 0.26)),
        ("tr_imperative", gen_imperative, int(family_single * 0.19)),
        ("tr_tech", gen_tech, int(family_single * 0.25)),
        ("tr_contract", gen_contract, int(family_single * 0.13)),
        ("tr_schedule", gen_schedule, int(family_single * 0.10)),
        ("tr_news", gen_news, int(family_single * 0.07)),
    ]
    for name, fn, tgt in plan_single:
        if tgt > 0:
            fn(bld, tgt)
    n_pair_para = int(round(n_para * 0.55))
    n_family_para = n_para - n_pair_para
    gen_pairs_para(bld, n_pair_para)
    gen_family_para(bld, n_family_para)
    new_tr_rows = sum(v for k, v in bld.got.items() if k.startswith("tr_"))
    print(f"[new] translation rows={new_tr_rows} (single target={n_single} para target={n_para})", flush=True)

    # ---- NEW syn (MCQ + short QA) -----------------------------------------
    gen_vocab(bld, args.syn_vocab)
    gen_grammar(bld, args.syn_grammar)
    gen_qa(bld, args.syn_qa)

    # ---- split into output files ------------------------------------------
    def take(srcs: set[str]) -> list[dict]:
        return [r for r in bld.rows if r["src"] in srcs]

    groups = {
        "translation": take({"translation_gated", "translation_sft102", "translation_syn"}),
        "english_vocab": take({"vocab_explain"}),
        "english_grammar": take({"grammar_explain"}),
        "english_qa": take({"qa_explain"}),
        "english_syn": take({"syn_vocab", "syn_grammar", "syn_qa"}),
    }
    files: dict[str, dict] = {}
    file_names = {
        "translation": "translation.gated.jsonl",
        "english_vocab": "english_vocab.gated.jsonl",
        "english_grammar": "english_grammar.gated.jsonl",
        "english_qa": "english_qa.gated.jsonl",
        "english_syn": "english_syn.gated.jsonl",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in groups.items():
        fp = out_dir / file_names[name]
        _write_jsonl(fp, rows)
        ts = _token_stats(rows, tok)
        files[name] = {"file": fp.name, "rows": len(rows), "tokens": ts["tokens"],
                       "mean_tokens": ts["mean_tokens"]}
        print(f"[write] {fp.name:28s} rows={len(rows):6d} tokens={ts['tokens']/1e6:6.3f}M "
              f"mean={ts['mean_tokens']}", flush=True)

    combined = [r for r in bld.rows]
    main_fp = out_dir / "english_v31.gated.jsonl"
    _write_jsonl(main_fp, combined)
    ts_all = _token_stats(combined, tok)
    print(f"[write] {main_fp.name:28s} rows={len(combined):6d} tokens={ts_all['tokens']/1e6:6.3f}M", flush=True)

    # ---- per-skill / per-source / per-direction stats ----------------------
    def agg(key_fn) -> dict:
        out: dict[str, dict] = {}
        for k in sorted({key_fn(r) for r in combined}):
            rs = [r for r in combined if key_fn(r) == k]
            ts = _token_stats(rs, tok)
            out[k] = {"rows": len(rs), "tokens": ts["tokens"], "mean_tokens": ts["mean_tokens"]}
        return out

    by_skill = agg(lambda r: r["skill"])
    by_src = agg(lambda r: r["src"])
    trans_rows = groups["translation"]
    by_direction = {"zh2en": 0, "en2zh": 0}
    for r in trans_rows:
        d = detect_direction(r["prompt"])
        if d:
            by_direction[d] += 1
    trans_tokens = files["translation"]["tokens"]
    total_tokens = ts_all["tokens"]
    def _group(rows: list[dict]) -> dict:
        ts = _token_stats(rows, tok)
        return {"rows": len(rows), "tokens": ts["tokens"],
                "token_share": round(ts["tokens"] / max(1, total_tokens), 4)}

    groups_summary = {
        "translation": _group(trans_rows),
        "syn_mcq_qa": _group([r for r in combined if r["src"].startswith("syn_")]),
        "explain": _group([r for r in combined if r["src"].endswith("_explain")]),
    }
    for v in by_skill.values():
        v["token_share"] = round(v["tokens"] / max(1, total_tokens), 4)
    for v in by_src.values():
        v["token_share"] = round(v["tokens"] / max(1, total_tokens), 4)

    # ---- leak audit over the finished pool ---------------------------------
    audit = screen.audit([r["prompt"] for r in combined])
    audit_old = old_screen.audit([extract_body(r["prompt"]) for r in trans_rows
                                  if r["src"] == "translation_syn"], sample=8000)
    dup_after = len(combined) - len({norm_prompt(r["prompt"]) for r in combined})
    zh2en_rows = [r for r in trans_rows if detect_direction(r["prompt"]) == "zh2en"]
    trans_answer_cjk = sum(1 for r in zh2en_rows if count_cjk(r["answer"]) > 0)
    trans_over_220 = sum(1 for r in trans_rows if len(r["answer"]) > MAX_TRANSLATION_CHARS)
    trans_note_tail = sum(1 for r in zh2en_rows if "说明" in r["answer"])
    bad_patterns = sum(1 for r in combined
                       if _BAD_TEXT.search(r["prompt"]) or _BAD_TEXT.search(r["answer"]))

    # small representative sample file (handy for review; keeps local dirs small)
    sample_specs = [
        ("translation_gated", lambda r: True),
        ("translation_syn", lambda r: r["prompt"].startswith((
            "把下面这段", "请把下面这段", "把下面这段话", "请将下面这段话",
            "Translate the following paragraph", "把以下内容"))),
        ("syn_vocab", lambda r: True),
        ("syn_grammar", lambda r: True),
        ("syn_qa", lambda r: True),
    ]
    samples: list[dict] = []
    for src, pred in sample_specs:
        for r in combined:
            if r["src"] == src and pred(r):
                samples.append(r)
                break
    sample_fp = out_dir / "english_v31.samples.jsonl"
    _write_jsonl(sample_fp, samples)

    summary = {
        "tag": TAG,
        "seed": args.seed,
        "tokenizer": "tokenizers.Tokenizer " + str(tok_path.name) if tok is not None else "chars/3.5 estimate",
        "tokenizer_exact": tok is not None,
        "rows_total": len(combined),
        "tokens_total": total_tokens,
        "mean_tokens_per_row": ts_all["mean_tokens"],
        "files": files,
        "main_file": main_fp.name,
        "skills": by_skill,
        "sources": by_src,
        "groups": groups_summary,
        "translation": {
            "rows": len(trans_rows),
            "tokens": trans_tokens,
            "token_share_of_domain": round(trans_tokens / max(1, total_tokens), 4),
            "row_share_of_domain": round(len(trans_rows) / max(1, len(combined)), 4),
            "by_direction": by_direction,
            "new_synth_rows": sum(1 for r in trans_rows if r["src"] == "translation_syn"),
            "existing_rows": sum(1 for r in trans_rows if r["src"] != "translation_syn"),
            "over_220_chars": trans_over_220,
            "zh2en_note_tail_rows": trans_note_tail,
            "zh2en_answer_with_cjk_rows": trans_answer_cjk,
        },
        "samples_file": sample_fp.name,
        "eval_screen": {
            "files": EVAL_FILES,
            "near_threshold": args.near,
            "exact_drops": sum(v for k, v in bld.drops.items() if k.endswith(":eval_exact")),
            "near_ge_0_9_drops": sum(v for k, v in bld.drops.items() if k.endswith(":eval_near9")),
            "near_ge_0_7_drops": sum(v for k, v in bld.drops.items() if k.endswith(":eval_near7")),
            "old_body_near_0_9_drops": sum(v for k, v in bld.drops.items() if k.endswith(":old_near")),
            "drop_examples": {k: v for k, v in bld.drop_examples.items() if v},
            "after": audit,
        },
        "new_vs_old": {
            "existing_prompts": len(existing),
            "old_translation_bodies": len(old_screen.exact),
            "dup_existing_drops": sum(v for k, v in bld.drops.items() if k.endswith(":dup_existing")),
            "new_translations_old_near_0_9_audit": audit_old,
        },
        "dedup": {
            "dup_prompt_drops": sum(v for k, v in bld.drops.items() if k.endswith(":dup") or k.endswith(":dup_new")),
            "duplicate_prompts_after": dup_after,
        },
        "quality": {
            "bad_text_rows": bad_patterns,
            "empty_rows": sum(1 for r in combined if not r["prompt"].strip() or not r["answer"].strip()),
            "drops": dict(sorted(bld.drops.items())),
        },
        "emit_counts": dict(sorted(bld.got.items())),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "english_v31.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v31-en] DONE rows={len(combined)} tokens={total_tokens/1e6:.3f}M "
          f"translation_token_share={trans_tokens/max(1,total_tokens):.1%} "
          f"leak_after={audit} elapsed={summary['elapsed_sec']}s", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gated-dir", default=str(ROOT / ".cache/new_expert_work/english_v31/_src"))
    ap.add_argument("--sft-mix", default=str(ROOT / ".cache/new_expert_work/english_v31/_src/sft102_translation.jsonl"))
    ap.add_argument("--tokenizer", default=str(ROOT / ".cache/new_expert_work/english_v31/_src/tokenizer.json"))
    ap.add_argument("--out-dir", default=str(ROOT / ".cache/new_expert_work/english_v31"))
    ap.add_argument("--repo-root", default=str(ROOT))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--near", type=float, default=0.70)
    ap.add_argument("--translation-synth", type=int, default=56000)
    ap.add_argument("--syn-vocab", type=int, default=32000)
    ap.add_argument("--syn-grammar", type=int, default=84000)
    ap.add_argument("--syn-qa", type=int, default=15000)
    args = ap.parse_args(argv)
    build(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
