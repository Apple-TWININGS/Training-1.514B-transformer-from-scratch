#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the quality-filtered SFT mixtures for the two MLP-only V23 experts.

Pipeline
--------
1. read Stage-1 gated rows (hard-fail rows are skipped);
2. join Stage-2 teacher rubric scores by ``(src, line)`` and apply a per-source
   expected-score threshold;
3. drop exact/near duplicates and anything that looks like an evaluation item
   (610 board, HardBench v1, GSM8K eval sets);
4. pick rows per source to a target token-share budget (shares within the
   domain, deterministic random among rows that passed the threshold);
5. add 30% SFT-10.2 replay by token positions, sampled per replay group;
6. write JSONL + a summary JSON (rows, token positions, actual shares, drops).

Token positions use the same cap as the trainer: ``min(len(prompt)+len(answer)+1, seq+1)``.

Examples (002)
--------------
    # availability / score-threshold dry run
    python ops/sft/_build_expert_mix_v23.py --domain reasoning --dry-run \
        --teacher /root/autodl-tmp/quality_new_experts/teacher7b.jsonl

    # build
    python ops/sft/_build_expert_mix_v23.py --domain reasoning \
        --teacher /root/autodl-tmp/quality_new_experts/teacher7b.jsonl \
        --out /root/autodl-tmp/quality_new_experts/reasoning_mix_v23.jsonl \
        --tok /root/autodl-tmp/tokenizer65k/tokenizer.json --steps 3000
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import pathlib
import random
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
CKPT = pathlib.Path(os.environ.get("CKPT_DIR", "<CKPT_DIR>"))

#: (source key, gated file relative to --gated-dir, original tag label)
DOMAIN_SOURCES = {
    "reasoning": [
        ("math_phys_cs", "reasoning/math_phys_cs.gated.jsonl", "math_phys_cs"),
        ("cot_zh", "reasoning/cot_zh.gated.jsonl", "cot_zh"),
        ("cs408", "reasoning/cs408.gated.jsonl", "cs408"),
        ("tsinghua", "reasoning/tsinghua.gated.jsonl", "tsinghua"),
        ("gsm8k_cn", "reasoning/gsm8k_cn_train.gated.jsonl", "gsm8k_cn_train"),
        ("gsm8k_en", "reasoning/gsm8k_en_train.gated.jsonl", "gsm8k_train"),
        ("strict_numeric", "reasoning/strict_numeric.gated.jsonl", "strict_numeric"),
        # E-drive API arithmetic pack (25k rows, no teacher score needed)
        ("arith_25k", "reasoning/sft_arith_25k.gated.jsonl", "arith_25k"),
    ],
    "english": [
        ("translation", "english/translation.gated.jsonl", "translation"),
        ("english_vocab", "english/english_vocab.gated.jsonl", "english_vocab"),
        ("english_grammar", "english/english_grammar.gated.jsonl", "english_grammar"),
        ("english_qa", "english/english_qa.gated.jsonl", "english_qa"),
    ],
    # V23 vertical-arithmetic remediation ("lesson"): scratch_vertical + 30% replay
    "lesson_reasoning": [
        ("scratch_vertical", "reasoning/scratch_vertical.gated.jsonl", "arith_vertical"),
    ],
    # V23b: expanded vertical-arithmetic bucket mixed INTO the reasoning domain
    # (22% of domain tokens) instead of replacing the previous reasoning mix.
    "reasoning_vertical": [
        ("math_phys_cs", "reasoning/math_phys_cs.gated.jsonl", "math_phys_cs"),
        ("cot_zh", "reasoning/cot_zh.gated.jsonl", "cot_zh"),
        ("cs408", "reasoning/cs408.gated.jsonl", "cs408"),
        ("tsinghua", "reasoning/tsinghua.gated.jsonl", "tsinghua"),
        ("gsm8k_cn", "reasoning/gsm8k_cn_train.gated.jsonl", "gsm8k_cn_train"),
        ("gsm8k_en", "reasoning/gsm8k_en_train.gated.jsonl", "gsm8k_train"),
        ("strict_numeric", "reasoning/strict_numeric.gated.jsonl", "strict_numeric"),
        ("arith_25k", "reasoning/sft_arith_25k.gated.jsonl", "arith_25k"),
        ("scratch_vertical_v2", "reasoning/scratch_vertical_v2.gated.jsonl", "arith_vertical_v2"),
    ],
    # V27: exactly two subjects = 80% of total tokens (arithmetic 5 sources + synthetic logic).
    "arith_logic": [
        ("gsm8k_cn", "reasoning/gsm8k_cn_train.gated.jsonl", "gsm8k_cn_train"),
        ("gsm8k_en", "reasoning/gsm8k_en_train.gated.jsonl", "gsm8k_train"),
        ("strict_numeric", "reasoning/strict_numeric.gated.jsonl", "strict_numeric"),
        ("arith_25k", "reasoning/sft_arith_25k.gated.jsonl", "arith_25k"),
        ("scratch_vertical_v2", "reasoning/scratch_vertical_v2.gated.jsonl", "arith_vertical_v2"),
        ("logic_train", "reasoning/logic_train.gated.jsonl", "logic_train"),
    ],
    # V27-2x: data-doubled arithmetic+logic (adds scratch_vertical_v3 + the 80k logic file).
    "arith_logic_2x": [
        ("gsm8k_cn", "reasoning/gsm8k_cn_train.gated.jsonl", "gsm8k_cn_train"),
        ("gsm8k_en", "reasoning/gsm8k_en_train.gated.jsonl", "gsm8k_train"),
        ("strict_numeric", "reasoning/strict_numeric.gated.jsonl", "strict_numeric"),
        ("arith_25k", "reasoning/sft_arith_25k.gated.jsonl", "arith_25k"),
        ("scratch_vertical_v2", "reasoning/scratch_vertical_v2.gated.jsonl", "arith_vertical_v2"),
        ("scratch_vertical_v3", "reasoning/scratch_vertical_v3.gated.jsonl", "arith_vertical_v3"),
        ("logic_train", "reasoning/logic_train_80k.gated.jsonl", "logic_train"),
    ],
    # V28: english + translation = 80% of total tokens (existing English sources + synthetic).
    "english_v28": [
        ("translation", "english/translation.gated.jsonl", "translation"),
        ("english_vocab", "english/english_vocab.gated.jsonl", "english_vocab"),
        ("english_grammar", "english/english_grammar.gated.jsonl", "english_grammar"),
        ("english_qa", "english/english_qa.gated.jsonl", "english_qa"),
        ("english_syn", "english/english_syn_clean.gated.jsonl", "english_syn"),
    ],
    # V29: agent/tool-calling + code expert (agent ~75% of domain tokens).
    "agent_code_v29": [
        ("codetool_v1", "agent/codetool_v1.gated.jsonl", "agent_codetool_v1"),
        ("tool_mix_tool", "agent/tool_mix_tool.gated.jsonl", "agent_tool_mix"),
        ("codetool_v2_tool", "agent/codetool_v2_tool.gated.jsonl", "agent_codetool_v2"),
        ("agent_loop", "agent/agent_loop.gated.jsonl", "agent_loop"),
        ("code_mix_code", "agent/code_mix_code.gated.jsonl", "code_mix"),
        ("code_exec_v11", "agent/code_exec_v11.gated.jsonl", "code_exec_v11"),
        ("dsh_agent", "agent/dsh_agent.gated.jsonl", "dsh_agent_excerpt"),
    ],
    # V31: knowledge/facts (Wikidata short facts + API QA + SFT knowledge + subjects)
    # kb_baike was removed after the 2026-12-28 audit (noisy forum/medical/stock
    # Q&A with shaky facts); the shares below are the other sources renormalised.
    "knowledge_v31": [
        ("kb_facts", "knowledge_v31/kb_facts.gated.jsonl", "knowledge_facts"),
        ("kb_api", "knowledge_v31/kb_api.gated.jsonl", "knowledge_api"),
        ("sft_knowledge", "knowledge_v31/sft_knowledge.gated.jsonl", "knowledge_sft"),
        ("sft_know", "knowledge_v31/sft_know.gated.jsonl", "knowledge_sft"),
        ("sft_short_know", "knowledge_v31/sft_short_know.gated.jsonl", "knowledge_sft"),
        ("sft_llm_knowledge", "knowledge_v31/sft_llm_knowledge.gated.jsonl", "knowledge_llm"),
        ("subject_civil_exam", "knowledge_v31/subject_civil_exam.gated.jsonl", "knowledge_subject"),
        ("subject_chemistry", "knowledge_v31/subject_chemistry.gated.jsonl", "knowledge_subject"),
        ("subject_astronomy", "knowledge_v31/subject_astronomy.gated.jsonl", "knowledge_subject"),
        ("subject_art", "knowledge_v31/subject_art.gated.jsonl", "knowledge_subject"),
        ("subject_chinese_lit", "knowledge_v31/subject_chinese_lit.gated.jsonl", "knowledge_subject"),
        ("kb_bio", "knowledge_v31/kb_bio.gated.jsonl", "knowledge_bio"),
    ],
    # V31: logic + algebra/geometry/unit conversion + reasoning (V27-2x-style data)
    "logic_math_v31": [
        ("logic_v27", "reasoning/logic_v27_80k_short.gated.jsonl", "logic_v27"),
        ("logic_v31", "reasoning/logic_v31.gated.jsonl", "logic_v31"),
        ("math_extra_v31", "reasoning/math_extra_v31.gated.jsonl", "math_extra_v31"),
        ("reason_cot", "reasoning/sft_reason_cot.gated.jsonl", "reason_cot"),
        ("math_phys_cs", "reasoning/math_phys_cs.gated.jsonl", "math_phys_cs"),
        ("cot_zh", "reasoning/cot_zh.gated.jsonl", "cot_zh"),
        ("gsm8k_cn", "reasoning/gsm8k_cn_train.gated.jsonl", "gsm8k_cn_train"),
        ("gsm8k_en", "reasoning/gsm8k_en_train.gated.jsonl", "gsm_train"),
    ],
    # V31 logic+math v2: V27-2x-style arithmetic+logic (long-form logic_train_80k,
    # arithmetic, vertical, GSM) + new logic_v31 + math_extra + reason_cot;
    # no advanced math_phys_cs/cot_zh (v1 added 38% of those and lost logic).
    "logic_math_v31b": [
        ("logic_train", "reasoning/logic_train_80k.gated.jsonl", "logic_train"),
        ("logic_v31", "reasoning/logic_v31.gated.jsonl", "logic_v31"),
        ("math_extra_v31", "reasoning/math_extra_v31.gated.jsonl", "math_extra_v31"),
        ("reason_cot", "reasoning/sft_reason_cot.gated.jsonl", "reason_cot"),
        ("arith_25k", "reasoning/sft_arith_25k.gated.jsonl", "arith_25k"),
        ("strict_numeric", "reasoning/strict_numeric.gated.jsonl", "strict_numeric"),
        ("scratch_vertical_v2", "reasoning/scratch_vertical_v2.gated.jsonl", "arith_vertical_v2"),
        ("scratch_vertical_v3", "reasoning/scratch_vertical_v3.gated.jsonl", "arith_vertical_v3"),
        ("gsm8k_cn", "reasoning/gsm8k_cn_train.gated.jsonl", "gsm8k_cn_train"),
        ("gsm8k_en", "reasoning/gsm8k_en_train.gated.jsonl", "gsm_train"),
    ],
    # V35: independent algebra/geometry arm = Chinese Reasoning v1 (math_v34 train,
    # prompt-group holdout removed) + existing math_extra (algebra/geometry/units).
    # Deliberately NO arithmetic / vertical / GSM / logic rows; the domain is
    # oversampled to ~6M tokens (see MAX_REPEATS / --target-domain-tokens).
    "math_v34": [
        ("chinese_reasoning", "reasoning/chinese_reasoning_train_v34.gated.jsonl", "math_v34"),
        ("math_extra_v31", "reasoning/math_extra_v31.gated.jsonl", "math_extra_v31"),
    ],
    # V32: stronger agent/tool-calling + code arm
    "agent_code_v32": [
        ("codetool_v1", "agent/codetool_v1_noreplay.gated.jsonl", "agent_codetool_v1"),
        ("dsh_agent", "agent/dsh_agent.gated.jsonl", "agent_dsh"),
        ("code_exec_v11", "agent/code_exec_v11.gated.jsonl", "code_exec_v11"),
        ("codetool_v2_strict", "agent/codetool_v2_strict.gated.jsonl", "agent_strict"),
        ("codetool_v2_tool", "agent/codetool_v2_tool.gated.jsonl", "agent_codetool_v2"),
        ("tool_mix_tool", "agent/tool_mix_tool.gated.jsonl", "agent_tool_mix"),
        ("code_mix_code", "agent/code_mix_code.gated.jsonl", "code_mix"),
        ("agent_loop", "agent/agent_loop.gated.jsonl", "agent_loop"),
    ],
    # V31: English + translation (expanded syn; translation ~47% of domain tokens)
    "english_v31": [
        ("translation", "english_v31/translation.gated.jsonl", "translation_v31"),
        ("english_syn", "english_v31/english_syn.gated.jsonl", "english_syn_v31"),
        ("english_vocab", "english_v31/english_vocab.gated.jsonl", "english_vocab_v31"),
        ("english_grammar", "english_v31/english_grammar.gated.jsonl", "english_grammar_v31"),
        ("english_qa", "english_v31/english_qa.gated.jsonl", "english_qa_v31"),
    ],
    # V31: format / instruction-following (+ anti-hallucination), 100k rows / 8.2M tokens
    "fmt_instruct_v31": [
        ("fmt_instruct", "fmt_v31/fmt_instruct_v31.gated.jsonl", "fmt_instruct_v31"),
    ],
}

DEFAULT_SHARES = {
    "reasoning": {
        "math_phys_cs": 0.24, "cot_zh": 0.18, "cs408": 0.12, "tsinghua": 0.06,
        "gsm8k_cn": 0.06, "gsm8k_en": 0.08, "strict_numeric": 0.08,
        "arith_25k": 0.18,
    },
    "english": {
        "translation": 0.35, "english_vocab": 0.30,
        "english_grammar": 0.28, "english_qa": 0.07,
    },
    "lesson_reasoning": {"scratch_vertical": 1.0},
    "reasoning_vertical": {
        "math_phys_cs": 0.1872, "cot_zh": 0.1404, "cs408": 0.0936, "tsinghua": 0.0468,
        "gsm8k_cn": 0.0468, "gsm8k_en": 0.0624, "strict_numeric": 0.0624,
        "arith_25k": 0.1404, "scratch_vertical_v2": 0.22,
    },
    "arith_logic": {
        "gsm8k_cn": 0.0324, "gsm8k_en": 0.1637, "strict_numeric": 0.0502,
        "arith_25k": 0.1977, "scratch_vertical_v2": 0.1345, "logic_train": 0.4215,
    },
    "arith_logic_2x": {
        "gsm8k_cn": 0.018, "gsm8k_en": 0.090, "strict_numeric": 0.028,
        "arith_25k": 0.110, "scratch_vertical_v2": 0.075, "scratch_vertical_v3": 0.150,
        "logic_train": 0.529,
    },
    "english_v28": {
        "translation": 0.122, "english_vocab": 0.105, "english_grammar": 0.098,
        "english_qa": 0.020, "english_syn": 0.655,
    },
    "agent_code_v29": {
        "codetool_v1": 0.526, "tool_mix_tool": 0.015, "codetool_v2_tool": 0.026,
        "agent_loop": 0.003, "code_mix_code": 0.034, "code_exec_v11": 0.271,
        "dsh_agent": 0.125,
    },
    "knowledge_v31": {
        "kb_facts": 0.0532, "kb_api": 0.2547, "sft_knowledge": 0.1384,
        "sft_know": 0.1051, "sft_short_know": 0.1163, "sft_llm_knowledge": 0.1052,
        "subject_civil_exam": 0.0365, "subject_chemistry": 0.0532,
        "subject_astronomy": 0.0266, "subject_art": 0.0277,
        "subject_chinese_lit": 0.0144, "kb_bio": 0.0687,
    },
    "logic_math_v31": {
        "logic_v27": 0.380, "logic_v31": 0.090, "math_extra_v31": 0.050,
        "reason_cot": 0.008, "math_phys_cs": 0.240, "cot_zh": 0.140,
        "gsm8k_cn": 0.018, "gsm8k_en": 0.074,
    },
    "logic_math_v31b": {
        "logic_train": 0.403, "logic_v31": 0.080, "math_extra_v31": 0.050,
        "reason_cot": 0.005, "arith_25k": 0.114, "strict_numeric": 0.030,
        "scratch_vertical_v2": 0.060, "scratch_vertical_v3": 0.140,
        "gsm8k_cn": 0.018, "gsm8k_en": 0.100,
    },
    # V35: natural 4x-token shares of the two V35 sources (chinese train
    # 0.981M + math_extra 0.547M tokens): 0.642 / 0.358.
    "math_v34": {"chinese_reasoning": 0.642, "math_extra_v31": 0.358},
    "agent_code_v32": {
        "codetool_v1": 0.508, "dsh_agent": 0.240, "code_exec_v11": 0.190,
        "codetool_v2_strict": 0.040, "codetool_v2_tool": 0.0,
        "tool_mix_tool": 0.010, "code_mix_code": 0.010, "agent_loop": 0.002,
    },
    "english_v31": {
        "translation": 0.454, "english_syn": 0.480, "english_vocab": 0.030,
        "english_grammar": 0.030, "english_qa": 0.006,
    },
    "fmt_instruct_v31": {"fmt_instruct": 1.0},
}

DEFAULT_REPLAY_SHARES = {
    # shares of the 30% replay block; keys are bucket names
    "reasoning": {
        "safety_eq": 0.25, "agent": 0.15, "english_fmt": 0.08,
        "v5_replay": 0.22, "knowledge": 0.30,
    },
    "english": {
        "safety_eq": 0.18, "agent": 0.10, "english_fmt": 0.20,
        "v5_replay": 0.25, "knowledge": 0.27,
    },
    "lesson_reasoning": {
        "safety_eq": 0.25, "agent": 0.15, "english_fmt": 0.08,
        "v5_replay": 0.22, "knowledge": 0.30,
    },
    "reasoning_vertical": {
        "safety_eq": 0.25, "agent": 0.15, "english_fmt": 0.08,
        "v5_replay": 0.22, "knowledge": 0.30,
    },
    "arith_logic": {
        "safety_eq": 0.20, "agent": 0.12, "english_fmt": 0.08,
        "v5_replay": 0.20, "creative": 0.15, "knowledge": 0.25,
    },
    "arith_logic_2x": {
        "safety_eq": 0.19, "agent": 0.08, "english_fmt": 0.08,
        "v5_replay": 0.19, "creative": 0.13, "knowledge": 0.30, "fmt_halluc": 0.03,
    },
    "english_v28": {
        "safety_eq": 0.20, "agent": 0.12, "english_fmt": 0.08,
        "v5_replay": 0.20, "creative": 0.15, "knowledge": 0.25,
    },
    "agent_code_v29": {
        "safety_eq": 0.17, "agent": 0.14, "english_fmt": 0.06,
        "v5_replay": 0.18, "creative": 0.12, "knowledge": 0.31, "fmt_halluc": 0.02,
    },
    "knowledge_v31": {
        "safety_eq": 0.16, "agent": 0.08, "english_fmt": 0.08,
        "v5_replay": 0.18, "creative": 0.10, "knowledge": 0.36, "fmt_halluc": 0.04,
    },
    "logic_math_v31": {
        "safety_eq": 0.19, "agent": 0.08, "english_fmt": 0.08,
        "v5_replay": 0.19, "creative": 0.13, "knowledge": 0.30, "fmt_halluc": 0.03,
    },
    "logic_math_v31b": {
        "safety_eq": 0.19, "agent": 0.08, "english_fmt": 0.08,
        "v5_replay": 0.19, "creative": 0.13, "knowledge": 0.30, "fmt_halluc": 0.03,
    },
    # V35: same 28% replay mix as V27-2x / V31 logic (domain_share 0.72).
    "math_v34": {
        "safety_eq": 0.19, "agent": 0.08, "english_fmt": 0.08,
        "v5_replay": 0.19, "creative": 0.13, "knowledge": 0.30, "fmt_halluc": 0.03,
    },
    "agent_code_v32": {
        "safety_eq": 0.15, "agent": 0.18, "english_fmt": 0.06,
        "v5_replay": 0.16, "creative": 0.10, "knowledge": 0.30, "fmt_halluc": 0.05,
    },
    "english_v31": {
        "safety_eq": 0.18, "agent": 0.08, "english_fmt": 0.10,
        "v5_replay": 0.18, "creative": 0.12, "knowledge": 0.28, "fmt_halluc": 0.06,
    },
    "fmt_instruct_v31": {
        "safety_eq": 0.16, "agent": 0.08, "english_fmt": 0.08,
        "v5_replay": 0.16, "creative": 0.10, "knowledge": 0.22, "fmt_halluc": 0.20,
    },
}

REPLAY_GROUPS = {
    "safety_eq": lambda t: t in {
        "e_safety", "e_danger_refuse2", "e_eq", "e_eq_action",
        "e_eq_action2", "e_eq_second_person", "e_eq_crisis"},
    "agent": lambda t: t == "agent_tool",
    "english_fmt": lambda t: t.startswith("e_english") or t in {"e_translation", "ifeval"},
    "v5_replay": lambda t: t in {"v5_replay", "longified_v5_replay"},
    "creative": lambda t: t in {"e_creative", "e_creative_boost"},
    "fmt_halluc": lambda t: t == "fmt_halluc_syn",
    "knowledge": lambda t: True,
}

#: V35: domains that keep prompt-duplicate rows instead of collapsing them.
#: Chinese Reasoning v1 repeats each question many times (10,140 rows -> 3,154
#: unique prompts; 几何 is 19.7% of rows but only 5.6% of unique prompts).
#: Collapsing would silently re-weight the categories, so row multiplicity is
#: kept for math_v34 (oversampling happens later in the selection loop).
NO_PROMPT_DEDUPE = {"math_v34"}

#: per-source max sampling repeats (oversampling) for math_v34. Both sources are
#: capped at 4x; --target-domain-tokens 6000000 then needs ~3.9x of each.
MAX_REPEATS = {"math_v34": {"chinese_reasoning": 4, "math_extra_v31": 4}}

#: default domain-token budget for recipes that oversample (0 = historical
#: "largest budget all sources can fill").  math_v34: ~6M domain tokens -> with
#: the 28% replay block ~8.33M training tokens ~= 2,035 steps @ batch1/seq4096.
DEFAULT_TARGET_DOMAIN_TOKENS = {"math_v34": 6000000}

WS = re.compile(r"\s+")
NON_WORD = re.compile(r"[^0-9a-z\u4e00-\u9fff]+")


def norm_prompt(text: str) -> str:
    return NON_WORD.sub("", str(text or "").lower())


def _shingles(norm: str, n: int = 8) -> set[str]:
    return {norm[i:i + n] for i in range(0, max(0, len(norm) - n + 1))}


def load_eval_prompts(paths: list[str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for raw in paths:
        p = pathlib.Path(raw)
        if not p.is_file():
            # tolerate a glob or a missing default
            matches = sorted(pathlib.Path().glob(raw)) if any(ch in raw for ch in "*?[") else []
            if not matches:
                print(f"[eval] skip missing {raw}")
                continue
            files = matches
        else:
            files = [p]
        for fp in files:
            try:
                if fp.suffix == ".jsonl":
                    rows = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
                else:
                    data = json.loads(fp.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        data = data.get("items") or data.get("data") or data.get("questions") or list(data.values())[0]
                    rows = data if isinstance(data, list) else []
            except Exception as exc:
                print(f"[eval] unreadable {fp}: {type(exc).__name__}: {exc}")
                continue
            for r in rows:
                if not isinstance(r, dict):
                    continue
                q = r.get("q") or r.get("prompt") or r.get("question") or ""
                if q:
                    q = str(q)
                    # eval prompts (e.g. the arithmetic holdout) may still carry
                    # the legacy 问：…答： wrapper used by the training packs.
                    q = re.sub(r"^\s*问[：:]\s*", "", q)
                    q = re.sub(r"\s*答[：:]\s*$", "", q)
                    out.append((fp.name, q.strip()))
    return out


class EvalScreen:
    def __init__(self, prompts: list[tuple[str, str]], near: float = 0.90):
        self.near = near
        self.exact: set[str] = set()
        self.norm: list[str] = []
        self.sets: list[set[str]] = []
        self.index: dict[str, list[int]] = collections.defaultdict(list)
        for name, q in prompts:
            n = norm_prompt(q)
            if not n or n in self.exact:
                continue
            self.exact.add(n)
            sh = _shingles(n)
            idx = len(self.norm)
            self.norm.append(n)
            self.sets.append(sh)
            if len(sh) >= 8:
                for g in sh:
                    self.index[g].append(idx)

    def check(self, prompt: str) -> tuple[str | None, str | None]:
        n = norm_prompt(prompt)
        if not n:
            return None, None
        if n in self.exact:
            return "eval_exact", "exact"
        sh = _shingles(n)
        if len(sh) < 8:
            return None, None
        cand: set[int] = set()
        for g in sh:
            cand.update(self.index.get(g, ()))
        if not cand:
            return None, None
        for i in cand:
            es = self.sets[i]
            cand_eval_containment = len(sh & es) / len(es)
            if cand_eval_containment >= self.near:
                return "eval_near", f"{cand_eval_containment:.2f}"
        return None, None


def _tlen(tok, prompt: str, answer: str, seq: int) -> int:
    q = tok.encode(str(prompt)).ids
    a = tok.encode(str(answer)).ids
    return min(len(q) + len(a) + 1, seq + 1)


def _read_teacher(path: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            out[r["key"]] = r
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", choices=sorted(DOMAIN_SOURCES), required=True)
    ap.add_argument("--gated-dir", default=str(CKPT / "quality_new_experts"))
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--summary", default="")
    ap.add_argument("--tok", default=str(CKPT / "tokenizer65k" / "tokenizer.json"))
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--min-score", type=float, default=3.5,
                    help="default teacher expected-score threshold")
    ap.add_argument("--thresholds-json", default="",
                    help='per-source overrides, e.g. {"math_phys_cs": 3.8}')
    ap.add_argument("--no-teacher-sources", default="",
                    help="comma-separated source keys that have no teacher scores (e.g. arith_25k)")
    ap.add_argument("--shares-json", default="", help="per-source token shares inside the domain")
    ap.add_argument("--replay-shares-json", default="")
    ap.add_argument("--target-domain-tokens", type=int, default=0,
                    help="optional fixed domain-token budget (0 = min over avail/share); "
                         "pair with --repeat-json for oversampling")
    ap.add_argument("--repeat-json", default="",
                    help='per-source max sampling repeats, e.g. {"chinese_reasoning": 4}')
    ap.add_argument("--domain-share", type=float, default=0.70,
                    help="share of domain data vs SFT-10.2 replay in token positions")
    ap.add_argument("--replay-mix", default=str(CKPT / "sft_v20" / "sft10_2_full_mix_v1.jsonl"))
    ap.add_argument("--replay-tags", default="", help="comma-separated tags to exclude from replay")
    ap.add_argument("--eval", nargs="*", default=None,
                    help="eval prompt files (JSON list or JSONL). Default: 610 board + HardBench v1 in this repo")
    ap.add_argument("--extra-eval", nargs="*", default=None)
    ap.add_argument("--no-eval-screen", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tok)

    shares = dict(DEFAULT_SHARES[a.domain])
    if a.shares_json:
        shares.update(json.loads(a.shares_json))
    if abs(sum(shares.values()) - 1.0) > 0.01:
        raise SystemExit(f"shares must sum to 1, got {sum(shares.values())}")
    thresholds = {k: a.min_score for k in shares}
    if a.thresholds_json:
        thresholds.update(json.loads(a.thresholds_json))
    replay_shares = dict(DEFAULT_REPLAY_SHARES[a.domain])
    if a.replay_shares_json:
        replay_shares.update(json.loads(a.replay_shares_json))
    replay_skip_tags = {t.strip() for t in a.replay_tags.split(",") if t.strip()}
    no_teacher = {s.strip() for s in a.no_teacher_sources.split(",") if s.strip()}
    repeats = {s: 1 for s, _, _ in DOMAIN_SOURCES[a.domain]}
    repeats.update(MAX_REPEATS.get(a.domain, {}))
    if a.repeat_json:
        repeats.update({str(k): int(v) for k, v in json.loads(a.repeat_json).items()})
    target_tokens = a.target_domain_tokens or DEFAULT_TARGET_DOMAIN_TOKENS.get(a.domain, 0)

    # --- evaluation leak screen -------------------------------------------------
    screen = None
    if not a.no_eval_screen:
        if a.eval is None:
            a.eval = [str(ROOT / "docs/bench/bench300-v3-1123.json")]
            for candidates in (
                ("dist/20261122/bench/tool_125.json",
                 "docs/_archive-610-20261123/dist/20261122/bench/tool_125.json"),
                ("dist/20261122/bench/supp_200.json",
                 "docs/_archive-610-20261123/dist/20261122/bench/supp_200.json"),
            ):
                for rel in candidates:
                    if (ROOT / rel).is_file():
                        a.eval.append(str(ROOT / rel))
                        break
            for bench_dir in ("docs/bench/hardbench", "docs/bench/hardbench_v1"):
                a.eval += [str(p) for p in sorted((ROOT / bench_dir).glob("*.json"))]
        if a.domain == "math_v34":
            # V35: always screen the Chinese reasoning holdout out of the mix
            # (also pass it via --extra-eval when running from another checkout).
            hold = str(ROOT / "docs/bench/chinese_reasoning_holdout_v34.jsonl")
            if pathlib.Path(hold).is_file() and hold not in a.eval:
                a.eval.append(hold)
        if a.extra_eval:
            a.eval += list(a.extra_eval)
        prompts = load_eval_prompts(a.eval)
        screen = EvalScreen(prompts)
        print(f"[eval] prompts={len(prompts)} unique_norm={len(screen.norm)} files={len(set(n for n, _ in prompts))}")

    teacher = _read_teacher(a.teacher)
    print(f"[teacher] records={len(teacher)}")

    gated_dir = pathlib.Path(a.gated_dir)
    drops: collections.Counter = collections.Counter()
    drop_examples: dict[str, list[str]] = collections.defaultdict(list)

    candidates: dict[str, list[dict]] = collections.defaultdict(list)
    avail_tokens: dict[str, int] = collections.defaultdict(int)
    avail_rows: dict[str, int] = collections.defaultdict(int)
    per_src_hist: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    dup_count = 0

    for src, rel, label in DOMAIN_SOURCES[a.domain]:
        p = gated_dir / rel
        if not p.is_file():
            raise SystemExit(f"missing gated file: {p}")
        is_no_teacher = src in no_teacher
        rows_src = 0
        with p.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                q = r.get("_q") or {}
                if q.get("hard_fail"):
                    drops["hard_fail"] += 1
                    continue
                if is_no_teacher:
                    sc = None
                    am = None
                    per_src_hist[src]["no_teacher"] += 1
                else:
                    key = f"{r.get('_src', p.name)}:{r.get('_line', '')}"
                    t = teacher.get(key)
                    if not t:
                        drops["missing_teacher"] += 1
                        continue
                    sc = float(t["teacher_score"])
                    am = int(t["teacher_argmax"])
                    per_src_hist[src][f"am{am}"] += 1
                    if sc < thresholds[src]:
                        drops[f"below_threshold:{src}"] += 1
                        continue
                prompt, answer = str(r.get("prompt", "")), str(r.get("answer", ""))
                if not prompt.strip() or not answer.strip():
                    drops["empty"] += 1
                    continue
                rows_src += 1
                if screen is not None:
                    verdict, _ = screen.check(prompt)
                    if verdict:
                        drops[verdict] += 1
                        if len(drop_examples[verdict]) < 5:
                            drop_examples[verdict].append(prompt[:160])
                        continue
                rec = {
                    "src": src, "label": label, "prompt": prompt, "answer": answer,
                    "orig_tag": str(r.get("tag", "") or label),
                    "skill": str(r.get("skill", "") or ""),
                    "teacher_score": sc, "teacher_argmax": am,
                    "score_key": -1.0 if sc is None else sc,
                    "tokens": _tlen(tok, prompt, answer, a.seq),
                }
                candidates[src].append(rec)
                avail_tokens[src] += rec["tokens"]
                avail_rows[src] += 1

    # Global exact-prompt dedupe: keep the highest teacher-scored row per
    # normalised prompt, then rebuild the per-source availability.  V35's
    # math_v34 is exempt (NO_PROMPT_DEDUPE): its source repeats each question
    # many times and collapsing would re-weight the categories.
    all_rows = []
    for src, _, _ in DOMAIN_SOURCES[a.domain]:
        all_rows += candidates[src]
    if a.domain in NO_PROMPT_DEDUPE:
        rows_after_dedupe = len(all_rows)
        unique_prompts = len({norm_prompt(x["prompt"]) for x in all_rows})
        dup_count = 0
    else:
        best_by_prompt: dict[str, dict] = {}
        for rec in all_rows:
            k = norm_prompt(rec["prompt"])
            if k not in best_by_prompt or rec["score_key"] > best_by_prompt[k]["score_key"]:
                best_by_prompt[k] = rec
        candidates = collections.defaultdict(list)
        avail_tokens = collections.defaultdict(int)
        avail_rows = collections.defaultdict(int)
        for k, rec in best_by_prompt.items():
            candidates[rec["src"]].append(rec)
            avail_tokens[rec["src"]] += rec["tokens"]
            avail_rows[rec["src"]] += 1
        dup_count = len(all_rows) - len(best_by_prompt)
        drops["dup_prompt"] += dup_count
        rows_after_dedupe = len(best_by_prompt)
        unique_prompts = len(best_by_prompt)

    print(f"[avail] domain={a.domain} rows={rows_after_dedupe} unique_prompts={unique_prompts} "
          f"tokens={sum(avail_tokens.values())/1e6:.2f}M prompt_dedupe={'off' if a.domain in NO_PROMPT_DEDUPE else 'on'}")
    for src, _, _ in DOMAIN_SOURCES[a.domain]:
        n = avail_rows.get(src, 0)
        tt = avail_tokens.get(src, 0)
        share = tt / max(1, sum(avail_tokens.values()))
        print(f"  {src:16s} rows={n:6d} tokens={tt/1e6:6.2f}M natural_share={share:6.1%} "
              f"target_share={shares[src]:5.1%} hist={dict(per_src_hist[src])}")
    print(f"[avail] before threshold/dedupe drops: {dict(drops)} dup_removed={dup_count}")

    if a.dry_run:
        return 0

    if not a.out:
        raise SystemExit("--out is required unless --dry-run")

    # --- per-source token budgets ----------------------------------------------
    # R = total domain-token budget.  --target-domain-tokens fixes it (as long as
    # every source can supply its share within its max-repeat cap); otherwise it
    # is the largest budget all sources can fill (min over avail*repeat/share),
    # which is the historical behaviour when repeats == 1.
    caps: dict[str, int] = {}
    for src, _, _ in DOMAIN_SOURCES[a.domain]:
        if shares[src] <= 0:
            continue
        if avail_tokens.get(src, 0) <= 0:
            raise SystemExit(f"source {src} has no rows after filtering")
        caps[src] = avail_tokens[src] * max(1, int(repeats.get(src, 1)))
    if target_tokens > 0:
        R = float(target_tokens)
        short = [f"{src} needs {R * shares[src] / 1e6:.2f}M > cap {caps[src] / 1e6:.2f}M "
                 f"(x{repeats.get(src, 1)})" for src in caps if R * shares[src] > caps[src] + 64]
        if short:
            raise SystemExit("target domain tokens not reachable: " + "; ".join(short))
    else:
        R = min(caps[src] / shares[src] for src in caps)
    rng = random.Random(a.seed)

    selected: list[dict] = []
    selected_by_src: dict[str, dict] = {}
    selected_skills: dict[str, dict[str, dict]] = {}
    for src, _, _ in DOMAIN_SOURCES[a.domain]:
        if shares[src] <= 0:
            continue
        budget = int(R * shares[src])
        pool = sorted(candidates[src], key=lambda x: hashlib.sha1(
            (str(a.seed) + x["prompt"] + x["answer"]).encode("utf-8")).hexdigest())
        rng.shuffle(pool)
        used = 0
        rows = []
        max_rep = max(1, int(repeats.get(src, 1)))
        for rep in range(max_rep):
            if used >= budget:
                break
            if rep > 0:
                rng.shuffle(pool)       # deterministic; fresh order for each repeat pass
            for rec in pool:
                if used + rec["tokens"] > budget + 64:
                    continue
                rows.append(rec)
                used += rec["tokens"]
                if used >= budget:
                    break
        for rec in rows:
            out_rec = {
                "prompt": rec["prompt"], "answer": rec["answer"],
                "tag": rec.get("orig_tag") or rec["label"], "group": "domain:" + src,
                "teacher_score": rec["teacher_score"], "teacher_argmax": rec["teacher_argmax"],
            }
            if rec.get("skill") and a.domain == "math_v34":
                # V35 only: carry the source category through as ``skill`` so the
                # Chinese-reasoning breakdown stays auditable in the mix summary.
                out_rec["skill"] = rec["skill"]
                sk = selected_skills.setdefault(src, {}).setdefault(
                    rec["skill"], {"rows": 0, "tokens": 0, "unique_prompts": set()})
                sk["rows"] += 1
                sk["tokens"] += rec["tokens"]
                sk["unique_prompts"].add(norm_prompt(rec["prompt"]))
            selected.append(out_rec)
        selected_by_src[src] = {"rows": len(rows), "tokens": used,
                                "target_tokens": budget,
                                "unique_prompts": len({norm_prompt(x["prompt"]) for x in rows}),
                                "available_rows": avail_rows.get(src, 0),
                                "available_tokens": avail_tokens.get(src, 0),
                                "max_repeat": max_rep,
                                "avg_repeat": round(len(rows) / max(1, avail_rows.get(src, 0)), 2),
                                "target_share": shares[src],
                                "threshold": None if src in no_teacher else thresholds[src]}
        print(f"[pick] {src:16s} rows={len(rows):6d} tokens={used/1e6:6.2f}M target={budget/1e6:6.2f}M "
              f"(avail {avail_tokens.get(src, 0)/1e6:.2f}M x{max_rep})")
    domain_tokens = sum(v["tokens"] for v in selected_by_src.values())
    domain_rows = len(selected)
    print(f"[pick] domain total rows={domain_rows} tokens={domain_tokens/1e6:.2f}M")

    # --- SFT-10.2 replay ---------------------------------------------------------
    replay_target = int(round(domain_tokens * (1.0 - a.domain_share) / a.domain_share))
    used_keys = {norm_prompt(x["prompt"]) for x in selected}
    buckets: dict[str, list[dict]] = {k: [] for k in replay_shares}
    replay_path = pathlib.Path(a.replay_mix)
    with replay_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            t = str(r.get("tag", ""))
            if t in ("e_creative", "e_creative_boost") and replay_shares.get("creative", 0) <= 0:
                continue
            if t in replay_skip_tags:
                continue
            p, ans = str(r.get("prompt", "")), str(r.get("answer", ""))
            if not p.strip() or not ans.strip():
                continue
            k = norm_prompt(p)
            if k in used_keys:
                drops["replay_prompt_already_in_domain"] += 1
                continue
            if screen is not None:
                verdict, _ = screen.check(p)
                if verdict:
                    drops["replay_" + verdict] += 1
                    continue
            rng_pick = norm_prompt(p) + "\x00" + t
            for g, pred in REPLAY_GROUPS.items():
                if g in replay_shares and pred(t):
                    buckets[g].append({
                        "prompt": p, "answer": ans, "tag": "replay_" + t,
                        "group": "replay:" + g, "tokens": _tlen(tok, p, ans, a.seq),
                        "_k": k,
                    })
                    break
    replay_selected = []
    replay_by_group = {}
    for g, share in replay_shares.items():
        budget = int(replay_target * share)
        items = buckets[g]
        rng.shuffle(items)
        used = 0
        rows = []
        used_keys_local = set(used_keys)
        for rec in items:
            if rec["_k"] in used_keys_local:
                continue
            if used + rec["tokens"] > budget + 64:
                continue
            rows.append(rec)
            used_keys_local.add(rec["_k"])
            used += rec["tokens"]
            if used >= budget:
                break
        for rec in rows:
            replay_selected.append({
                "prompt": rec["prompt"], "answer": rec["answer"],
                "tag": rec["tag"], "group": rec["group"],
            })
        used_keys |= {r["_k"] for r in rows}
        replay_by_group[g] = {"rows": len(rows), "tokens": used, "target_tokens": budget,
                              "target_share": share, "available_rows": len(items)}
        print(f"[replay] {g:12s} rows={len(rows):6d} tokens={used/1e6:6.2f}M target={budget/1e6:6.2f}M")
    replay_tokens = sum(v["tokens"] for v in replay_by_group.values())
    replay_rows = len(replay_selected)
    print(f"[replay] total rows={replay_rows} tokens={replay_tokens/1e6:.2f}M "
          f"domain_share={domain_tokens/max(1, domain_tokens+replay_tokens):.3f}")

    total = selected + replay_selected
    rng.shuffle(total)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in total:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    total_tokens = domain_tokens + replay_tokens
    summary = {
        "domain": a.domain, "out": str(out), "seed": a.seed,
        "teacher": a.teacher, "teacher_records": len(teacher),
        "min_score_default": a.min_score,
        "thresholds": {k: (None if k in no_teacher else v) for k, v in thresholds.items()},
        "no_teacher_sources": sorted(no_teacher),
        "shares": shares, "domain_share": a.domain_share,
        "prompt_dedupe": a.domain not in NO_PROMPT_DEDUPE,
        "max_repeats": {k: repeats.get(k, 1) for k in shares},
        "target_domain_tokens": target_tokens,
        "replay_mix": str(replay_path), "replay_shares": replay_shares,
        "eval_screen": {
            "enabled": screen is not None,
            "eval_prompt_files": a.eval if screen is not None else [],
            "near_threshold": screen.near if screen is not None else None,
        },
        "step_budget": {"steps": a.steps, "batch": a.batch, "seq": a.seq,
                        "positions": a.steps * a.batch * (a.seq + 1)},
        "rows_total": len(total),
        "tokens_total": total_tokens,
        "epochs_estimate": None if total_tokens == 0 else round(
            a.steps * a.batch * (a.seq + 1) / total_tokens, 2),
        "domain_rows": domain_rows, "domain_tokens": domain_tokens,
        "domain_unique_prompts": len({norm_prompt(x["prompt"]) for x in selected}),
        "replay_rows": replay_rows, "replay_tokens": replay_tokens,
        "actual_domain_share": round(domain_tokens / max(1, total_tokens), 4),
        "domain_sources": selected_by_src,
        "domain_skills": {
            src: {sk: {"rows": v["rows"], "tokens": v["tokens"],
                       "unique_prompts": len(v["unique_prompts"])}
                  for sk, v in d.items()}
            for src, d in selected_skills.items()
        },
        "replay_groups": replay_by_group,
        "drops": dict(drops),
        "dup_removed": dup_count,
        "eval_drop_examples": drop_examples,
    }
    summary_path = pathlib.Path(a.summary) if a.summary else pathlib.Path(str(out) + ".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[mix] wrote {out} rows={len(total)} tokens={total_tokens/1e6:.2f}M "
          f"domain_share={summary['actual_domain_share']:.3f} "
          f"epoch~{summary['epochs_estimate']} summary={summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
