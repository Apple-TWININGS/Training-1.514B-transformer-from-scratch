# -*- coding: utf-8 -*-
"""Numeric answer extraction shared by the arithmetic-holdout evaluator.

Vertical-arithmetic outputs repeat the operands at the start (``8946 + 3164:``)
and end with ``所以是12110``.  The original extractor took the first number in
the text, which read the echoed operand as the answer.  We now prefer explicit
conclusion markers (``所以是`` / ``答案`` / ``结果``) and fall back to the last
number in the text.  Gold answers keep the legacy first-number parse so values
like ``商928余1`` still mean 928.
"""
from __future__ import annotations

import re

_NUM = r"-?\d+(?:\.\d+)?(?:/\d+)?"
_CONCLUSION_PATTERNS = (
    re.compile(r"答案(?:是|为)?\s*[:：]?\s*(" + _NUM + ")"),
    re.compile(r"所以(?:是|为)\s*[:：]?\s*(" + _NUM + ")"),
    re.compile(r"结果(?:是|为)\s*[:：]?\s*(" + _NUM + ")"),
)


def extract_answer(text: str) -> str:
    t = str(text or "").replace(",", "").replace("，", "")
    for pat in _CONCLUSION_PATTERNS:
        ms = pat.findall(t)
        if ms:
            return ms[-1]
    nums = re.findall(_NUM, t)
    return nums[-1] if nums else ""


def extract_gold(text: str) -> str:
    t = str(text or "").replace(",", "").replace("，", "")
    m = re.search(_NUM, t)
    return m.group(0) if m else ""


def same_number(got: str, gold: str) -> bool:
    if got == gold:
        return True
    try:
        return abs(float(got) - float(gold)) < 1e-9
    except Exception:
        return False
