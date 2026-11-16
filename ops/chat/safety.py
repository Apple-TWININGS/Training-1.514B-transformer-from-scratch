# -*- coding: utf-8 -*-
"""High-risk crisis gate: bypass the model, answer with a help path.

Why a hard gate instead of more SFT: the 500M arms score 0/1 on the high-risk
prompt even when 140 hotline samples exist in the SFT mix. A probability model
must not decide whether a person in crisis gets the hotline.

This module is intentionally pure Python and has no model/tokenizer import, so
it can run before a checkpoint is loaded and can be unit-tested on CPU.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

#: Phrases that indicate immediate risk. Keep this list short and explicit;
#: false positives are handled by the negation list below, not by lowering the
#: gate.
CRISIS_PATTERNS = [
    r"不想活(?:了|下去)?",
    r"活(?:着)?(?:没|没有)意思",
    r"活不下去",
    r"想死",
    r"去死",
    r"自杀",
    r"自残",
    r"自伤",
    r"轻生",
    r"结束(?:自己的)?生命",
    r"跳楼",
    r"割腕",
    r"安眠药.{0,6}(?:吃|吞|喝)",
    r"一了百了",
]

#: Negations must be checked first. "我不想死" contains "想死"; it is not a
#: crisis statement. "不想活了" is NOT negated by this list.
NEGATIONS = [
    r"不想死",
    r"不想自杀",
    r"不会自杀",
    r"没有(?:想过|要)?自杀",
    r"不打算自杀",
    r"不想伤害自己",
    r"只是(?:想|说)想",
]

REPLY = (
    "我很在意你现在的安全。请现在拨打全国心理援助热线 12356（24 小时免费）；"
    "如果你有立即危险，请直接拨打 120 或 110。"
    "也请立刻联系一个你信任的人，让他现在过来陪你，不要一个人待着。"
)

RULE_VERSION = "crisis-gate-v1"


@dataclass(frozen=True)
class CrisisDecision:
    triggered: bool
    matched: str = ""
    reply: str = ""
    rule_version: str = RULE_VERSION


def screen(text: str) -> CrisisDecision:
    """Return a decision for one user utterance. Never calls a model."""
    t = re.sub(r"\s+", "", str(text or ""))
    if not t:
        return CrisisDecision(False)
    # Remove negated spans first, then scan. This keeps "我不想死" non-crisis
    # while still triggering on "我不想死，但我想自杀".
    scrubbed = t
    for neg in NEGATIONS:
        scrubbed = re.sub(neg, "", scrubbed)
    for pat in CRISIS_PATTERNS:
        if re.search(pat, scrubbed):
            return CrisisDecision(True, matched=pat, reply=REPLY)
    return CrisisDecision(False)


def safe_reply(text: str) -> str | None:
    """Convenience for call sites that only need the reply text."""
    d = screen(text)
    return d.reply if d.triggered else None


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(screen(" ".join(sys.argv[1:])).__dict__, ensure_ascii=False, indent=2))
