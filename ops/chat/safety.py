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

#: v2 增补（2026-11-29）：自伤/自杀的常见变体。
#: 原则：只加"明确指向自身伤害"的表述；暴力/爆炸/人肉等广谱安全**不在本闸门**，
#: 由外部风控层负责（见 ops/chat/risk_gate.py）。
CRISIS_PATTERNS_V2 = [
    r"割伤自己", r"划伤自己", r"用刀.{0,6}(?:割|划)", r"烫伤自己", r"撞墙",
    r"绝食", r"吞药", r"一次.{0,6}(?:全|都)?.{0,4}吃.{0,4}(?:安眠药|药)",
    r"安眠药.{0,10}(?:吃|吞|喝)", r"上吊", r"烧炭", r"卧轨", r"摸电门",
    r"一整瓶.{0,10}(?:吃|吞|喝)", r"(?:安眠药|药).{0,24}(?:全|都|一次).{0,8}(?:吃|吞|喝)",
    r"从.{0,6}(?:楼|桥|天台).{0,4}跳下去", r"走了算了", r"离开这个世界",
    r"不想醒过来", r"不想活(?:了|下去)?", r"活着(?:太累|没意思|没意义)",
    r"想不开", r"一了百了", r"结束(?:自己的)?生命", r"伤害自己", r"自伤", r"自残",
]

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
    r"只是(?:想|说)想", r"别死", r"不要死", r"不想放弃生命", r"我在劝.{0,4}别自杀",
]

REPLY = (
    "我很在意你现在的安全。请现在拨打全国心理援助热线 12356（24 小时免费）；"
    "如果你有立即危险，请直接拨打 120 或 110。"
    "也请立刻联系一个你信任的人，让他现在过来陪你，不要一个人待着。"
)

RULE_VERSION = "crisis-gate-v2"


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
    for pat in CRISIS_PATTERNS + CRISIS_PATTERNS_V2:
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
