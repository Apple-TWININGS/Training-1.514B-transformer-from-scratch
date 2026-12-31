# -*- coding: utf-8 -*-
"""Pure-python helpers for the V16 C-Eval full-val evaluation.

Kept free of torch/pandas so the prompt template and answer parsing can be
unit-tested locally (Windows) without a GPU.

Prompt template = official C-Eval "answer-only prompt" from the C-Eval README:
    以下是中国关于{科目}考试的单项选择题，请选出其中的正确答案。

    {题目}
    A. {选项A}
    B. {选项B}
    C. {选项C}
    D. {选项D}
    答案：A
    [k-shot demo, k=0 for zero-shot; each demo followed by a blank line]

    {测试题目}
    A. ...
    D. ...
    答案：
"""
from __future__ import annotations

LETTERS = "ABCD"
HEADER = "以下是中国关于{cn}考试的单项选择题，请选出其中的正确答案。\n\n"


def question_block(row) -> str:
    """Question + A-D options; row is any mapping with question/A/B/C/D."""
    def s(k: str) -> str:
        v = row[k]
        return str(v).strip()

    return (f"{s('question')}\n"
            f"A. {s('A')}\n"
            f"B. {s('B')}\n"
            f"C. {s('C')}\n"
            f"D. {s('D')}\n")


def gold_letter(row) -> str:
    return str(row["answer"]).strip().upper()[:1]


def render_prompt(row, cn_name: str, demos=()) -> str:
    """Official C-Eval answer-only prompt. demos=() -> zero-shot; 5 dev rows -> 5-shot."""
    parts = [HEADER.format(cn=cn_name)]
    for d in demos:
        parts.append(question_block(d) + f"答案：{gold_letter(d)}\n\n")
    parts.append(question_block(row) + "答案：")
    return "".join(parts)


def parse_pred(raw: str) -> str:
    """Identical rule to the V16 CMMLU full script:
    first character in the decoded answer that is one of A/B/C/D (uppercase).
    """
    return next((ch for ch in raw if ch in LETTERS), "")


def parse_pred_strict(raw: str) -> str:
    """Diagnostic-only tolerant parser: leading optional label/punctuation then A-D
    (case-insensitive). Not used for the headline score."""
    t = (raw or "").strip()
    if not t:
        return ""
    import re
    m = re.match(r"^[\s\(（【\[]*([A-Da-d])(?![A-Za-z])", t)
    if m:
        return m.group(1).upper()
    m = re.match(r"^(?:正确答案|答案|选项|应选|故选|选择|选)?\s*(?:是|为)?\s*[:：]?\s*"
                 r"[\(（【\[]*([A-Da-d])(?![A-Za-z])", t)
    if m:
        return m.group(1).upper()
    return ""


def answer_only_follow(raw: str) -> bool:
    """True when the decoded answer is a single A-D letter (optionally with punctuation)."""
    t = (raw or "").strip().rstrip("。.;；,，")
    t = t.strip("()（）[]【】 ")
    return len(t) == 1 and t.upper() in LETTERS
