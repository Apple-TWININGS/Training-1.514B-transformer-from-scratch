# -*- coding: utf-8 -*-
"""RAG 引用式回答：强制输出带真实 id 的 JSON（2026-11-11）

约束输出形状：

    {"answer": "……", "doc_ids": [...], "regulation_ids": [...]}

`answer` 自由文本；两个 id 列表用 `validate()` 事后核对必须来自本次检索到的集合
（列表内部是自由串，因为 JsonGrammar 目前不做枚举约束 —— 先保证「形状合法」，
再用集合校验堵住「编造出处」）。
"""
from __future__ import annotations

import json
import re

from ops.chat._constrain import JsonGrammar

KEYS = [("answer", "str"), ("doc_ids", "list"), ("regulation_ids", "list")]


def grammar() -> JsonGrammar:
    return JsonGrammar(KEYS)


def prompt(question: str, docs, regs) -> str:
    """把检索结果拼成提示词（id 用方括号标出，模型只需照抄）。"""
    d = "\n".join(f"[doc {i}] {t[:300]}" for i, t in docs)
    r = "\n".join(f"[reg {i}] {t[:300]}" for i, t in regs)
    return (f"参考资料：\n{d}\n{r}\n\n"
            f"问题：{question}\n"
            f"请只输出 JSON：{{\"answer\": \"...\", \"doc_ids\": [...], \"regulation_ids\": [...]}}，"
            f"id 只能取上面出现过的编号。")


def validate(text: str, doc_ids, reg_ids) -> tuple[bool, list[str]]:
    """返回 (是否合格, 问题列表)。"""
    issues = []
    try:
        obj = json.loads(text)
    except Exception as e:                      # noqa: BLE001
        return False, [f"不是合法 JSON: {e}"]
    if not isinstance(obj, dict):
        return False, ["顶层不是对象"]
    for k in ("answer", "doc_ids", "regulation_ids"):
        if k not in obj:
            issues.append(f"缺字段 {k}")
    if not isinstance(obj.get("answer"), str) or not obj.get("answer", "").strip():
        issues.append("answer 为空")
    allow_d = {str(x) for x in doc_ids}
    allow_r = {str(x) for x in reg_ids}
    for key, allow in (("doc_ids", allow_d), ("regulation_ids", allow_r)):
        v = obj.get(key, [])
        if not isinstance(v, list):
            issues.append(f"{key} 不是数组")
            continue
        bad = [str(x) for x in v if str(x) not in allow]
        if bad:
            issues.append(f"{key} 含不存在的 id: {bad[:3]}")
    return (not issues), issues


def extract_ids(text: str) -> tuple[list[str], list[str]]:
    """从自由文本里兜底抓 id（模型没按格式输出时用）。"""
    d = re.findall(r"\[doc\s*([0-9A-Za-z_\-]+)\]", text)
    r = re.findall(r"\[reg\s*([0-9A-Za-z_\-]+)\]", text)
    return d, r
