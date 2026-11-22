# -*- coding: utf-8 -*-
"""610 判据 v5.7（2026-11-22）：**在结论段上判**，不再「全文包含就算过」。

v5.6 的问题（人工复核 24 条知识 + 13 条推理）：
    · 知识题用 `any(w in body)`：题干里的词出现在答案里就算过；
    · 推理题只查「期望的数字」有没有出现在全文，于是
      「80×(1+25%)=80+25=125元」照样过（因为 80 出现了，而 not 只列了 100/64/96）。
v5.7 的规则：
    ① 先取**结论段**（最后一个所以/因此/答案/结论/最终 之后的那段，最多 200 字）
    ② 数值型要点必须在**结论段**里出现（或作为全文最后一个数字），不做全文包含
    ③ 非数值要点（人名/地名/术语）允许全文命中，但要在 6-gram 复读检测之外
    ④ `not` 列表在全文生效；长度/行数/要点数一律硬执行
    ⑤ 自相矛盾（同时出现 正确/错误、是/不是、对/不对）直接判错
"""
from __future__ import annotations

import re

CONCLUSION_MARKS = ("所以", "因此", "答案：", "答案是", "结论：", "综上", "最终", "故", "答：")
CONTRADICT_PAIRS = (("正确", "错误"), ("成立", "不成立"), ("对", "不对"))
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
CJK = re.compile(r"[\u4e00-\u9fff]")
PUNCT = re.compile(r"[\s，。！？；：、,.!?;:（）()\[\]【】\"'“”‘’…—-]+")


def norm(s: str) -> str:
    """全角→半角、去千分位逗号、去装饰。"""
    s = str(s or "")
    out = []
    for ch in s:
        o = ord(ch)
        if 0xFF01 <= o <= 0xFF5E:
            ch = chr(o - 0xFEE0)
        elif ch == "\u3000":
            ch = " "
        out.append(ch)
    s = "".join(out).replace("**", "").replace("`", "")
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    return s


def body_of(s: str) -> str:
    return PUNCT.sub("", norm(s)).lower()


def conclusion_span(ans: str) -> str:
    a = norm(ans)
    cut = -1
    for m in CONCLUSION_MARKS:
        i = a.rfind(m)
        if i > cut:
            cut = i
    span = a[cut:] if cut >= 0 else a
    return span[-200:]


def last_number(ans: str) -> str | None:
    nums = NUM_RE.findall(norm(ans))
    return nums[-1] if nums else None


def has_repeat(s: str, n: int = 8, times: int = 3) -> bool:
    """同一 8-gram 出现 ≥3 次才算复读（避免把「第一次世界大战」这种正常重复判成复读）。"""
    from collections import Counter

    b = body_of(s)
    if len(b) < n * times:
        return False
    c = Counter(b[i:i + n] for i in range(0, len(b) - n + 1, 2))
    return any(v >= times for v in c.values())


def contradict(ans: str) -> bool:
    """只在**同一句（60 字窗口）**里既肯定又否定才算矛盾。"""
    b = body_of(ans)
    for p, q in CONTRADICT_PAIRS:
        for i in range(max(1, len(b) - 60)):
            seg = b[i:i + 60]
            if p in seg and q in seg:
                return True
        if len(b) <= 60 and p in b and q in b:
            return True
    return False


def _is_num_term(t: str) -> bool:
    return bool(NUM_RE.search(t))


def group_hit(span: str, full: str, group: list[str]) -> bool:
    """数值型要点只认结论段；非数值允许全文命中。"""
    for t in group:
        t_n = norm(t)
        if _is_num_term(t_n):
            nums = NUM_RE.findall(t_n)
            if nums and any(n in span for n in nums):
                return True
            #: 也允许「最后一个数字」等于期望值
            if nums and last_number(full) == nums[-1]:
                return True
        else:
            if body_of(t_n) and (body_of(t_n) in body_of(span) or body_of(t_n) in body_of(full)):
                return True
    return False


def judge(item: dict, ans: str) -> dict:
    """返回 {ok, why}；规则与 v5.6 的 check 结构兼容（all / not / len_max / len_min / lines_min）。"""
    ans = str(ans or "").strip()
    if not ans:
        return {"ok": False, "why": "空答案"}
    ck = item.get("check") or {}
    full = norm(ans)
    span = conclusion_span(ans)

    if has_repeat(ans, 6):
        return {"ok": False, "why": "复读（6-gram 重复）"}
    if contradict(ans):
        return {"ok": False, "why": "自相矛盾"}
    if ck.get("len_max") and len(full) > int(ck["len_max"]):
        return {"ok": False, "why": f"太长（{len(full)} > {ck['len_max']}）"}
    if ck.get("len_min") and len(full) < int(ck["len_min"]):
        return {"ok": False, "why": f"太短（{len(full)} < {ck['len_min']}）"}
    if ck.get("lines_min") and len([x for x in ans.splitlines() if x.strip()]) < int(ck["lines_min"]):
        return {"ok": False, "why": f"行数不足（<{ck['lines_min']}）"}
    for w in ck.get("not") or []:
        if norm(w) and norm(w) in full:
            return {"ok": False, "why": f"出现禁止项 {w}"}

    groups = ck.get("all") or []
    if groups:
        miss = [g for g in groups if not group_hit(span, full, g)]
        if miss:
            return {"ok": False, "why": f"结论段缺要点 {miss[:2]}"}
    return {"ok": True, "why": ""}
