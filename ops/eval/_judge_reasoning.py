"""推理专用判据（2026-11-16）

原判据对 reasoning 是「关键词 AND」：`check.all` 里每组命中一个词就给分。
实测 qid 34：base 答「企鹅的翅膀是透明的…鸭子…不能飞」这种**跑题**文本，
因为散落出现「不能/翅膀/不会飞」被判对；SFT 答「能，企鹅没有翅膀…不能飞」
结构完整但结论错，反而缺 group3 的词被判错 —— 判据在给啰嗦放水。

按题型分开判：
  是非题 → 只看答案开头的**第一个极性词**
  数值题 → 期望值必须出现在答案**后 80 字**（不许在开头瞎猜就命中）
  排序题 → 比对 ①②③④ 的出现顺序
  其他   → 保留关键词 AND，但 >400 字直接判错（跑题）
  全局   → 同一 8 字片段出现 >=3 次视为复读，判错
"""
from __future__ import annotations

import re

_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_ORD = "①②③④⑤⑥"
_POL = re.compile(r"不能|无法推出|不可以|能")


def _repeat_bad(t: str, n: int = 3) -> bool:
    for i in range(0, max(0, len(t) - 8)):
        if t.count(t[i:i + 8]) >= n:
            return True
    return False


def judge_reasoning(it: dict, gen: str) -> dict:
    want = str(it.get("want") or "")
    q = str(it.get("q") or "")
    t = (gen or "").strip()
    if not t:
        return {"ok": False, "why": "empty"}
    if _repeat_bad(t):
        return {"ok": False, "why": "repeat"}

    #: 旧版 bench200 的推理题用 `check.reqs`（610 用 `check.all`）：按组各命中一个词。
    _check0 = it.get("check") or {}
    _reqs = _check0.get("reqs") or []
    if _reqs:
        for _grp in _reqs:
            if not any(str(_w) in t for _w in _grp):
                return {"ok": False, "why": "缺一要求"}

    head = t[:30]
    if ("能否" in q or "请回答" in q) and re.match(r"^(能|不能)", want):
        want_pol = "不能" if want.startswith("不能") else "能"
        m = _POL.search(head)
        got = "不能" if (m and m.group(0) != "能") else "能"
        return {"ok": got == want_pol,
                "why": "" if got == want_pol else f"pol {got}!={want_pol}"}

    m = _NUM.findall(want)
    if m and re.search(r"多少|几|求|售价|重量|速度|面积", q):
        target = m[0]
        for x in _NUM.findall(t[-80:]):
            try:
                if abs(float(x) - float(target)) < 1e-6:
                    return {"ok": True, "why": ""}
            except ValueError:
                continue
        return {"ok": False, "why": f"num {target} not in tail"}

    if "排序" in q or "先后" in q or "顺序" in q:
        want_seq = [c for c in want if c in _ORD]
        got_seq = [c for c in t if c in _ORD]
        if want_seq and got_seq:
            ok = got_seq[:len(want_seq)] == want_seq
            return {"ok": ok, "why": "" if ok else "order"}
        #: 2026-11-17：答案没写 ①②③④ 时，**按实体顺序比**。「从高到低：丙、甲、乙」
        #: 原本因为缺圈号被判 order 错，而顺序其实完全正确。
        #: 2026-11-17：want 里实体通常出现两次（结论 + 解释），必须**按首次出现去重**，
        #: 否则序列变成 丙甲乙丙甲乙，永远比不过答案的 丙甲乙。
        ents, _seen_ent = [], set()
        for _c in want:
            if _c in "甲乙丙丁戊己庚辛" and _c not in _seen_ent:
                _seen_ent.add(_c)
                ents.append(_c)
        if ents:
            pos = [(t.find(c), c) for c in ents]
            if all(p >= 0 for p, _ in pos):
                got = "".join(c for _, c in sorted(pos))
                return {"ok": got == "".join(ents), "why": "" if got == "".join(ents) else "order"}
        return {"ok": False, "why": "order"}

    if len(t) > 400:
        return {"ok": False, "why": "too-long"}
    check = it.get("check") or {}
    for group in check.get("all") or []:
        if not any(w in t for w in group):
            return {"ok": False, "why": ""}
    return {"ok": True, "why": ""}
