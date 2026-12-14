# -*- coding: utf-8 -*-
"""GRPO / RFT 的规则奖励（2026-12-15）

按题源判对错：
  · 610 题（item 带 `check`）→ `judge_item`（关键词 / code 执行 / 格式）；
  · `arith*` / `math_chain` / `logic_word` / `vert_*` → 数值比对（取参考答案最后一个数）；
  · 其它 `logic_*` → `答案：X` 的最终答案比对（能/不能、排序串）；
  · `code_bank300` 暂记 0（缺单测，见 docs/sft/GRPO方案-R1式-20261119.md）。

总分 `reward = 0.7*correct + 0.2*format_ok + 0.1*(1-len_pen)`（方案 §3.2）。
"""
from __future__ import annotations

import importlib.util
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
_JUDGE = None

_NUM = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
_ANS = re.compile(r"答案\s*[:：]\s*([^\n]+)")
_NORM = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9①-⑳]")


def _judge():
    global _JUDGE
    if _JUDGE is not None:
        return _JUDGE
    dist = REPO / "dist" / "judge_v5"
    if (dist / "judge.py").is_file():
        sys.path.insert(0, str(dist))
        try:
            import judge as _j
            _JUDGE = _j.judge_item
            return _JUDGE
        except Exception:
            pass
    sys.path.insert(0, str(REPO))
    try:
        from research.bench_judge import judge_item as _ji
        _JUDGE = _ji
    except Exception:
        _JUDGE = False
    return _JUDGE


def _nums(text: str) -> list[float]:
    out = []
    for m in _NUM.findall(str(text or "")):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            continue
    return out


def _answer_tail(ref: str) -> str:
    m = _ANS.findall(ref or "")
    if m:
        return m[-1].strip()
    lines = [x.strip() for x in (ref or "").splitlines() if x.strip()]
    return lines[-1] if lines else ""


def _norm(text: str) -> str:
    return _NORM.sub("", str(text or ""))


def kind_of(item: dict) -> str:
    if item.get("check"):
        return "check"
    tag = str(item.get("tag") or "")
    if tag in ("arith", "arith_drill", "math_chain", "logic_word", "arith_vertical") \
            or tag.startswith("vert_") or tag.startswith("arith_"):
        return "numeric"
    if tag.startswith("logic_"):
        return "exact"
    if tag == "code_bank300":
        return "code"
    return "exact"


def _numeric_ok(item: dict, text: str) -> bool:
    ref = str(item.get("a") or item.get("answer") or item.get("want") or "")
    nums = _nums(_answer_tail(ref)) or _nums(ref)
    if not nums:
        return False
    target = nums[-1]
    for g in _nums(text):
        if abs(g - target) <= max(1e-6, 1e-4 * max(1.0, abs(target))):
            return True
    return False


def _exact_ok(item: dict, text: str) -> bool:
    ref = str(item.get("a") or item.get("answer") or item.get("want") or "")
    target = _answer_tail(ref)
    tn = _norm(target)
    gn = _norm(_answer_tail(text) or text)
    if not tn:
        return False
    if tn in ("能", "不能"):
        return ("不能" in gn) == (tn == "不能")
    if tn in gn:
        return True
    #: 端点相同的数值答案（`34 人` vs `34`）也接受
    tns, gns = _nums(target), _nums(text)
    if tns and gns:
        t = tns[-1]
        return any(abs(g - t) <= max(1e-6, 1e-4 * max(1.0, abs(t))) for g in gns)
    return False


def _format_ok(text: str) -> bool:
    t = str(text or "").strip()
    if not t:
        return False
    if len(t) > 800:
        return False
    for k in (24, 16):
        if len(t) >= 2 * k:
            seen = set()
            for i in range(len(t) - k + 1):
                g = t[i:i + k]
                if g in seen:
                    return False
                seen.add(g)
    return True


def score_answer(item: dict, text: str, n_tokens: int | None = None) -> dict:
    """返回 {reward, ok, why, kind}；reward 在 0–1（0.7 正确 + 0.2 格式 + 0.1 长度）。"""
    kind = kind_of(item)
    t = str(text or "")
    if kind == "check":
        fn = _judge()
        if not fn:
            return {"reward": 0.0, "ok": False, "why": "no_judge", "kind": kind}
        try:
            v = fn(item, t)
            ok = bool(v.get("ok"))
            why = str(v.get("why") or "")
        except Exception as exc:
            ok, why = False, type(exc).__name__
    elif kind == "numeric":
        ok = _numeric_ok(item, t) if t.strip() else False
        why = "" if ok else "num_mismatch"
    elif kind == "exact":
        ok = _exact_ok(item, t) if t.strip() else False
        why = "" if ok else "exact_mismatch"
    elif kind == "code":
        ok, why = False, "code_no_tests"
    else:
        ok, why = False, "unknown_kind"
    ntok = int(n_tokens) if n_tokens is not None else max(1, len(t))
    len_pen = min(1.0, max(0.0, (ntok - 256) / 256.0))
    fmt = 1.0 if _format_ok(t) else 0.0
    reward = 0.7 * (1.0 if ok else 0.0) + 0.2 * fmt + 0.1 * (1.0 - len_pen)
    return {"reward": round(float(reward), 4), "ok": bool(ok), "why": why, "kind": kind}


if __name__ == "__main__":
    demo = {"tag": "arith_drill", "q": "1+1=?", "a": "答案：2"}
    print(score_answer(demo, "1+1=2"))
