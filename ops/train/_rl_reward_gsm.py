# -*- coding: utf-8 -*-
"""Rule reward for GSM8K-style word problems (GRPO).

Correctness mirrors the project GSM8K evaluator: gold is the number after
``####`` in the reference answer, and the prediction is the last number in the
raw generation.  Format reward is intentionally small and only rewards a final
``#### <number>`` marker, so correctness is not traded away for formatting.

Interface matches ``_grpo.py``: ``score_answer(item, text, n_tokens=...) -> dict``
with ``reward``, ``ok``, ``why`` and ``kind``.
"""
from __future__ import annotations

import re

_NUM = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
_FINAL = re.compile(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*$")


def _clean(text: str) -> str:
    return str(text or "").replace(",", "")


def _nums(text: str) -> list[float]:
    out = []
    for m in _NUM.findall(_clean(text)):
        try:
            out.append(float(m))
        except ValueError:
            continue
    return out


def gold_of(item: dict) -> float | None:
    """Extract the gold number from ``a``/``answer`` (after ``####`` if present)."""
    raw = item.get("gold")
    if raw is not None:
        try:
            return float(str(raw).replace(",", ""))
        except (TypeError, ValueError):
            pass
    ref = str(item.get("a") or item.get("answer") or item.get("want") or "")
    if "####" in ref:
        ref = ref.split("####")[-1]
    nums = _nums(ref)
    return nums[-1] if nums else None


def pred_of(text: str) -> float | None:
    """Same last-number rule as the GSM8K evaluation runner."""
    nums = _nums(text)
    return nums[-1] if nums else None


def format_ok(text: str) -> bool:
    t = str(text or "").strip()
    if not t or len(t) > 4000:
        return False
    return bool(_FINAL.search(t))


def score_answer(item: dict, text: str, n_tokens: int | None = None) -> dict:
    g = gold_of(item)
    p = pred_of(text)
    if g is None:
        return {"reward": 0.0, "ok": False, "why": "bad_gold", "kind": "gsm8k"}
    ok = p is not None and abs(p - g) <= max(1e-6, 1e-4 * max(1.0, abs(g)))
    fmt = format_ok(text)
    # Correctness is the primary signal; formatting is a small shaping bonus.
    reward = (1.0 if ok else 0.0) + (0.1 if fmt else 0.0)
    if ok:
        why = ""
    elif p is None:
        why = "no_number"
    else:
        why = "num_mismatch"
    return {"reward": round(float(reward), 4), "ok": bool(ok), "why": why,
            "kind": "gsm8k", "pred": p, "gold": g, "format_ok": bool(fmt)}


if __name__ == "__main__":
    item = {"tag": "gsm8k_train", "q": "Natalia sold clips...", "a": "... #### 72"}
    for text in ["She sold 48+24 = 72.\n#### 72", "She sold 72.", "#### 71", "no number"]:
        print(text.replace("\n", " "), "->", score_answer(item, text))
