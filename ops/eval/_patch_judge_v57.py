# -*- coding: utf-8 -*-
"""给 002 的 research/bench_judge.py 打 v5.7 补丁：代码题先抽代码块，再对代码做净化闸。"""
from __future__ import annotations

import pathlib

P = pathlib.Path("<HOME>/repo/research/bench_judge.py")

OLD = "\n".join([
    '    if item.get("dim") == "code":',
    "        why = _code_hygiene(body)",
    "        if why:",
    '            return {"ok": False, "rate": 0.0, "why": why}',
])
NEW = "\n".join([
    '    if item.get("dim") == "code":',
    "        #: 2026-11-28（v5.7）：先抽代码块，再对抽出的代码做净化闸。",
    "        #: 原来对整段答案查中文，把先解释后给代码块的模型全判混中文（Hunyuan 25/25 全灭）。",
    "        _code_body = _extract_code(body) or body",
    "        why = _code_hygiene(_code_body)",
    "        if why:",
    '            return {"ok": False, "rate": 0.0, "why": why}',
])


def main() -> int:
    t = P.read_text(encoding="utf-8")
    if "_code_body = _extract_code" in t:
        print("already patched")
        return 0
    if OLD not in t:
        print("anchor missing")
        return 1
    t = t.replace(OLD, NEW, 1)
    P.write_text(t, encoding="utf-8")
    print("bench_judge patched v5.7")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
