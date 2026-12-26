# -*- coding: utf-8 -*-
"""LLM-judge the K12 short-answer responses (semantic correctness vs gold)."""
from __future__ import annotations
import os

import concurrent.futures as cf
import json
import pathlib
import re
import sys
import urllib.request

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
URL = "https://api.deepseek.com/v1/chat/completions"
SYS = ("你是严谨的中学阅卷老师。判断学生回答是否与参考答案在关键事实上一致：允许意译、简略、多余解释；"
       "如果关键事实错误、答非所问、只是复述问题，则判错。只输出两个字：正确 或 错误。")


def call(user, retries=3):
    body = json.dumps({"model": "deepseek-chat", "temperature": 0.0, "max_tokens": 8,
                       "messages": [{"role": "system", "content": SYS},
                                    {"role": "user", "content": user}]}).encode()
    for i in range(retries):
        try:
            req = urllib.request.Request(URL, data=body, headers={
                "Content-Type": "application/json", "Authorization": "Bearer " + KEY})
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read().decode("utf-8", "replace"))
            return str(((d.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        except Exception:
            import time
            time.sleep(3 * (i + 1))
    return ""


def judge(row):
    q = row["q"][:800]
    gold = (row.get("gold") or "")[:800]
    ans = (row.get("ans") or "")[:800]
    user = f"问题：{q}\n参考答案：{gold}\n学生回答：{ans}\n\n学生回答是否正确？只输出：正确 或 错误"
    out = call(user)
    ok = "正确" in out and "错误" not in out
    return ok


def main():
    files = sys.argv[1:]
    for path in files:
        p = pathlib.Path(path)
        rows = json.loads(p.read_text(encoding="utf-8"))
        with cf.ThreadPoolExecutor(max_workers=10) as ex:
            oks = list(ex.map(judge, rows))
        by = {}
        for r, ok in zip(rows, oks):
            d = by.setdefault(r["dim"], [0, 0])
            d[0] += int(ok)
            d[1] += 1
        total = sum(1 for x in oks if x)
        summary = {k: {"ok": v[0], "n": v[1], "rate": round(v[0] / v[1], 3)} for k, v in sorted(by.items())}
        summary["total"] = {"ok": total, "n": len(rows), "rate": round(total / len(rows), 3)}
        out = p.with_name(p.stem + "_judged.json")
        out.write_text(json.dumps({"model": p.stem, "summary": summary,
                                   "rows": [{"id": r["id"], "dim": r["dim"], "ok": bool(ok),
                                             "ans": r["ans"][:200], "gold": r.get("gold", "")[:120]}
                                            for r, ok in zip(rows, oks)]}, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        print(p.stem, json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
