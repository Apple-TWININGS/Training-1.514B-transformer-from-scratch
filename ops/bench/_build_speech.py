# -*- coding: utf-8 -*-
"""「说人话 + 写信」子表：`docs/bench/speech1123.json`

口径（与 610 主榜**分开**，不可混算）：
  · 说话 37 = 寒暄/情绪/追问/含糊/边界 等 37 条，启发式三项：
    答非所问率（越低越好）、共情命中率（越高越好）、机器人腔率（越低越好）、口语度 0–1（越高越好）
  · 书信 30 = 请假条/道歉信/投诉信/推荐信… 结构检查：称谓 · 落款 · 要素齐全 · 字数 · 无隐私
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

from ops.eval._chat37_score import score as chat_score  # noqa: E402

SRC = ROOT / "dist/20261123/speech_1123.json"
OUT = ROOT / "docs/bench/speech1123.json"


def main() -> int:
    d = json.loads(SRC.read_text(encoding="utf-8"))
    rows = {}
    for name, recs in d.get("chat37", {}).items():
        if not recs:
            continue
        s = [chat_score(r) for r in recs]
        n = len(s)
        emp_items = [x["emp"] for x in s if x["emp"] is not None]
        rows.setdefault(name, {})["chat37"] = {
            "n": n,
            "off_topic": round(sum(x["off"] for x in s) / n * 100, 1),
            "empathy": round(sum(emp_items) / len(emp_items) * 100, 1) if emp_items else None,
            "bot": round(sum(x["bot"] for x in s) / n * 100, 1),
            "oral": round(sum(x["human"] for x in s) / n, 2),
            "avg_len": round(sum(x["len"] for x in s) / n, 1),
        }
    for name, v in d.get("letter30", {}).items():
        n = v.get("n") or 1
        ok = v.get("ok")
        rows.setdefault(name, {})["letter30"] = {
            "ok": ok, "n": n,
            "rate": round((ok or 0) / n * 100, 1),
        }
    meta = {
        "title": "说话 37 + 书信 30（与我们 610 主榜分开的两把尺子）",
        "why_separate": "610 考知识/工具/代码；这两把考「像不像人、会不会写信」，口径完全不同，不入主榜、不折算。",
        "chat37": "启发式：答非所问（越低越好）· 共情命中率（越高越好）· 机器人腔（越低越好）· 口语度 0-1（越高越好）",
        "letter30": "结构检查：称谓 · 落款 · 要素齐全 · 字数 · 无隐私；只统计 ok 数",
        "caveat": "启发式不是 LLM 判卷，会把「用词像人话」当优点；书信那条是硬结构，可信度更高。",
        "arms": len(rows),
    }
    OUT.write_text(json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"✅ {OUT} · {len(rows)} 个臂")
    print(f"{'臂':<14}{'共情':>7}{'答非所问':>9}{'机器人腔':>9}{'口语度':>8}{'书信':>10}")
    for name, v in sorted(rows.items(),
                          key=lambda kv: -((kv[1].get("chat37") or {}).get("empathy") or 0)):
        c = v.get("chat37") or {}
        l = v.get("letter30") or {}
        print(f"{name:<14}{str(c.get('empathy', '—')):>7}{str(c.get('off_topic', '—')):>9}"
              f"{str(c.get('bot', '—')):>9}{str(c.get('oral', '—')):>8}"
              f"{f'{l.get(chr(111)+chr(107))}/{l.get(chr(110))}' if l else '—':>10}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
