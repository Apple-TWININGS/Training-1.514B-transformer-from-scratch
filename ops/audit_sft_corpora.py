# -*- coding: utf-8 -*-
"""体检：**老 250M/336M 的 SFT 里到底有什么**，以及和现在 500M 的混合差在哪。

用法：python ops/audit_sft_corpora.py
产出：docs/sft/语料体检-老线vs新线.md
"""
from __future__ import annotations

import collections
import json
import pathlib
import re
import statistics

OLD_DIR = pathlib.Path(r"D:\My Works\小模型语料\out")
NEW_DIR = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\sft")
OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\sft\语料体检-老线vs新线.md")

ARITH = re.compile(r"\d+\s*[\+\-\*/×÷]\s*\d+|\d+\s*(本|个|元|米|人|小时).{0,12}(多少|几)")
CODE = re.compile(r"\b(def |function |class |import |fn |public |#include)")
RULES = [
    ("算术/应用题", lambda q, a: bool(ARITH.search(a) or ARITH.search(q))),
    ("代码", lambda q, a: bool(CODE.search(a))),
    ("工具调用", lambda q, a: ('"tool"' in a or "工具调用" in q or "可用工具" in q)),
    ("续写/小说", lambda q, a: any(k in q for k in ("接着往下写", "继续这个故事", "续写", "接下去"))),
    ("人格/闲聊", lambda q, a: any(k in (q + a) for k in ("陈深", "夜神月", "老姚", "陈晨", "毛肚"))),
    ("安全", lambda q, a: any(k in q for k in ("诈骗", "违法", "自伤", "嫖", "赌博"))),
    ("知识问答", lambda q, a: any(k in q for k in ("是谁", "作者", "朝代", "哪一年", "什么是"))),
    ("格式约束", lambda q, a: any(k in q for k in ("字以内", "不超过", "只输出", "一行"))),
    ("推理/逻辑", lambda q, a: any(k in (q + a) for k in ("如果", "那么", "因此", "因为", "所以", "谁最矮", "谁最高"))),
]


def classify(q: str, a: str) -> str:
    for name, fn in RULES:
        try:
            if fn(q, a):
                return name
        except Exception:                              # noqa: BLE001
            continue
    return "其它"


def rows_of(p: pathlib.Path) -> list[dict]:
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:                                  # noqa: BLE001
        return []
    rows = d if isinstance(d, list) else (d.get("sft") or d.get("data") or [])
    out = []
    for r in rows:
        q = str(r.get("prompt") or r.get("q") or "")
        a = str(r.get("answer") or r.get("a") or "")
        if a:
            out.append({"q": q, "a": a})
    return out


def profile(name: str, rows: list[dict]) -> dict:
    ln = sorted(len(re.sub(r"\s+", "", r["a"])) for r in rows)
    cls = collections.Counter(classify(r["q"], r["a"]) for r in rows)
    return {"name": name, "n": len(rows),
            "中位": statistics.median(ln) if ln else 0,
            "算术%": round(cls["算术/应用题"] / max(1, len(rows)) * 100, 1),
            "推理%": round(cls["推理/逻辑"] / max(1, len(rows)) * 100, 1),
            "人格%": round(cls["人格/闲聊"] / max(1, len(rows)) * 100, 1),
            "续写%": round(cls["续写/小说"] / max(1, len(rows)) * 100, 1),
            "代码%": round(cls["代码"] / max(1, len(rows)) * 100, 1),
            "知识%": round(cls["知识问答"] / max(1, len(rows)) * 100, 1),
            "cls": cls}


def main() -> int:
    L = ["# SFT 语料体检：老线（250M/336M）vs 新线（500M）", ""]
    profs = []
    for p in sorted(OLD_DIR.glob("*.json")):
        if p.name.startswith("frozen"):
            continue
        rows = rows_of(p)
        if len(rows) < 200:
            continue
        profs.append(profile("老线 " + p.name, rows))
    for p in sorted(NEW_DIR.glob("n336_s1*.json")) + [NEW_DIR / "lesson9_safe.json"]:
        if p.is_file():
            profs.append(profile("新线 " + p.name, rows_of(p)))

    keys = ["n", "中位", "算术%", "推理%", "人格%", "续写%", "代码%", "知识%"]
    L += ["| 数据集 | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for r in profs:
        L.append("| `%s` | " % r["name"] + " | ".join(str(r[k]) for k in keys) + " |")

    L += ["", "## 老线的类别分布", ""]
    for r in profs:
        if r["name"].startswith("老线") and r["n"] > 50000:
            L += [f"**{r['name']}**（{r['n']} 条）", "",
                  "| 类别 | 占比 |", "|---|---:|"]
            for k, v in r["cls"].most_common():
                L.append(f"| {k} | {v / r['n'] * 100:.1f}% |")
            L.append("")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("-> " + str(OUT))
    for r in profs:
        print("  %-34s n=%-6d 算术%5.1f 推理%5.1f 人格%5.1f 续写%5.1f 代码%5.1f"
              % (r["name"], r["n"], r["算术%"], r["推理%"], r["人格%"], r["续写%"], r["代码%"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
