# -*- coding: utf-8 -*-
"""把 D 盘**我们自己项目里的代码**变成"写函数"样本：签名 + 注释 → 函数体。

为什么这么切：我们 code 期中 0/25，缺的不是"代码文本"，是**从一句话需求写出完整函数**的形态。
直接用整个仓库当预训练语料没用（那是"接着写文件"）；切成"题面 → 函数体"才对齐评测。

筛选规则（防垃圾）：
- 只要 Python / C++ / Java / Go 四种（正好对应我们的 code 考卷）；
- 单文件 ≥40 行、函数体 ≥6 行；跳过 tests/、vendor/、node_modules/、生成代码；
- 题面 = 函数签名前的注释块 + 签名本身（截 220 字）。

产出：`docs/doc-index/code_sft_projects.json`
"""
from __future__ import annotations

import json
import pathlib
import re

TARGETS = [r"D:\my_projects\camel", r"D:\my_projects\代码资产", r"D:\my_projects\_wt_sftbulk_mc",
           r"D:\my_projects\千节点Raft架构方案", r"D:\my_projects\POMPD", r"D:\my_projects\EMPR",
           r"D:\my_projects\blocksparse-attn", r"D:\my_projects\GEV-SASA", r"D:\my_projects\Ising-Decoding",
           r"D:\my_projects\carbon-aware-serving", r"D:\my_projects\TAG", r"D:\my_projects\LORA"]
LANGS = {".py": "Python", ".cpp": "C++", ".cc": "C++", ".hpp": "C++", ".java": "Java", ".go": "Go"}
SKIP_PARTS = ("test", "vendor", "node_modules", "__pycache__", ".git", "build", "dist", "gen_")

PY_FUNC = re.compile(r"(?m)^(?P<sig>(?:async\s+)?def\s+\w+\s*\([^)]*\)(?:\s*->\s*[^:]+)?\s*:)\n(?P<body>(?:[ \t]+.*\n|\s*\n){4,})")
C_FUNC = re.compile(r"(?m)^(?P<sig>(?:template\s*<[^>]*>\s*)?(?:[\w:<>,\s\*&]+\s+)+[\w:~]+\s*\([^;{]*\)\s*(?:const)?\s*\{)\n(?P<body>(?:.*\n){4,}?\})")
GO_FUNC = re.compile(r"(?m)^(?P<sig>func\s+(?:\([^)]*\)\s*)?\w+\s*\([^)]*\)\s*(?:\([^)]*\)|[\w\*\[\]]+)?\s*\{)\n(?P<body>(?:.*\n){4,}?\n\})")


def doc_before(lines: list[str], idx: int) -> str:
    out = []
    i = idx - 1
    while i >= 0 and len(out) < 6:
        s = lines[i].strip()
        if not s:
            if out:
                break
            i -= 1
            continue
        if s.startswith(("#", "//", "/*", "*", '"""', "'''")):
            out.append(s.lstrip("#/* ").rstrip('*/" '))
            i -= 1
            continue
        break
    return " ".join(reversed(out)).strip()[:200]


def main() -> int:
    rows = []
    per_lang = {}
    for root_s in TARGETS:
        root = pathlib.Path(root_s)
        if not root.is_dir():
            continue
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            rel = str(p).lower()
            if any(s in rel for s in SKIP_PARTS):
                continue
            lang = LANGS.get(p.suffix.lower())
            if not lang:
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            lines = text.splitlines()
            if len(lines) < 40:
                continue
            rx = PY_FUNC if lang == "Python" else GO_FUNC if lang == "Go" else C_FUNC
            for m in rx.finditer(text):
                body = m.group("body")
                if len(body.strip().splitlines()) < 6:
                    continue
                idx = text[: m.start()].count("\n")
                note = doc_before(lines, idx)
                sig = " ".join(m.group("sig").split())[:150]
                q = (note + " " if note else "") + sig
                if len(q) < 20:
                    continue
                rows.append({"prompt": f"用 {lang} 实现，只给代码，不要解释：\n{q}",
                             "answer": body.rstrip(), "src": str(p.relative_to(root)),
                             "lang": lang})
                per_lang[lang] = per_lang.get(lang, 0) + 1

    out = pathlib.Path("docs/doc-index/code_sft_projects.json")
    out.write_text(json.dumps({"sft": [{"prompt": r["prompt"], "answer": r["answer"]} for r in rows]},
                              ensure_ascii=False), encoding="utf-8")
    print(f"{len(rows)} 条 → {out}")
    print("语言分布：", per_lang)
    for r in rows[:3]:
        print("\n--- 样例 ---")
        print("Q:", r["prompt"][:180].replace("\n", " "))
        print("A:", r["answer"][:150].replace("\n", " ⏎ "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
