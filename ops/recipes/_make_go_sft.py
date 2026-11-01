# -*- coding: utf-8 -*-
"""Go 代码 SFT：从 `D:\\my_projects\\千节点Raft架构方案`（92 个 .go）里切"签名+注释 → 函数体"。

为什么单独写：全盘扫描显示 **Java 0 个文件、C++ 4 个、Go 92 个**——Go 是我们唯一还有量的
非 Python 语言，正好对应 code 考卷里的 Go 题（那题我们两条腿都是 0/1）。

用法：python ops/recipes/_make_go_sft.py
"""
from __future__ import annotations

import json
import pathlib
import re

ROOTS = [pathlib.Path(r"D:\my_projects\千节点Raft架构方案")]
OUT = pathlib.Path("docs/doc-index/code_sft_go.json")
FUNC = re.compile(r"(?m)^(?P<sig>func\s+(?:\([^)]*\)\s*)?\w+\s*\([^)]*\)[^{]*\{)")
SKIP = ("_test.go", "vendor", "gen_")


def main() -> int:
    rows = []
    for root in ROOTS:
        if not root.is_dir():
            continue
        for p in root.rglob("*.go"):
            rel = str(p)
            if any(s in rel for s in SKIP):
                continue
            text = p.read_text(encoding="utf-8", errors="ignore")
            lines = text.splitlines()
            for m in FUNC.finditer(text):
                start = m.end()
                depth, i = 1, start
                while i < len(text) and depth:
                    if text[i] == "{":
                        depth += 1
                    elif text[i] == "}":
                        depth -= 1
                    i += 1
                body = text[m.start():i].rstrip()
                if len(body.splitlines()) < 6:
                    continue
                idx = text[: m.start()].count("\n")
                note = []
                j = idx - 1
                while j >= 0 and lines[j].strip().startswith("//") and len(note) < 4:
                    note.append(lines[j].strip().lstrip("/ ").strip())
                    j -= 1
                note_s = " ".join(reversed(note))[:180]
                sig = " ".join(m.group("sig").split())[:150]
                q = (note_s + " " if note_s else "") + sig
                rows.append({"prompt": f"用 Go 实现，只给代码，不要解释：\n{q}",
                             "answer": body, "src": str(p.relative_to(root))})
    OUT.write_text(json.dumps({"sft": [{"prompt": r["prompt"], "answer": r["answer"]} for r in rows]},
                              ensure_ascii=False), encoding="utf-8")
    print(f"{len(rows)} 条 Go SFT → {OUT}")
    for r in rows[:2]:
        print("\nQ:", r["prompt"][:150].replace("\n", " "))
        print("A:", r["answer"][:200].replace("\n", " ⏎ "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
