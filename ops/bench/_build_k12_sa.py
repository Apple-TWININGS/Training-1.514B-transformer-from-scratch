# -*- coding: utf-8 -*-
"""K12 short-answer (简答) version: strip MCQ options, ask every question open-ended."""
import json
import pathlib
import re

BASE = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\.cache")
SRC = BASE / "eval_k12_200.jsonl"
OUT = BASE / "eval_k12_sa.jsonl"


def strip_options(q):
    # our MCQs store options separately; if the stem still contains "A." lines, cut them
    q = re.split(r"\n\s*A[.、]\s", q)[0]
    return q.strip()


def main():
    rows = []
    for line in open(SRC, encoding="utf-8"):
        it = json.loads(line)
        q = strip_options(it["q"])
        if it["type"] == "mcq":
            q = q + "（请直接写出答案内容，不要只写字母）"
        else:
            q = q + "（请简要回答）"
        rows.append({"id": it["id"], "dim": it["dim"], "src_type": it["type"], "q": q, "gold": it["a"]})
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", len(rows), "->", OUT)


if __name__ == "__main__":
    main()
