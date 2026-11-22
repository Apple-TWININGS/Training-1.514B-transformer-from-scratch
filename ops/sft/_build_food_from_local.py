# -*- coding: utf-8 -*-
"""把本地「美食/小吃」三份 txt 转成 SFT 问答对（2026-11-22）。

源：E:\\corpus_local\\小模型语料\\{01_毛肚_海底捞_烧烤, 02_红烧肉_烤鸭_老北京小吃,
    03_200种中西式菜肴烹饪方法}.txt
做法：① 已有「问：… 答：…」直接收；② 「名称｜做法」按菜名转「怎么做」；
      ③ 连续陈述句按首词聚成一组，转成「X 的要点」5–8 句答案。
"""
from __future__ import annotations

import json
import pathlib
import re

SRC_DIR = pathlib.Path(r"E:\corpus_local\小模型语料")
OUT = pathlib.Path("docs/sft/美食-20261122.jsonl")
FILES = ["01_毛肚_海底捞_烧烤.txt", "02_红烧肉_烤鸭_老北京小吃.txt",
         "03_200种中西式菜肴烹饪方法.txt"]
QA = re.compile(r"问[：:]\s*(.+?)\s*答[：:]\s*(.+)")
PIPE = re.compile(r"^\d*\s*([^｜|]+)[｜|](.+)$")


def main() -> None:
    rows, seen = [], set()

    def add(q: str, a: str, tag: str) -> None:
        q, a = q.strip(), a.strip()
        if len(q) < 2 or len(a) < 8:
            return
        k = q[:40] + a[:40]
        if k in seen:
            return
        seen.add(k)
        rows.append({"prompt": f"问：{q}\n答：", "answer": a, "tag": tag})

    for name in FILES:
        p = SRC_DIR / name
        if not p.exists():
            print("缺", p)
            continue
        lines = [x.strip() for x in p.read_text(encoding="utf-8", errors="replace").splitlines()]
        lines = [x for x in lines if x]
        group: list[str] = []
        group_key = ""

        def flush() -> None:
            nonlocal group, group_key
            if len(group) >= 2:
                body = "".join(s if s.endswith("。") else s + "。" for s in group[:6])
                add(f"{group_key}有什么讲究？", body, "food_know")
            group = []

        for ln in lines:
            m = QA.search(ln)
            if m:
                add(m.group(1), m.group(2), "food_qa")
                continue
            m = PIPE.match(ln)
            if m:
                flush()
                dish, method = m.group(1).strip(), m.group(2).strip()
                add(f"{dish}怎么做？", method, "recipe")
                continue
            #: 陈述句：按“前四个字”聚组
            key = re.split(r"[是要的能不能可以按用把]", ln, maxsplit=1)[0][:6]
            if group and key[:3] != group_key[:3]:
                flush()
            group_key = key or group_key
            group.append(ln)
        flush()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    lens = sorted(len(r["answer"]) for r in rows)
    print(f"生成 {len(rows)} 条 → {OUT}")
    print(f"答案中位 {lens[len(lens)//2]} 字 · 最长 {lens[-1]} 字")


if __name__ == "__main__":
    main()
