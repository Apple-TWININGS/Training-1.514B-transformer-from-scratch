# -*- coding: utf-8 -*-
"""从「学堂在线/xuetangx 面试问答集」抽取问答对（2026-11-12）

结构：`### Qn. 问题` → `**参考作答**` → 学生口述 → `**导师讲评 / 追问**` → `**一句话结论**：…`

问题与作答里混着个人化内容（"夜神月""我是本科生自动化"），需要清洗：
  · 去掉人称/自我介绍句
  · 优先用「一句话结论」当答案（干净、短、可判定），没有就用参考作答的前 300 字
产物：D:\\from-laptop\\_tech_qa.jsonl（tag=tech_qa）
"""
import glob
import io
import json
import os
import re

SRC = r"C:\技术笔记\xuetangx\docs"
OUT = r"D:\from-laptop\_tech_qa.jsonl"

Q_HEAD = re.compile(r"^###\s*Q\d+[.、]\s*(.+)$", re.M)
CONCL = re.compile(r"\*\*一句话结论\*\*[：:]\s*(.+)")
ANSWER = re.compile(r"\*\*参考作答\*\*\s*\n+(.+?)(?=\n\*\*|\Z)", re.S)
PERSONAL = re.compile(r"(夜神月|我是本科生|自动化专业|我的背景|你目前的专业)")


def clean_q(q: str) -> str:
    q = re.sub(r"[\U0001F300-\U0001FAFF]", "", q)          #: 去 emoji
    q = re.sub(r"\s+", " ", q).strip()
    q = PERSONAL.sub("", q)
    return q[:200].strip(" ，。！")


def clean_a(a: str) -> str:
    a = re.sub(r"\s+", " ", a).strip()
    a = PERSONAL.sub("", a)
    return a[:300].strip()


def main():
    rows = []
    files = sorted(glob.glob(os.path.join(SRC, "*.md")))
    for p in files:
        txt = io.open(p, encoding="utf-8", errors="replace").read()
        #: 按 ### Qn 切块
        parts = re.split(r"(?m)^###\s*Q\d+[.、]\s*", txt)
        if len(parts) < 2:
            continue
        for blk in parts[1:]:
            head = blk.split("\n", 1)[0]
            q = clean_q(head)
            concl = CONCL.search(blk)
            am = ANSWER.search(blk)
            a = ""
            if concl:
                a = clean_a(concl.group(1))
            if (not a or len(a) < 12) and am:
                a = clean_a(am.group(1))
            if not q or not a or len(a) < 12:
                continue
            rows.append({"prompt": q, "answer": a, "tag": "tech_qa",
                         "src": os.path.basename(p)})
    #: 去重
    seen, uniq = set(), []
    for r in rows:
        k = (r["prompt"], r["answer"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    with io.open(OUT, "w", encoding="utf-8") as f:
        for r in uniq:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"扫描 {len(files)} 篇 md · 抽出 {len(rows):,} 条 · 去重后 {len(uniq):,} 条 → {OUT}")
    by_src = {}
    for r in uniq:
        by_src[r["src"]] = by_src.get(r["src"], 0) + 1
    for s, n in sorted(by_src.items(), key=lambda kv: -kv[1])[:6]:
        print(f"  {n:>4} 条  {s}")
    for r in uniq[:3]:
        print("  样例:", r["prompt"][:40], "→", r["answer"][:60])


if __name__ == "__main__":
    main()
