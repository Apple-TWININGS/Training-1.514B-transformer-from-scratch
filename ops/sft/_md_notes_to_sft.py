#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把「自己整理」的 Markdown 笔记/问答集，转成 SFT 问答对。

来源（用户 2026-10-30 指定）
    D:\\Users\\wangx37\\Desktop\\JL\\xuetangx\\docs      学堂在线课程笔记 + 面试问答集（60 个 md）
    E:\\B站专栏 自己整理                                  7 个专题笔记（物理/天文/ML/量化/金融数学…）

两种抽取
--------
1) **问答集**：正文里有 `问：… 答：…`（或 `Q:` / `A:`）的，直接配对；
2) **技术笔记**：按 `##` / `###` 标题切段，生成 `prompt = 讲讲「<标题>」`、`answer = 该段正文`，
   只保留 80–1500 字的段（太短没信息，太长超出小模型上下文）。

产物
----
    docs/sft/notes_kb.jsonl     {"prompt": ..., "answer": ..., "_meta": {...}}
    docs/sft/notes_kb.md        统计 + 抽样
"""
from __future__ import annotations

import json
import pathlib
import re

ROOTS = [
    #: 2026-10-30 核对：`D:\my_projects\HTML` 与 `E:\B站专栏 自己整理` 的内容**已经进过 v20**
    #: （`my_docs` 5.4M token / `my_code` 6.8M token），且 SFT s10–s17 都用过 ⇒ 不要重复喂。
    #: 只有学堂在线这 60 个 md 是全空的，所以这里只收它。
    pathlib.Path(r"D:\Users\wangx37\Desktop\JL\xuetangx\docs"),
]
OUT_J = pathlib.Path("docs/sft/notes_kb.jsonl")
OUT_M = pathlib.Path("docs/sft/notes_kb.md")

QA_RE = re.compile(r"^\s*(?:问[：:]|\*\*问\*\*|Q[:：])\s*(.+?)\s*$")
AA_RE = re.compile(r"^\s*(?:答[：:]|\*\*答\*\*|A[:：])\s*(.*)$")
HEAD_RE = re.compile(r"^(#{2,3})\s+(.+?)\s*$")
#: 学堂「面试问答集」的格式：`### Q1. 面试官会怎么问` → `**参考作答**` → `**导师讲评 / 追问**`
QNUM_RE = re.compile(r"^#{3,4}\s*Q\d+[.、]\s*(.+?)\s*$")
ANS_MARK = "参考作答"
STOP_MARKS = ("导师讲评", "追问", "一句话结论")


def extract_qnum_blocks(lines: list[str], src: str) -> list[dict]:
    """抓 `### Qn. …` + `**参考作答**` 这种一对一的问答实录。"""
    out = []
    i, n = 0, len(lines)
    while i < n:
        m = QNUM_RE.match(lines[i])
        if not m:
            i += 1
            continue
        q = m.group(1).strip()
        i += 1
        # 题面可能继续几行，直到遇到「参考作答」
        while i < n and ANS_MARK not in lines[i] and not QNUM_RE.match(lines[i]):
            t = lines[i].strip()
            if t and not t.startswith("**"):
                q += " " + t
            i += 1
        if i >= n or ANS_MARK not in lines[i]:
            continue
        i += 1
        buf: list[str] = []
        while i < n and not QNUM_RE.match(lines[i]):
            t = lines[i].strip()
            if any(s in t for s in STOP_MARKS) or HEAD_RE.match(lines[i]):
                break
            if t:
                buf.append(t if not t.startswith("**") else "")
            i += 1
        a = "\n".join(x for x in buf if x).strip()
        q = re.sub(r"^(夜神月|小夜|导师)[，,、]\s*", "", q)
        if len(q) >= 6 and 20 <= len(a) <= 3000:
            out.append({"prompt": q, "answer": a, "_meta": {"source": src, "kind": "qa"}})
    return out


def split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def extract_qa(lines: list[str], src: str) -> list[dict]:
    """滑窗找 `问：` 紧跟 `答：` 的结构。"""
    out = []
    i = 0
    while i < len(lines):
        mq = QA_RE.match(lines[i])
        if not mq:
            i += 1
            continue
        q = mq.group(1).strip()
        buf: list[str] = []
        j = i + 1
        started = False
        while j < len(lines):
            ma = AA_RE.match(lines[j])
            if ma:
                started = True
                if ma.group(1).strip():
                    buf.append(ma.group(1).strip())
                j += 1
                continue
            if QA_RE.match(lines[j]) or HEAD_RE.match(lines[j]):
                break
            if started and lines[j].strip():
                buf.append(lines[j].strip())
            elif not started:
                # 答 与 问 之间可能隔一行
                pass
            j += 1
        a = "\n".join(buf).strip()
        if len(q) >= 4 and 20 <= len(a) <= 2000:
            out.append({"prompt": q, "answer": a, "_meta": {"source": src, "kind": "qa"}})
        i = j
    return out


def extract_sections(text: str, src: str) -> list[dict]:
    """按 ##/### 标题切段。"""
    lines = text.splitlines()
    out = []
    head = None
    buf: list[str] = []
    for ln in lines:
        m = HEAD_RE.match(ln)
        if m:
            if head and buf:
                body = "\n".join(buf).strip()
                if 80 <= len(body) <= 1500:
                    out.append({"prompt": f"讲讲「{head}」",
                                "answer": body,
                                "_meta": {"source": src, "kind": "section"}})
            head, buf = m.group(2).strip(), []
        elif head is not None:
            buf.append(ln)
    if head and buf:
        body = "\n".join(buf).strip()
        if 80 <= len(body) <= 1500:
            out.append({"prompt": f"讲讲「{head}」", "answer": body,
                        "_meta": {"source": src, "kind": "section"}})
    return out


def main() -> int:
    rows: list[dict] = []
    per_file = []
    for root in ROOTS:
        if not root.is_dir():
            print(f"  跳过（不存在）：{root}")
            continue
        for p in sorted(root.rglob("*.md")):
            text = p.read_text(encoding="utf-8", errors="replace")
            src = f"{root.name}/{p.name}"
            lines = text.splitlines()
            qnum = extract_qnum_blocks(lines, src)
            qa = [] if qnum else extract_qa(lines, src)
            sec = [] if (qnum or qa) else extract_sections(text, src)
            got = qnum + qa + sec
            kind = "问答实录" if qnum else ("问答" if qa else "笔记")
            per_file.append((src, len(got), len(text), kind))
            rows.extend(got)

    OUT_J.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_J, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tot_chars = sum(len(r["answer"]) for r in rows)
    lines = ["# 自己整理的笔记 → SFT 问答对（2026-10-30）", "",
             f"来源：`xuetangx/docs`（学堂在线笔记+面试问答集）、`E:\\B站专栏 自己整理`。", "",
             f"抽出 **{len(rows)}** 条问答对，答案合计 **{tot_chars:,} 字**（≈{tot_chars/1.5/1e6:.2f}M token 粗估）。", "",
             "| 文件 | 条数 | 原文长度 | 类型 |", "|---|---|---|---|"]
    for src, n, ln, kind in per_file:
        lines.append(f"| `{src}` | {n} | {ln:,} | {kind} |")
    lines += ["", "## 抽样", ""]
    for r in rows[:6]:
        lines += [f"**问**：{r['prompt']}", "", f"**答**：{r['answer'][:220]}", ""]
    OUT_M.write_text("\n".join(lines), encoding="utf-8")

    kinds: dict[str, int] = {}
    for r in rows:
        kinds[r["_meta"]["kind"]] = kinds.get(r["_meta"]["kind"], 0) + 1
    print(f"{len(rows)} 条 → {OUT_J}")
    print(f"  类型分布 {kinds} · 答案合计 {tot_chars:,} 字")
    print(f"  统计/抽样 → {OUT_M}")
    for src, n, ln, kind in per_file[:12]:
        print(f"    {n:>4} 条  {kind:<4} {src[:70]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
