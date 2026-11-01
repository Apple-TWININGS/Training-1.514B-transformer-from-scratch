#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从三个大源抽「知识型 SFT」+ 把 B 站专栏 7 篇笔记转成问答。

用户口径（2026-10-31）
---------------------
「B站专栏 都转 + 百科问答数据集抽好点的 1-2万条（会太多吗？）医疗的 心理学的 各抽1-2000条 转 SFT」

关于「会太多吗」
---------------
百科抽 1.5 万条、答案中位约 120 字 ⇒ 约 **180 万字 ≈ 120 万 token**。
相对 500M 模型的 SFT 总量（5M token 量级）占 ~20%，作为「知识轮」的第一阶段刚好，
再多就会盖住人设和对话能力。所以这里**默认 15000**，可以用 `--baike 20000` 调。

质量闸（四个源共用）
------------------
* 答案长度 20–400 字（太短没信息、太长小模型学不完）；
* 必须含中文；不能是 URL/HTML/纯符号；
* 题面去重（同一 title 只留第一条）；
* 医疗额外要求：output 里不能出现英文药名比例过高（避免术语堆砌）。

产物（docs/sft/buckets/）
------------------------
    sft_kb_baike.jsonl   百科问答（默认 15,000）
    sft_kb_med.jsonl     医疗问答（默认 1,500）
    sft_kb_psy.jsonl     心理问答（默认 1,500）
    sft_notes_bili.jsonl B 站专栏 7 篇 → 分段问答
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

SRC = pathlib.Path(r"E:\BaiduNetdiskDownload\_SFT_20261027")
BILI = pathlib.Path(r"E:\B站专栏 自己整理")
OUT = pathlib.Path("docs/sft/buckets")

BAD = re.compile(r"https?://|<[a-zA-Z/][^>]*>|&[a-z]{2,6};")
CJK = re.compile(r"[\u4e00-\u9fff]")


def ok_answer(a: str, lo: int = 20, hi: int = 400) -> bool:
    a = a.strip()
    if not (lo <= len(a) <= hi):
        return False
    if BAD.search(a):
        return False
    if not CJK.search(a):
        return False
    # 中文占比过低（含英文术语堆砌）不要
    return len(CJK.findall(a)) / max(len(a), 1) >= 0.45


def ok_question(q: str) -> bool:
    q = q.strip()
    return 4 <= len(q) <= 120 and not BAD.search(q)


def write_rows(path: pathlib.Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def take_baike(want: int) -> list[dict]:
    """百科问答：JSONL，流式读，按 title 去重，边读边抽样（不攒全量）。"""
    src = SRC / "百科问答-150万" / "百科类问答json版" / "baike_qa_train.json"
    rows, seen = [], set()
    n = 0
    with open(src, encoding="utf-8", errors="replace") as f:
        for line in f:
            n += 1
            if len(rows) >= want:
                break
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            title = (d.get("title") or "").strip()
            desc = (d.get("desc") or "").strip()
            ans = (d.get("answer") or "").strip()
            if not title or not ok_question(title):
                continue
            if title in seen:
                continue
            if not ok_answer(ans):
                continue
            seen.add(title)
            q = title + ("\n" + desc[:200] if desc and len(desc) > 10 else "")
            rows.append({"prompt": "问：" + q + "\n答：", "answer": ans,
                         "tag": "kb_baike", "source": d.get("category") or "baike"})
            if n % 200_000 == 0:
                print(f"    百科已读 {n:,} 行 · 已收 {len(rows):,}", flush=True)
    print(f"  百科：读 {n:,} 行 → 收 {len(rows):,} 条")
    return rows


def take_med(want: int) -> list[dict]:
    """医疗：`alpaca_zh_demo.json` 是 2 GB 的 JSON 数组，整读（内存够）。"""
    src = SRC / "医疗问答数据集一共135万条" / "数据集" / "alpaca_zh_demo.json"
    print(f"  医疗：读 {src.stat().st_size / 1e9:.2f} GB ...", flush=True)
    data = json.loads(src.read_text(encoding="utf-8", errors="replace"))
    rows, seen = [], set()
    step = max(1, len(data) // max(want * 3, 1))
    for i in range(0, len(data), step):
        if len(rows) >= want:
            break
        d = data[i]
        q = (d.get("instruction") or "") + ((" " + d.get("input")) if d.get("input") else "")
        a = (d.get("output") or "").strip()
        q = q.strip()
        if not q or not ok_question(q) or not ok_answer(a, 30, 500):
            continue
        key = q[:40]
        if key in seen:
            continue
        seen.add(key)
        rows.append({"prompt": "问：" + q + "\n答：", "answer": a, "tag": "kb_med",
                     "source": "alpaca_zh_demo"})
    print(f"  医疗：{len(data):,} 条里抽 {len(rows):,}")
    return rows


def take_psy(want: int) -> list[dict]:
    """心理：xlsx 两列（提问/回答）。"""
    import openpyxl  # noqa: PLC0415

    src = SRC / "心理问答数据集.xlsx"
    wb = openpyxl.load_workbook(src, read_only=True)
    ws = wb[wb.sheetnames[0]]
    rows, seen = [], set()
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i == 0:
            continue
        if len(rows) >= want:
            break
        q = str(row[0] or "").strip()
        a = str(row[1] or "").strip()
        if not q or not ok_question(q) or not ok_answer(a, 30, 500):
            continue
        key = q[:40]
        if key in seen:
            continue
        seen.add(key)
        rows.append({"prompt": "问：" + q + "\n答：", "answer": a, "tag": "kb_psy",
                     "source": "心理问答数据集.xlsx"})
    print(f"  心理：抽 {len(rows):,}")
    return rows


def take_bili() -> list[dict]:
    """B 站专栏 7 篇 md：按 `## 标题` 切段，每段变成一个「讲讲「X」」问答。"""
    rows = []
    for p in sorted(BILI.glob("*.md")):
        text = p.read_text(encoding="utf-8", errors="replace")
        parts = re.split(r"^#{1,4}\s*(.+)$", text, flags=re.M)
        if len(parts) < 3:
            segs = [(p.stem, text)]
        else:
            segs = [(parts[i].strip(), parts[i + 1]) for i in range(1, len(parts) - 1, 2)]
        for title, body in segs:
            body = re.sub(r"```.*?```", "", body, flags=re.S)
            body = re.sub(r"[*_`>#]", "", body)
            body = re.sub(r"\n{2,}", "\n", body).strip()
            if len(body) < 120:
                continue
            rows.append({"prompt": f"讲讲「{title}」\n答：",
                         "answer": body[:1200], "tag": "notes_bili", "source": p.name})
    print(f"  B站专栏：{len(rows)} 段")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baike", type=int, default=15000)
    ap.add_argument("--med", type=int, default=1500)
    ap.add_argument("--psy", type=int, default=1500)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    for name, fn, want in (("sft_kb_baike.jsonl", take_baike, args.baike),
                           ("sft_kb_med.jsonl", take_med, args.med),
                           ("sft_kb_psy.jsonl", take_psy, args.psy)):
        rows = fn(want)
        write_rows(OUT / name, rows)
        L = sorted(len(r["answer"]) for r in rows)
        if L:
            print(f"  → {name}: {len(rows):,} 条 · 答案中位 {L[len(L)//2]} 字")
    rows = take_bili()
    write_rows(OUT / "sft_notes_bili.jsonl", rows)
    print(f"  → sft_notes_bili.jsonl: {len(rows)} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
