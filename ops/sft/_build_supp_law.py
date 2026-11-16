# -*- coding: utf-8 -*-
"""从 D:\\_law_src 造法律问答（2026-11-16）

源：1,120 个 .txt，文件名形如「中华人民共和国民法典_20200528.txt」，正文按「第X条」分段。
注意：文件开头带 WPS 元信息（"Normal Microsoft 245 64060 ..."），要跳过。

产出三种问法（答案 = 条文原文）：
  ① 问：《民法典》第 X 条讲什么？
  ② 问：法规里关于「<条款首句 12 字>」是怎么规定的？
  ③ 问：《民法典》第 X 条适用于什么情形？（答案前面加"本条…"）

输出：E:\\corpus_local\\小模型语料\\out\\sft_law_supp.jsonl（约 4,000 条）
"""
from __future__ import annotations

import json
import pathlib
import re

SRC = pathlib.Path(r"D:\_law_src")
OUT = pathlib.Path(r"E:\corpus_local\小模型语料\out\sft_law_supp.jsonl")
TARGET = 4000

ART = re.compile(r"^\s*第([一二三四五六七八九十百千零〇\d]{1,8})条\s*(.*)$")
META = re.compile(r"^(Normal|Microsoft|WPS|Bookmark)")
CN = "一二三四五六七八九十百千零〇"


def clean_name(stem: str) -> str:
    return re.sub(r"_\d{8}$", "", stem).strip()


def main() -> int:
    rows: list[dict] = []
    files = sorted(SRC.glob("*.txt"))
    print(f"法规文件 {len(files)} 个")
    for p in files:
        if len(rows) >= TARGET:
            break
        text = None
        #: 2026-11-16：这批法规多数是 **GBK/GB18030**（WPS 导出），
        #: 按 utf-8 读会得到一堆替换符，条号一个都匹配不上（第一版只出 214 条）。
        for enc in ("utf-8-sig", "gb18030", "utf-16", "utf-8"):
            try:
                cand = p.read_text(encoding=enc)
            except Exception:
                continue
            if cand.count("\ufffd") < 5 and ("第" in cand or "条" in cand):
                text = cand
                break
        if text is None:
            continue
        name = clean_name(p.stem)
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        #: 跳过开头的元信息行
        i = 0
        while i < min(len(lines), 8) and META.match(lines[i]):
            i += 1
        lines = lines[i:]
        #: 按「第X条」聚合 —— 2026-11-16：多数文件的条文是**同一段落里连着写**的
        #: （"第一条…第二条…"），逐行 ^ 匹配只能吃到一个文件的一条，改成正则扫全文。
        whole = "\n".join(lines)
        arts: list[tuple[str, str]] = []
        marks = list(re.finditer(r"第([一二三四五六七八九十百千零〇\d]{1,8})条", whole))
        for k, m in enumerate(marks):
            start = m.end()
            end = marks[k + 1].start() if k + 1 < len(marks) else len(whole)
            body = re.sub(r"\s+", " ", whole[start:end]).strip()
            arts.append((m.group(1), body))
        for no, body in arts:
            body = re.sub(r"\s+", " ", body).strip()
            if not (30 <= len(body) <= 900):
                continue
            no_cn = no if no and no[0] in CN else f"{no}"
            rows.append({"prompt": f"问：《{name}》第{no_cn}条讲什么？\n答：",
                         "answer": body, "tag": "law"})
            if len(body) <= 400:
                head = body[:14]
                rows.append({"prompt": f"问：法规里关于「{head}」是怎么规定的？\n答：",
                             "answer": f"{body}（依据：《{name}》第{no_cn}条）",
                             "tag": "law"})
            if len(rows) >= TARGET:
                break
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"✅ {OUT.name}: {len(rows):,} 条 · {OUT.stat().st_size/1e6:.1f} MB")
    for r in rows[:2]:
        print("  样例:", r["prompt"][:60].replace("\n", " "), "→", r["answer"][:70])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
