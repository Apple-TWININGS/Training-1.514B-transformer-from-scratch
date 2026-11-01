# -*- coding: utf-8 -*-
"""把**网页游戏版**故事（`陈深的故事V6.html` / `第二部` / `陈深的家`）的正文从 JS 里抠出来。

为什么不能只去标签：这三份是交互式网页，正文全在 `<script>` 的字符串里
（V6 一份 115 万字符的 HTML 里汉字段就 4.4 万），去标签后只剩 UI 标签（"信任/好感/空格继续"）。
所以这里改用"从代码里捞中文"：

    1. 反转义 `\\n` `\\t` `\\uXXXX`；
    2. 去掉 HTML 标签，但**保留 script 内容**；
    3. 按 JS/CSS 词法字符切段（引号、括号、分号、ASCII 标识符等）；
    4. 只留"长度 ≥8 且汉字占比 ≥0.5"的段，去重后按原顺序拼接。

产物仍是**片段**而非整段散文（游戏按行/按选项切过），但足够做续写样本；
正式统计与合并见 `ops/_extract_story_all.py`。

用法：python ops/_extract_story_js.py --out D:\\my_projects\\_stories\\story_js.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

CJK = re.compile(r"[\u4e00-\u9fff]")
SPLIT = re.compile(r"[A-Za-z0-9_$'\"`\\{}\[\]()<>;=+|&*/%!?:,.#@~^\-\s]+")


def js_unescape(s: str) -> str:
    def u(m: re.Match) -> str:
        try:
            return chr(int(m.group(1), 16))
        except ValueError:
            return " "

    s = re.sub(r"\\u([0-9a-fA-F]{4})", u, s)
    return s.replace("\\n", "\n").replace("\\t", " ").replace('\\"', '"')


def extract(path: pathlib.Path, min_len: int = 8, min_ratio: float = 0.5) -> str:
    raw = path.read_text(encoding="utf-8", errors="replace")
    raw = js_unescape(raw)
    raw = re.sub(r"<[^>]{0,400}>", "\n", raw)          #: 标签/属性去掉，script 正文留下
    parts, seen = [], set()
    for seg in SPLIT.split(raw):
        seg = seg.strip(" ，。、；：!?…—-·")
        if len(seg) < min_len:
            continue
        if len(CJK.findall(seg)) / max(1, len(seg)) < min_ratio:
            continue
        if seg in seen:
            continue
        seen.add(seg)
        parts.append(seg)
    return "\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"D:\夜神月")
    ap.add_argument("--out", default=r"D:\my_projects\_stories\story_js.json")
    a = ap.parse_args()
    src, out = pathlib.Path(a.src), pathlib.Path(a.out)
    rows = []
    for p in sorted(src.glob("*.html")):
        text = extract(p)
        if len(text) < 500:
            print(f"  · {p.name}：只抽出 {len(text)} 字，跳过")
            continue
        rows.append({"file": p.name, "chars": len(text), "text": text})
        print(f"  {p.name:26s} 抽出 {len(text):>8,} 字符")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    total = sum(r["chars"] for r in rows)
    print(f"\n{len(rows)} 份 · 合计 {total:,} 字符 → {out}")
    if rows:
        print("\n--- 抽样（V6 前 300 字）---")
        print(rows[0]["text"][:300])
        #: 关键事实有没有抽到
        blob = "\n".join(r["text"] for r in rows)
        for k in ("师妹", "妻子", "李晓", "陈晨", "陈臣", "姚班"):
            print(f"  {k}: {blob.count(k)} 次")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
