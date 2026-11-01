# -*- coding: utf-8 -*-
"""从 `D:\\夜神月` 里抽故事正文（HTML / DOC），与已抽的 docx 合并成**完整正典**。

为什么要这一步：先前只用了 `D:\\My Works\\小模型语料\\*.docx`（222,297 字符），
漏掉了 `D:\\夜神月` 下的 `陈深的故事V6.html`(1.2 MB)、`陈深的故事第二部.html`(551 KB)、
`陈深的家.html`(335 KB) 与 `新语料 结婚与失去.doc` —— 而且那是**更新、更全**的版本
（V6 里李晓是陈深妻子、陈晨是师妹，正好能解释 `L6` 为什么答得对）。

HTML 抽取：去 `<script>/<style>`，块级标签转换行，实体反转义。
DOC 抽取：老式 .doc 是二进制，正文多为 UTF-16LE，这里按"连续 CJK/标点"切段做启发式提取，
再用"中文字符占比"过滤掉二进制噪声。

用法：python ops/_extract_story_all.py --out D:\\my_projects\\_stories
"""
from __future__ import annotations

import argparse
import hashlib
import html as htmlmod
import json
import pathlib
import re
import zipfile

NIGHT = pathlib.Path(r"D:\夜神月")
OLD = pathlib.Path(r"D:\My Works\小模型语料")
CJK = re.compile(r"[\u4e00-\u9fff]")
BLOCK = re.compile(r"</?(p|div|br|h[1-6]|li|tr|section|article)[^>]*>", re.I)


def html_text(path: pathlib.Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="replace")
    raw = re.sub(r"<script.*?</script>", " ", raw, flags=re.S | re.I)
    raw = re.sub(r"<style.*?</style>", " ", raw, flags=re.S | re.I)
    raw = BLOCK.sub("\n", raw)
    raw = re.sub(r"<[^>]+>", "", raw)
    raw = htmlmod.unescape(raw)
    raw = re.sub(r"[ \t\u00a0]+", " ", raw)
    return re.sub(r"\n{3,}", "\n\n", raw).strip()


def doc_text(path: pathlib.Path) -> str:
    data = path.read_bytes()
    best = ""
    for enc in ("utf-16-le", "gb18030", "utf-8"):
        try:
            s = data.decode(enc, errors="ignore")
        except LookupError:
            continue
        #: 只保留"中文占比高"的行，二进制噪声行会被过滤掉
        lines = []
        for ln in re.split(r"[\r\n\x00-\x08\x0b-\x1f]+", s):
            ln = ln.strip()
            if len(ln) < 6:
                continue
            cjk = len(CJK.findall(ln))
            if cjk / max(1, len(ln)) >= 0.4:
                lines.append(ln)
        cand = "\n".join(lines)
        if len(cand) > len(best):
            best = cand
    return best


def docx_text(path: pathlib.Path) -> str:
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf-8", "replace")
    xml = re.sub(r"</w:p>", "\n", xml)
    text = re.sub(r"<[^>]+>", "", xml)
    return htmlmod.unescape(text).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:\my_projects\_stories")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    seen: set[str] = set()

    def add(name: str, text: str, src: str) -> None:
        text = re.sub(r"\n{2,}", "\n", text).strip()
        if len(text) < 300:
            return
        h = hashlib.md5(text.encode("utf-8")).hexdigest()
        if h in seen:                       #: 同一篇的不同格式/版本去重（先到先得，夜神月在前）
            print(f"  · 重复跳过 {name}")
            return
        seen.add(h)
        rows.append({"file": f"{src}/{name}", "chars": len(text), "text": text})
        print(f"  {src}/{name:34s} {len(text):>8,} 字符")

    print("=== D:\\夜神月（正典，先收）===")
    for p in sorted(NIGHT.glob("*.html")):
        add(p.name, html_text(p), "夜神月")
    for p in sorted(NIGHT.glob("*.doc")):
        add(p.name, doc_text(p), "夜神月")
    for p in sorted(NIGHT.glob("*.docx")):
        if p.parent.name == "夜神月":
            try:
                add(p.name, docx_text(p), "夜神月")
            except (zipfile.BadZipFile, KeyError):
                print(f"  ✗ {p.name}")

    print("=== 小模型语料（补充旧版/未收录的）===")
    for p in sorted(OLD.glob("*.docx")):
        try:
            add(p.name, docx_text(p), "小模型语料")
        except (zipfile.BadZipFile, KeyError):
            print(f"  ✗ {p.name}")

    total = sum(r["chars"] for r in rows)
    (out / "story_raw_all.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"\n{len(rows)} 篇 · 合计 {total:,} 字符（≈{total/1.5/1000:.0f}k token）"
          f" → {out/'story_raw_all.json'}")
    for name in ("陈深的故事V6.html", "陈深的故事第二部.html"):
        for r in rows:
            if r["file"].endswith(name):
                print(f"\n--- {name} 开头 180 字 ---\n{r['text'][:180]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
