# -*- coding: utf-8 -*-
"""把 `D:\\My Works\\小模型语料\\*.docx` 里的故事正文抽成纯文本，并量出字数/份量。

为什么要单独这一步：这是**陈深 / 夜神月 那一系列故事的原始稿**（docx），
而不在 `corpus-65k` 的通用语料里，也不在 SFT 大文件的正文深处 —— 它在人自己的稿子里。
所以要"多看几遍"，必须先把 docx 抽成文本、切成样本、再在配比里显式加权。

docx 本质是 zip：正文在 `word/document.xml`。这里不引第三方库，直接解 zip + 拆 `<w:p>` 段落。

用法：
    python ops/_extract_story_docx.py --src "D:\\My Works\\小模型语料" --out "D:\\my_projects\\_stories"
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import zipfile

#: 只收故事类（其余如"管综199写作模板""机器学习笔记"不是故事）
STORY_HINT = ("陈深", "陈远", "夜神", "平行宇宙", "异步收敛", "拉尼亚凯亚", "穿越", "牛马",
              "兄弟", "霸总", "第四维", "结局", "结婚与失去", "故事")


def docx_text(path: pathlib.Path) -> str:
    with zipfile.ZipFile(path) as z:
        try:
            xml = z.read("word/document.xml").decode("utf-8", "replace")
        except KeyError:
            return ""
    xml = re.sub(r"<w:tab[^>]*/>", "\t", xml)
    xml = re.sub(r"</w:p>", "\n", xml)
    text = re.sub(r"<[^>]+>", "", xml)
    text = (text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
                .replace("&quot;", '"').replace("&apos;", "'"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"D:\My Works\小模型语料")
    ap.add_argument("--out", default=r"D:\my_projects\_stories")
    a = ap.parse_args()
    src, out = pathlib.Path(a.src), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows, total = [], 0
    for p in sorted(src.glob("*.docx")):
        if not any(h in p.stem for h in STORY_HINT):
            continue
        try:
            text = docx_text(p)
        except (zipfile.BadZipFile, OSError) as exc:
            print(f"  ✗ {p.name}: {type(exc).__name__}")
            continue
        if len(text) < 200:
            continue
        rows.append({"file": p.name, "chars": len(text), "text": text})
        total += len(text)
        print(f"  {p.name:34s} {len(text):>7,} 字符")

    (out / "story_raw.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"\n{len(rows)} 个故事文件 · 合计 {total:,} 字符 → {out/'story_raw.json'}")
    print(f"  按中文 ~1.5 字符/token 估：约 {total/1.5/1000:.0f}k token")
    for name in ("陈深的故事.docx", "陈深：从代码到人间.docx"):
        for r in rows:
            if r["file"] == name:
                print(f"\n--- {name} 开头 200 字 ---\n{r['text'][:200]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
