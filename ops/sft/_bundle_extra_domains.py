# -*- coding: utf-8 -*-
"""打包「专业版/通用版新增领域」的本地素材（2026-11-12）

素材（都是没进过 SFT 的）：
  D:\\corpus_local\\小模型语料\\CPA\\CPA复习笔记-1.md / -2.md      → tag cpa
  D:\\corpus_local\\小模型语料\\199管理类联考综合能力知识点系统梳理.docx → tag management（MBA/管综）
  D:\\B站专栏 自己整理\\天文学与天体物理.md                        → tag astronomy
  D:\\B站专栏 自己整理\\量化投资.md                                → tag quant
做法：按 markdown 小标题切段 → (prompt=关于《文件》的<标题>，answer=正文 300–900 字)
输出：D:\\from-laptop\\_bundle_extra.jsonl.gz
"""
import gzip
import io
import json
import os
import re

SRC = [
    (r"D:\corpus_local\小模型语料\CPA\CPA复习笔记-1.md", "cpa"),
    (r"D:\corpus_local\小模型语料\CPA\CPA复习笔记-2.md", "cpa"),
    (r"D:\corpus_local\小模型语料\199管理类联考综合能力知识点系统梳理.docx", "management"),
    (r"D:\B站专栏 自己整理\天文学与天体物理.md", "astronomy"),
    (r"D:\B站专栏 自己整理\量化投资.md", "quant"),
]
OUT = r"D:\from-laptop\_bundle_extra.jsonl.gz"
MAXLEN = 900


def docx_text(path):
    import docx
    return "\n".join(p.text for p in docx.Document(path).paragraphs if p.text.strip())


def load(path):
    if path.lower().endswith(".docx"):
        return docx_text(path)
    return io.open(path, encoding="utf-8", errors="replace").read()


def segments(txt):
    txt = re.sub(r"[ \t\u3000]{2,}", " ", txt)
    parts = re.split(r"(?m)^\s*(#{1,4}\s*[^\n]+|第[一二三四五六七八九十百]+[章节][^\n]{0,30})\s*$", txt)
    out = []
    if len(parts) >= 3:
        for i in range(1, len(parts) - 1, 2):
            head = re.sub(r"^#+\s*", "", parts[i]).strip()
            body = parts[i + 1].strip()
            for j in range(0, len(body), MAXLEN):
                seg = body[j:j + MAXLEN].strip()
                if len(seg) >= 80:
                    out.append((head[:36], seg))
    else:
        for i in range(0, len(txt), MAXLEN):
            seg = txt[i:i + MAXLEN].strip()
            if len(seg) >= 80:
                out.append(("", seg))
    return out


def main():
    rows, seen = [], set()
    per = {}
    for path, tag in SRC:
        if not os.path.isfile(path):
            print(f"⚠️ 缺 {path}")
            continue
        title = os.path.splitext(os.path.basename(path))[0]
        txt = load(path)
        n0 = len(rows)
        for head, body in segments(txt):
            q = f"关于《{title}》的「{head}」，要点是什么？" if head else f"《{title}》里的这段内容讲了什么？"
            k = (q[:80], body[:80])
            if k in seen:
                continue
            seen.add(k)
            rows.append({"prompt": q, "answer": body, "tag": tag})
        per[title] = len(rows) - n0
        print(f"  {title}: +{len(rows)-n0}")
    with gzip.open(OUT, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"合计 {len(rows):,} 条 → {OUT}（{os.path.getsize(OUT)/2**20:.2f} MB）")


if __name__ == "__main__":
    main()
