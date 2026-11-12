# -*- coding: utf-8 -*-
"""打包「清华大学 / 计算机系（贵系）」素材为 SFT（2026-11-12）

用户要求：模型必须"知道很多清华的内容，特别是计算机系的生活"。
素材：贵系.txt、贵系大一/大二 html、校招矩阵 html、培养方案 pdf、清华校园V2.md、
      数据结构期末笔记 md、以及 C:\\my_projects\\HTML 整个目录（127 html + 31 pdf + md/txt）。

产出两种训练样本：
  ① `tsinghua_qa`：按小标题切段 → prompt="关于清华计算机系（贵系），<标题>是什么情况？" answer=该段
  ② `tsinghua_doc`：长文按 800 字切块 → 续写式（前 1/3 当 prompt，后 2/3 当 answer）
输出：D:\\from-laptop\\_bundle_tsinghua.jsonl.gz
"""
import gzip
import io
import json
import os
import re

OUT = r"D:\from-laptop\_bundle_tsinghua.jsonl.gz"
MAXSEG = 800

FILES = [
    r"C:\_work\audit_dedup\内部控制\贵系.txt",
    r"C:\Users\夜神月GSK\Downloads\贵系大二.html",
    r"C:\Users\夜神月GSK\Downloads\贵系大一V2.html",
    r"C:\Users\夜神月GSK\Documents\HTML\校招\贵系校招矩阵.html",
    r"C:\Users\夜神月GSK\Documents\HTML\工具\贵系培养方案.pdf",
    r"C:\my_projects\Training-a-transformer-from-scratch\docs\素材-卡片与叙事\清华校园V2.md",
    r"C:\my_projects\Training-a-transformer-from-scratch\docs\Python C++\清华大学计算机系数据结构期末复习笔记.md",
    r"D:\My Works\内部控制\贵系.docx",
    r"C:\Users\夜神月GSK\Documents\HTML\校招\清华非全.pdf",
]
HTML_DIR = r"C:\my_projects\HTML"
TOPIC = "清华计算机系（贵系）"


def html_text(path):
    t = io.open(path, encoding="utf-8", errors="replace").read()
    t = re.sub(r"(?s)<(script|style).*?</\1>", "", t)
    t = re.sub(r"(?s)<[^>]+>", "\n", t)
    t = re.sub(r"&nbsp;?", " ", t)
    t = re.sub(r"&[a-z]+;", " ", t)
    return re.sub(r"\n{2,}", "\n", t)


def pdf_text(path):
    try:
        import fitz
        doc = fitz.open(path)
        return "\n".join(page.get_text() for page in doc)
    except Exception:
        return ""


def docx_text(path):
    try:
        import docx
        return "\n".join(p.text for p in docx.Document(path).paragraphs if p.text.strip())
    except Exception:
        return ""


def text_of(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".html", ".htm"):
        return html_text(path)
    if ext == ".pdf":
        return pdf_text(path)
    if ext == ".docx":
        return docx_text(path)
    return io.open(path, encoding="utf-8", errors="replace").read()


def segments(txt):
    """按 markdown/中文小标题切段，返回 [(标题, 正文)]。"""
    txt = re.sub(r"[ \t\u3000]{2,}", " ", txt).strip()
    parts = re.split(r"(?m)^\s*(#{1,4}\s*[^\n]+|[一二三四五六七八九十]+[、.．]\s*[^\n]{2,30})\s*$", txt)
    out = []
    #: parts: [前言, 标题1, 正文1, 标题2, 正文2, ...]
    if len(parts) >= 3:
        for i in range(1, len(parts) - 1, 2):
            head = parts[i].strip("# 　")
            body = parts[i + 1].strip()
            if len(body) >= 60:
                out.append((head[:40], body))
    if not out:
        for i in range(0, len(txt), MAXSEG):
            seg = txt[i:i + MAXSEG].strip()
            if len(seg) >= 60:
                out.append(("", seg))
    return out


def main():
    seen = set()
    rows = []

    def add(p, a, tag):
        p = re.sub(r"\s+", " ", p).strip()
        a = a.strip()
        if len(p) < 4 or len(a) < 30:
            return
        k = (p[:150], a[:150])
        if k in seen:
            return
        seen.add(k)
        rows.append({"prompt": p, "answer": a, "tag": tag})

    KW = re.compile(r"(清华|贵系|Tsinghua|THU|计算机系|姚班|无体育不清华)")
    def eat(path, label=""):
        if not os.path.isfile(path):
            return
        txt = text_of(path)
        if not txt.strip():
            return
        #: 只收和清华相关的文件；主题用文件名（去掉扩展名/编号）
        if not KW.search(txt[:3000]):
            return
        topic = os.path.splitext(os.path.basename(path))[0]
        topic = re.sub(r"[_\-—]+", " ", topic).strip()[:24] or TOPIC
        for head, body in segments(txt):
            if head:
                add(f"关于{topic}，{head}是什么情况？", body[:1200], "tsinghua_qa")
            else:
                half = max(60, len(body) // 2)
                add(f"介绍{topic}的具体情况：", body[:1200], "tsinghua_doc")

    for f in FILES:
        eat(f)
    if os.path.isdir(HTML_DIR):
        for root, _d, files in os.walk(HTML_DIR):
            for fn in files:
                if os.path.splitext(fn)[1].lower() in (".html", ".htm", ".pdf", ".md", ".txt"):
                    eat(os.path.join(root, fn))
    with gzip.open(OUT, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    import collections
    tags = collections.Counter(r["tag"] for r in rows)
    print(f"{len(rows):,} 条 → {OUT}（{os.path.getsize(OUT)/2**20:.2f} MB 压缩后）")
    print("tag:", dict(tags))
    for r in rows[:3]:
        print("  样例:", r["prompt"][:44], "→", r["answer"][:56])


if __name__ == "__main__":
    main()
