# -*- coding: utf-8 -*-
"""把本机「底色数据」统一打包成一个可上传的 JSONL（2026-11-12）

用户点名的底色：北京交通/区县、菜谱、清华笔记、以及 500M 那批小说续写 SFT。
这些数据都在本机，但盒子上没有；先在本机去重打包，再上传（上行只有 ~0.2 MB/s）。

来源与 tag：
  500M 变体 union（53 个文件，唯一 prompt 111,205）→ novel_persona
  sft-city-bj.json → city_bj
  sft-wikidata.json → wikidata_qa
  _k12_work/k12textbook/textbook.jsonl → k12_text
  _k12_work/remote_out/text/*.jsonl（语文/数学/…）→ k12_text
  招投标、工程、GB标准/*.md → biz_notes
  陈深的故事*.html/docx、穿越/兄弟/牛马/…docx → novel_cont
  红烧肉/菜肴 txt → kb_food
  清华大学大模型班笔记.docx、机器学习与分布式系统.docx → notes_tech
输出：D:\\from-laptop\\_local_sources_bundle.jsonl
"""
import collections
import glob
import io
import json
import os
import re

D = r"D:\corpus_local\小模型语料"
OUT = r"D:\from-laptop\_local_sources_bundle.jsonl"
MAX_CHUNK = 1200          #: 长文切块大小（字符）


def add(rows, prompt, answer, tag, seen):
    p = re.sub(r"\s+", " ", str(prompt)).strip()
    a = str(answer).strip()
    if len(p) < 4 or len(a) < 8:
        return
    key = (p[:200], a[:200])
    if key in seen:
        return
    seen.add(key)
    rows.append({"prompt": p, "answer": a, "tag": tag})


def docx_text(path):
    try:
        import docx
        d = docx.Document(path)
        return "\n".join(p.text for p in d.paragraphs if p.text.strip())
    except Exception:
        return ""


def html_text(path):
    txt = io.open(path, encoding="utf-8", errors="replace").read()
    txt = re.sub(r"(?s)<(script|style).*?</\1>", "", txt)
    txt = re.sub(r"(?s)<[^>]+>", "\n", txt)
    txt = re.sub(r"&nbsp;?", " ", txt)
    return re.sub(r"\n{2,}", "\n", txt)


def chunk_notes(rows, text, tag, seen, src_label):
    """长文切成「继续写这段」的续写样本 + 段落对。"""
    text = re.sub(r"[ \t\u3000]{2,}", " ", text).strip()
    if len(text) < 50:
        return
    for i in range(0, min(len(text), 400_000), MAX_CHUNK):
        seg = text[i:i + MAX_CHUNK]
        if len(seg) < 60:
            break
        half = len(seg) // 3
        add(rows, seg[:half], seg[half:], tag, seen)


def main():
    rows, seen = [], set()

    #: ① 500M 变体 union
    files = sorted(glob.glob(os.path.join(D, "out", "sft-qa5-*.json")))
    n0 = len(rows)
    for f in files:
        try:
            j = json.load(io.open(f, encoding="utf-8"))
        except Exception:
            continue
        rs = j.get("sft", j) if isinstance(j, dict) else j
        for r in rs:
            add(rows, r.get("prompt", ""), r.get("answer", ""), "novel_persona", seen)
    print(f"500M 变体（{len(files)} 文件）→ {len(rows)-n0:,} 条唯一")

    #: ② 结构化 QA
    for fn, tag in (("sft-city-bj.json", "city_bj"), ("sft-wikidata.json", "wikidata_qa")):
        p = os.path.join(D, fn)
        if os.path.isfile(p):
            j = json.load(io.open(p, encoding="utf-8"))
            rs = j.get("sft", j) if isinstance(j, dict) else j
            m = len(rows)
            for r in rs:
                add(rows, r.get("prompt", ""), r.get("answer", ""), tag, seen)
            print(f"{fn} → +{len(rows)-m:,}")

    #: ③ K12 教材/学科
    k12 = glob.glob(os.path.join(D, "_k12_work", "k12textbook", "*.jsonl")) + \
        glob.glob(os.path.join(D, "_k12_work", "remote_out", "text", "*.jsonl"))
    m = len(rows)
    for f in k12:
        for line in io.open(f, encoding="utf-8", errors="replace"):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            txt = d.get("text") or d.get("content") or ""
            book = d.get("book") or d.get("subject") or ""
            chunk_notes(rows, f"{book}\n{txt}", "k12_text", seen, os.path.basename(f))
    print(f"K12（{len(k12)} 文件）→ +{len(rows)-m:,}")

    #: ④ 招投标/工程/GB 标准笔记
    for p in glob.glob(os.path.join(D, "招投标、工程、GB标准", "*.md")):
        m = len(rows)
        chunk_notes(rows, io.open(p, encoding="utf-8", errors="replace").read(),
                    "biz_notes", seen, os.path.basename(p))
        print(f"{os.path.basename(p)} → +{len(rows)-m:,}")

    #: ⑤ 小说/陈深
    novels = [p for p in glob.glob(os.path.join(D, "*")) if os.path.isfile(p)
              and re.search(r"(陈深|穿越|兄弟|牛马|拉尼亚凯亚|平行宇宙|第四维|霸总|结婚与失去|从代码到人间|我是大模型转世)", os.path.basename(p))
              and os.path.splitext(p)[1].lower() in (".docx", ".html", ".doc", ".txt")]
    m = len(rows)
    for p in novels:
        ext = os.path.splitext(p)[1].lower()
        txt = docx_text(p) if ext == ".docx" else (html_text(p) if ext == ".html" else
                                                   io.open(p, encoding="utf-8", errors="replace").read())
        chunk_notes(rows, txt, "novel_cont", seen, os.path.basename(p))
    print(f"小说/人物（{len(novels)} 文件）→ +{len(rows)-m:,}")

    #: ⑥ 菜谱
    m = len(rows)
    for p in glob.glob(os.path.join(D, "*红烧肉*")) + glob.glob(os.path.join(D, "*菜肴*")):
        chunk_notes(rows, io.open(p, encoding="utf-8", errors="replace").read(),
                    "kb_food", seen, os.path.basename(p))
    print(f"菜谱 → +{len(rows)-m:,}")

    #: ⑦ 技术笔记 docx
    m = len(rows)
    for name in ("清华大学大模型班笔记.docx", "机器学习与分布式系统.docx",
                 "199管理类联考综合能力知识点系统梳理.docx"):
        p = os.path.join(D, name)
        if os.path.isfile(p):
            chunk_notes(rows, docx_text(p), "notes_tech", seen, name)
    print(f"技术笔记 → +{len(rows)-m:,}")

    with io.open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tags = collections.Counter(r["tag"] for r in rows)
    print(f"\n合计 {len(rows):,} 条 → {OUT}（{os.path.getsize(OUT)/2**20:.1f} MB）")
    print("tag 分布:", tags.most_common(12))


if __name__ == "__main__":
    main()
