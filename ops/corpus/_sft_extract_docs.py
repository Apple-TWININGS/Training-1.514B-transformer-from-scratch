# -*- coding: utf-8 -*-
"""从公司制度/培训文档抽取 SFT 问答（机械抽取，不用 LLM，零幻觉）。

设计原则：
  · 只抽「第X条」这类**可定位条款**，问题和答案都来自原文，不做改写
  · **剥离金额**（考核/罚款/津贴/招标门槛）—— 已确立的数据规则
  · 扫描件（无文字层）单独标记，不硬凑
  · 输出 pair 格式（prompt/answer/tag）供人工抽检后再并入 SFT

用法：
  python _sft_extract_docs.py --src "E:\\OSS制度" --tag internal_v2
  python _sft_extract_docs.py --src "D:\\周报及培训\\培训" --tag train_v1
"""
import argparse
import json
import pathlib
import re
import sys

AMT = r"\d[\d,，．.]*(?:\.\d+)?\s*(?:—|-|~|至)?\s*\d*\s*(?:万元|元|块)"
PEN = re.compile(r"(考核|罚款|扣款|扣罚|处罚|惩处|连带考核)")
REW = re.compile(r"(津贴|奖励|补贴|奖金|激励)")
THR = re.compile(r"(合同估算价|招标控制价|预算|单项合同|万元以上|万元以下)")
#: 整句剥离：含这些词的句子直接删（保住制度语义主体，删掉具体金额句）
STRIP_SENT = re.compile(r"[^。；；\n]{0,60}(?:%s|%s|%s)[^。；；\n]{0,60}[。；；\n]"
                        % (PEN.pattern, REW.pattern, THR.pattern))
CLAUSE = re.compile(r"第\s*([一二三四五六七八九十百零〇0-9]{1,6})\s*条")
TITLE = re.compile(r"《([^》]{2,60})》")


def read_pdf(p: pathlib.Path):
    try:
        import fitz
    except Exception:
        return "", "no_pymupdf"
    try:
        d = fitz.open(p)
        parts = [pg.get_text("text") for pg in d]
        d.close()
        return "\n".join(parts), ""
    except Exception as e:
        return "", "pdf_err:%s" % type(e).__name__


def read_docx(p: pathlib.Path):
    try:
        import docx
        d = docx.Document(str(p))
        out = [x.text for x in d.paragraphs]
        for t in d.tables:
            for row in t.rows:
                out.append("\t".join(c.text for c in row.cells))
        return "\n".join(out), ""
    except Exception as e:
        return "", "docx_err:%s" % type(e).__name__


def read_pptx(p: pathlib.Path):
    try:
        import pptx
        pr = pptx.Presentation(str(p))
        out = []
        for s in pr.slides:
            for sh in s.shapes:
                if sh.has_text_frame:
                    out.append(sh.text_frame.text)
        return "\n".join(out), ""
    except Exception as e:
        return "", "pptx_err:%s" % type(e).__name__


def clean(t: str) -> str:
    t = t.replace("\u3000", " ").replace("\r", "\n")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--tag", default="internal_v2")
    ap.add_argument("--out", default="")
    ap.add_argument("--min-clause", type=int, default=40)
    ap.add_argument("--max-clause", type=int, default=1200)
    a = ap.parse_args()

    src = pathlib.Path(a.src)
    if not src.is_dir():
        sys.exit("源目录不存在：%s" % src)
    files = [p for p in src.rglob("*") if p.suffix.lower() in
             (".pdf", ".docx", ".pptx")]
    print("源 %s · 候选文件 %d" % (src, len(files)))

    recs, stats = [], {"files": 0, "scanned": 0, "err": 0, "clauses": 0,
                       "clauses_kept": 0, "amt_clauses": 0, "chars": 0}
    for i, p in enumerate(files):
        suf = p.suffix.lower()
        if suf == ".pdf":
            txt, err = read_pdf(p)
        elif suf == ".docx":
            txt, err = read_docx(p)
        else:
            txt, err = read_pptx(p)
        if err:
            stats["err"] += 1
            print("  !! %-52s %s" % (p.name[:52], err))
            continue
        txt = clean(txt)
        stats["files"] += 1
        stats["chars"] += len(txt)
        if len(txt) < 300:
            stats["scanned"] += 1
            print("  ~~ %-52s 文字层几乎为空（%d 字）" % (p.name[:52], len(txt)))
            continue

        #: 制度名：优先取文件名里的《》，否则用文件名
        m = TITLE.search(p.stem)
        book = m.group(1).strip() if m else p.stem.strip()[:40]
        book = re.sub(r"\s+", "", book)

        #: 按「第X条」切
        hits = list(CLAUSE.finditer(txt))
        if len(hits) < 2:
            continue
        for k, h in enumerate(hits):
            lo = h.start()
            hi = hits[k + 1].start() if k + 1 < len(hits) else len(txt)
            body = clean(txt[lo:hi])
            stats["clauses"] += 1
            if not (a.min_clause <= len(body) <= a.max_clause):
                continue
            has_amt = bool(STRIP_SENT.search(body))
            if has_amt:
                stats["amt_clauses"] += 1
                body = STRIP_SENT.sub("", body)
                body = clean(body)
                if len(body) < a.min_clause:
                    continue
            clause_no = h.group(1)
            recs.append({
                "prompt": "《%s》第%s条是怎么规定的？\n答：" % (book, clause_no),
                "answer": body,
                "tag": a.tag,
                "src_file": p.name,
            })
            stats["clauses_kept"] += 1
        if (i + 1) % 20 == 0:
            print("  已处理 %d/%d · 条款 %d" % (i + 1, len(files), stats["clauses_kept"]),
                  flush=True)

    out = pathlib.Path(a.out or ("D:/_work/sft_%s.jsonl" % a.tag))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n=== 汇总 ===")
    for k, v in stats.items():
        print("  %-14s %d" % (k, v))
    print("  产出问答      %d" % len(recs))
    print("  输出          %s" % out)
    print("\n=== 抽样 6 条 ===")
    for r in recs[:6]:
        print("-" * 70)
        print("  P:", r["prompt"].replace("\n", " ")[:110])
        print("  A:", r["answer"].replace("\n", " ")[:170])
        print("  tag=%s  src=%s" % (r["tag"], r["src_file"][:40]))


if __name__ == "__main__":
    main()
