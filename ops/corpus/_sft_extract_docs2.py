# -*- coding: utf-8 -*-
"""从公司制度抽取 SFT 问答 v2（适配 OSS 制度的十进制编号格式）。

v1 的教训：制度用的是 `1.0 / 4.0 / 5.1.1` 十进制章节号，**不是「第X条」**，
所以 v1 在 106 份文件里只抽出 209 条。

v2 做法：
  · 先剥页眉页脚（页/文件编号/版次/公司名等重复行）
  · 识别 3 级编号：`N.0 标题` / `N.M 标题` / `N.M.K 正文`
  · **按二级章节聚合**成一条问答：题目 = 「《制度》里「章节标题」是怎么规定的？」，
    答案 = 该章节下所有叶子条款拼接（更接近真实提问方式）
  · 剥离金额（考核/罚款/津贴/招标门槛）——已确立的数据规则
  · 扫描件（无文字层）只记数，不硬凑

用法：
  python _sft_extract_docs2.py --src "E:\\OSS制度" --tag internal_v3
"""
import argparse
import json
import pathlib
import re
import sys
from collections import Counter

AMT = r"\d[\d,，．.]*(?:\.\d+)?\s*(?:—|-|~|至)?\s*\d*\s*(?:万元|元|块)"
PEN = re.compile(r"(考核|罚款|扣款|扣罚|处罚|惩处|连带考核)")
REW = re.compile(r"(津贴|奖励|补贴|奖金|激励)")
THR = re.compile(r"(合同估算价|招标控制价|预算|单项合同|万元以上|万元以下)")
STRIP_SENT = re.compile(r"[^。；\n]{0,60}(?:%s|%s|%s)[^。；\n]{0,60}[。；\n]"
                        % (PEN.pattern, REW.pattern, THR.pattern))

#: 页眉页脚 / 表头块
JUNK = [re.compile(p) for p in (
    r"^第\s*\d+\s*页\s*共\s*\d+\s*页$",
    r"^PT\.?\s*OBSIDIAN\s*STAINLESS(\s*STEEL)?$",
    r"^文件编号[:：]?$", r"^版\s*次[:：]?$", r"^文件名称[:：]?$",
    r"^发布日期[:：]?$", r"^文件分类[:：]?$", r"^页\s*数[:：]?$",
    r"^管理规定体系$", r"^Q/OSS[-A-Z0-9-]+$", r"^[A-Z]/\d+$",
    r"^\s*\d{4}\s*年\s*\d{1,2}\s*月\s*$", r"^共\s*\d+\s*页$",
)]
#: N.0 标题 / N.M 标题 / N.M.K 正文
H1 = re.compile(r"^(\d+)\.0\s*[、.．:：]?\s*(\S.{0,30}?)\s*$")
H2 = re.compile(r"^(\d+\.\d+)\s*[、.．:：]?\s*(\S.{0,30}?)\s*$")
LEAF = re.compile(r"^(\d+\.\d+\.\d+)\s*[、.．:：]?\s*(.*)$")
TITLE = re.compile(r"《([^》]{2,60})》")


def read_pdf(p):
    try:
        import fitz
        d = fitz.open(p)
        t = "\n".join(pg.get_text("text") for pg in d)
        d.close()
        return t, ""
    except Exception as e:
        return "", "pdf_err:%s" % type(e).__name__


def read_docx(p):
    try:
        import docx
        d = docx.Document(str(p))
        out = [x.text for x in d.paragraphs]
        for tb in d.tables:
            for row in tb.rows:
                out.append("\t".join(c.text for c in row.cells))
        return "\n".join(out), ""
    except Exception as e:
        return "", "docx_err:%s" % type(e).__name__


def read_pptx(p):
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


def clean(t):
    t = t.replace("\u3000", " ").replace("\r", "\n")
    t = re.sub(r"[ \t]+", " ", t)
    lines = [ln.strip() for ln in t.split("\n")]
    lines = [ln for ln in lines if ln and not any(j.match(ln) for j in JUNK)]
    #: 把被 PDF 折行打断的句子接回去（上一行不以句读结尾且下一行不是编号行）
    merged = []
    for ln in lines:
        if merged and not re.search(r"[。；：！？\)）】”\"']$", merged[-1]) \
                and not re.match(r"^\d+(\.\d+)*\s", ln) \
                and not re.match(r"^[（(一二三四五六七八九十]", ln) \
                and len(merged[-1]) > 6:
            merged[-1] += ln
        else:
            merged.append(ln)
    return merged


def parse_sections(lines):
    """返回 [(top_title, h2_no, h2_title, [leaf_text,...])]"""
    out = []
    cur_top = ""
    cur = None          # (no, title, [texts])
    def flush():
        nonlocal cur
        if cur and cur[2]:
            out.append((cur_top, cur[0], cur[1], cur[2]))
        cur = None
    loose = []
    for ln in lines:
        m1 = H1.match(ln)
        if m1:
            flush()
            cur_top = m1.group(2).strip()
            loose = []
            continue
        m2 = H2.match(ln)
        if m2:
            flush()
            cur = (m2.group(1), m2.group(2).strip(), [])
            continue
        ml = LEAF.match(ln)
        if ml and cur is not None:
            body = ml.group(2).strip()
            if body:
                cur[2].append(body)
            continue
        if cur is not None:
            cur[2].append(ln)
        else:
            loose.append(ln)
    flush()
    if not out and loose:
        out.append(("", "", "", loose))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--tag", default="internal_v3")
    ap.add_argument("--out", default="")
    ap.add_argument("--min-answer", type=int, default=80)
    ap.add_argument("--max-answer", type=int, default=1500)
    a = ap.parse_args()

    src = pathlib.Path(a.src)
    if not src.is_dir():
        sys.exit("源目录不存在：%s" % src)
    files = [p for p in src.rglob("*") if p.suffix.lower() in (".pdf", ".docx", ".pptx")]
    print("源 %s · 候选 %d" % (src, len(files)), flush=True)

    recs = []
    st = Counter()
    per_doc = Counter()
    for i, p in enumerate(files):
        suf = p.suffix.lower()
        txt, err = (read_pdf(p) if suf == ".pdf" else
                    read_docx(p) if suf == ".docx" else read_pptx(p))
        if err:
            st["err"] += 1
            continue
        lines = clean(txt)
        st["chars"] += sum(len(x) for x in lines)
        if sum(len(x) for x in lines) < 300:
            st["scanned"] += 1
            continue
        m = TITLE.search(p.stem)
        book = re.sub(r"\s+", "", m.group(1)) if m else re.sub(r"\s+", "", p.stem)[:40]
        secs = parse_sections(lines)
        if not secs:
            st["no_section"] += 1
            continue
        st["docs"] += 1
        n_this = 0
        for top, no, h2, texts in secs:
            ans = "".join(texts).strip()
            if not ans:
                continue
            st["sections"] += 1
            if STRIP_SENT.search(ans):
                st["amt_sections"] += 1
                ans = "".join([s for s in re.split(r"[。；\n]", ans)
                               if not (PEN.search(s) or REW.search(s) or THR.search(s))])
            ans = re.sub(r"\s+", "", ans)
            if not (a.min_answer <= len(ans) <= a.max_answer):
                continue
            topic = h2 or top or book
            recs.append({
                "prompt": "《%s》里关于「%s」是怎么规定的？\n答：" % (book, topic),
                "answer": ans,
                "tag": a.tag,
                "src_file": p.name,
                "clause": no or "",
            })
            n_this += 1
        per_doc[book] += n_this
        if (i + 1) % 20 == 0:
            print("  %d/%d · 已产出 %d 条" % (i + 1, len(files), len(recs)), flush=True)

    out = pathlib.Path(a.out or ("D:/_work/sft_%s.jsonl" % a.tag))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n=== 汇总 ===")
    for k in ("docs", "scanned", "err", "no_section", "sections", "amt_sections", "chars"):
        print("  %-14s %d" % (k, st[k]))
    print("  %-14s %d" % ("产出问答", len(recs)))
    print("  %-14s %s" % ("输出", out))
    print("\n单文档产出最高 5 份：", per_doc.most_common(5))
    print("产出为 0 的文档 %d 份" % sum(1 for v in per_doc.values() if v == 0))


if __name__ == "__main__":
    main()
