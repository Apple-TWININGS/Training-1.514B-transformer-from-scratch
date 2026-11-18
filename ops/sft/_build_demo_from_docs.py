# -*- coding: utf-8 -*-
"""从 OSS 制度原文生成演示 SFT 数据（2026-11-18）

输入：`D:\\My Works\\OSS制度`（105 份 PDF/docx，7 个门类）
做法：
  1. 用 pymupdf(fitz) / python-docx 抽全文；
  2. 按「第X条」切块；没有条款编号的按段落切，并用文件名当主题；
  3. 用关键词给条款打分（招标/采购/审批/合同/结算/验收/内审/风控/三重一大/供应商…），
     取分高的 N 条做问答；
  4. Q 用「《制度名》对<主题词>怎么规定的？」这类**自然问法**，A 直接给条款原文
     （原文即权威口径，不改写、不编造）。

输出：
  · `<out>.jsonl`  训练用 {"tag","prompt","answer"}
  · `<out>.preview.md` 抽样给人工核对（前 30 条 + 统计）

用法：
  python ops/sft/_build_demo_from_docs.py --src "D:\\My Works\\OSS制度" \
      --out D:\\from-laptop\\demo_knowledge.jsonl --n 200
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re

CN = re.compile(r"[\u4e00-\u9fff]")

#: 关键词 → 权重（用户点名的主题优先）
KEYWORDS = {
    "招标": 5, "投标": 5, "评标": 5, "采购": 5, "供应商": 4, "比价": 4, "询价": 3,
    "合同": 4, "结算": 4, "预算": 3, "验收": 4, "付款": 3, "审批": 4, "授权": 4,
    "内审": 5, "审计": 4, "风控": 5, "风险": 3, "三重一大": 6, "印章": 3,
    "物资": 3, "库存": 3, "甲供": 4, "领用": 3, "盘点": 3,
    "安全": 2, "环保": 2, "事故": 2, "隐患": 2,
    "质量": 2, "客诉": 3, "变更": 3, "工艺": 2,
    "项目": 3, "工程": 4, "进度": 2, "监理": 3, "图纸": 2,
    "干部": 3, "考核": 2, "培训": 2, "考勤": 2, "出差": 2, "接待": 3,
}

#: 门类权重（采购招标/工程/风控 优先）
DIRW = {
    "采购招标、工程建设、项目管理": 3.0,
    "风控、营运、物资及物流": 2.5,
    "生产与质量": 1.5,
    "公关、企业管理、人力、行政": 1.4,
    "财务管理": 1.2,
    "设备管理": 1.0,
    "安全环保": 1.0,
    #: 2026-11-18：`D:\_oss_rules_txt` 是制度与培训的**纯文本**（风控文化、招标制度、
    #: 采购制度、廉洁培训、制度治企 PPT），演示最需要这些，给最高权重
    "_oss_rules_txt": 4.0,
}


def extract_text(p: pathlib.Path) -> str:
    if p.suffix.lower() == ".pdf":
        import fitz  # noqa: PLC0415
        with fitz.open(p) as d:
            return "".join(pg.get_text() for pg in d)
    if p.suffix.lower() == ".txt":
        for enc in ("utf-8", "utf-8-sig", "gb18030"):
            try:
                return p.read_text(encoding=enc)
            except UnicodeDecodeError:
                continue
        return ""
    if p.suffix.lower() == ".docx":
        import docx  # noqa: PLC0415
        d = docx.Document(str(p))
        parts = [para.text for para in d.paragraphs]
        for t in d.tables:
            for row in t.rows:
                parts.append(" ".join(c.text for c in row.cells))
        return "\n".join(parts)
    return ""


def clean(t: str) -> str:
    t = t.replace("\u3000", " ").replace("\xa0", " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{2,}", "\n", t)
    return t.strip()


def split_articles(text: str) -> list[tuple[str, str]]:
    """按「第X条」切；返回 [(条号, 正文)]。"""
    text = clean(text)
    pat = re.compile(r"(第[一二三四五六七八九十百零〇\d]{1,6}条)")
    parts = pat.split(text)
    out = []
    if len(parts) >= 3:
        # parts: [前言, 条1, 正文1, 条2, 正文2, ...]
        for i in range(1, len(parts) - 1, 2):
            head, body = parts[i], parts[i + 1]
            body = body.strip()
            if len(body) >= 20:
                out.append((head, body))
    if not out:                                   # 没有条款编号：按段落切
        for seg in re.split(r"\n\s*\n|\n", text):
            seg = seg.strip()
            if 30 <= len(seg) <= 400 and len(CN.findall(seg)) > 10:
                out.append(("", seg))
    return out


def score(body: str, dir_name: str) -> float:
    s = 0.0
    for kw, w in KEYWORDS.items():
        if kw in body:
            s += w
    s *= DIRW.get(dir_name, 1.0)
    #: 太短（目录/标题）或太长（整页）都不好做单条问答
    if len(body) < 30:
        s *= 0.2
    if len(body) > 420:
        s *= 0.6
    return s


def topic_of(body: str, title: str) -> str:
    """从条款里挑一个主题词，凑出自然问法。"""
    hits = [kw for kw in KEYWORDS if kw in body]
    hits.sort(key=lambda k: -KEYWORDS[k])
    if hits:
        return hits[0]
    return title.replace("《", "").replace("》", "").replace(".pdf", "").replace(".docx", "")[-14:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, action="append",
                    help="可多次给：目录或单个文件（.pdf/.docx/.txt）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--repeat", type=int, default=3)
    a = ap.parse_args()

    EXT = (".pdf", ".docx", ".txt")
    files = []
    for s in a.src:
        root = pathlib.Path(s)
        if root.is_file() and root.suffix.lower() in EXT:
            files.append(root)
        else:
            files += [p for p in root.rglob("*") if p.suffix.lower() in EXT]
    print(f"制度文件 {len(files)} 份")

    cands = []
    stat = collections.Counter()
    for p in files:
        dir_name = p.parent.name
        try:
            txt = extract_text(p)
        except Exception as ex:  # noqa: BLE001
            print(f"  ⚠️ 抽取失败 {p.name}: {type(ex).__name__}")
            continue
        if len(CN.findall(txt)) < 50:
            print(f"  ⚠️ 几乎没有中文，跳过 {p.name}")
            continue
        title = re.sub(r"^(《|关于印发执行)|(》.*)$", "", p.stem).strip("《》 ")
        title = p.stem.replace("《", "").replace("》", "")
        for head, body in split_articles(txt):
            sc = score(body, dir_name)
            if sc <= 0:
                continue
            cands.append({"file": p.name, "dir": dir_name, "title": title,
                          "head": head, "body": body, "score": sc})
            stat[dir_name] += 1

    print("候选条款:", len(cands), dict(stat))
    #: 同一份文件最多取 12 条，避免某一部制度霸榜
    cands.sort(key=lambda c: -c["score"])
    per_file = collections.Counter()
    chosen = []
    for c in cands:
        if per_file[c["file"]] >= 12:
            continue
        per_file[c["file"]] += 1
        chosen.append(c)
        if len(chosen) >= a.n:
            break

    #: 四种问法轮换 + 强制去重：原来只用一种模板，200 条里只剩 143 个唯一问句
    TPL = ["《{t}》对{k}是怎么规定的？",
           "{t}里关于{k}有什么要求？",
           "按《{t}》，{k}这块谁负责、怎么走流程？",
           "{t}中{k}相关的条款是什么？"]
    rows, seen = [], set()
    for c in chosen:
        kw = topic_of(c["body"], c["title"])
        title = c["title"][:24]
        for i in range(len(TPL)):
            q = TPL[i].format(t=title, k=kw)
            if q in seen:
                continue
            seen.add(q)
            for _ in range(a.repeat):
                rows.append({"tag": "demo_doc", "prompt": f"问：{q}\n答：", "answer": c["body"]})
            break
        else:
            continue

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    #: 预览
    md = [f"# 制度问答抽样（{len(chosen)} 题 × {a.repeat} 遍 = {len(rows)} 行）\n",
          f"来源目录：`{a.src}`\n"]
    for c in chosen[:30]:
        md.append(f"- **{c['title'][:30]}**（{c['head'] or '段'}）\n  - {c['body'][:160]}")
    pathlib.Path(str(out) + ".preview.md").write_text("\n".join(md), encoding="utf-8")
    print(f"写出 {out}（{len(rows)} 行）· 预览 {str(out) + '.preview.md'}")
    print("覆盖文件数:", len(per_file), "· 每题平均字数:",
          round(sum(len(c['body']) for c in chosen) / max(1, len(chosen)), 1))


if __name__ == "__main__":
    main()
