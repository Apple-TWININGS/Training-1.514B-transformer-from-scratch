# -*- coding: utf-8 -*-
"""把制度/工艺文本切成 RAG 语料（带元数据，可直接做检索）。

为什么这么做（用户 2026-11-08 定调）：
  「象屿这件事尽量拿 RAG 做，SFT 放能力部分」
  → 制度/工艺**知识**进 RAG（可更新、可追溯、不烙进权重）；
    SFT 只放**能力**（含"给定条文→引用作答"这种格式）。

切片策略：
  · 目标 600 字/片、重叠 120 字，按段落边界切（不切断句子）
  · 元数据：来源文件、章节号（若有）、字符区间 —— 便于引用与回查
  · 金额句剔除、人名脱敏（与 SFT 同一套规则）

用法：
  python ops/corpus/_build_rag_corpus.py --src "E:\\_oss_rules_txt" --out D:/_work/rag
"""
import argparse
import json
import pathlib
import re

MAXC, OVERLAP = 600, 120
PHONE = re.compile(r"1[3-9]\d{9}")
NAME = re.compile(r"(姓名|签[字章]|经办人|负责人|联系人|申请人|审批人)[：:\s]*([\u4e00-\u9fff]{2,4})")
AMT_SENT = re.compile(
    r"[^。；\n]{0,80}?(?:考核|罚款|扣款|扣罚|处罚|惩处|津贴|奖励|补贴|奖金|"
    r"合同估算价|招标控制价|单项合同|人民币)[^。；\n]{0,80}?[。；\n]")
SEC = re.compile(r"^(\d+(?:\.\d+)*)\s*[、.．:：]?\s*(\S.{0,30})$")


def clean(t: str) -> str:
    t = NAME.sub(lambda m: f"{m.group(1)}：某人", t)
    t = PHONE.sub("【手机号】", t)
    parts = re.split(r"(?<=[。；])", t)
    t = "".join(p for p in parts if not AMT_SENT.search(p))
    return re.sub(r"[ \t]+", " ", t).strip()


def chunk(doc: str, maxc: int = MAXC, overlap: int = OVERLAP):
    """按段落/句号切，保证不切断句子。"""
    sents = [s for s in re.split(r"(?<=[。！？；\n])", doc) if s.strip()]
    out, buf = [], ""
    for s in sents:
        if len(buf) + len(s) > maxc and buf:
            out.append(buf)
            buf = buf[-overlap:] + s if overlap else s
        else:
            buf += s
    if buf.strip():
        out.append(buf)
    return [c.strip() for c in out if len(c.strip()) >= 80]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="D:/_work/rag")
    a = ap.parse_args()
    src = pathlib.Path(a.src)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for f in sorted(src.glob("*.txt")):
        raw = f.read_text(encoding="utf-8", errors="ignore")
        doc = clean(raw)
        if len(doc) < 200:
            continue
        title = f.stem
        sec = ""
        pos = 0
        for piece in chunk(doc):
            i = doc.find(piece[:40], pos)
            pos = i if i >= 0 else pos
            #: 找该片前面最近的章节标题
            head = doc[max(0, pos - 400):pos]
            ms = [m for m in (SEC.match(x.strip()) for x in head.splitlines()) if m]
            if ms:
                sec = ms[-1].group(0).strip()[:40]
            rows.append({"id": "rag_%05d" % len(rows),
                         "title": title,
                         "section": sec,
                         "text": piece,
                         "chars": len(piece),
                         "src_file": f.name})
            pos += len(piece)

    jl = out / "rag_corpus.jsonl"
    with jl.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tot = sum(r["chars"] for r in rows)
    print("文档 %d 个 → 切片 %d 条 · 合计 %d 字（平均 %.0f 字/片）"
          % (len({r['title'] for r in rows}), len(rows), tot, tot / max(1, len(rows))))
    print("输出 %s" % jl)


if __name__ == "__main__":
    main()
