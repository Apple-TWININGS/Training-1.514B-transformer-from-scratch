#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把「续写」摊成一份 Word 文档，供用户逐条改。

用户口径（2026-10-30）：「你把你续写的弄一个 DOC 我逐条改 现在看着不行」。

文档结构（**为了能被程序再解析回去**，标签必须保留）
----------------------------------------------------
每条四段，标签固定，用户只改【续写】后面那行：

    [01] 题：<完整题面>
    原答：<当年原话，别改>
    续写：<我要改的就是这一行>
    备注：（可留空，比如「删掉」「重写」「这条不要」）

再解析规则：按 `[NN]` 切条目，取 `题：`（用于配对）、`续写：`（新内容）、`备注：`
（若含「删」则整条丢弃）。所以改的时候**别动这几个标签**。

产物：docs/sft/续写-待改.docx
"""
from __future__ import annotations

import importlib.util
import json
import pathlib

from docx import Document
from docx.shared import Pt, RGBColor

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "docs/sft/shen_picked.jsonl"
EXT_PY = ROOT / "ops/sft/_extend_short.py"
OUT = ROOT / "docs/sft/续写-待改.docx"


def load_ext() -> dict[str, str]:
    spec = importlib.util.spec_from_file_location("_ext", EXT_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod.EXT


def match_ext(answer: str, ext: dict[str, str]) -> str:
    for k, v in ext.items():
        if answer.startswith(k[:12]) or k[:12] in answer:
            return v
    return ""


def main() -> int:
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    ext = load_ext()

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Microsoft YaHei"
    style.font.size = Pt(10.5)

    h = doc.add_heading("“陈深”问答续写 · 逐条待改", level=0)
    p = doc.add_paragraph()
    p.add_run("怎么改：").bold = True
    p.add_run("只改每条的「续写：」那一行，其它标签（[01] / 题： / 原答： / 备注：）别动，"
              "我要靠它们把改完的文档解析回训练集。")
    doc.add_paragraph("想删掉某条：在它的「备注：」后面写「删」。")
    doc.add_paragraph(f"共 {len(rows)} 条；其中 {sum(1 for r in rows if match_ext(r['answer'], ext))} 条有我的续写，"
                      "其余是当年已经完整的长答（没有续写）。")
    doc.add_paragraph("")

    for i, r in enumerate(rows, 1):
        ans = r["answer"]
        cont = match_ext(ans, ext)
        meta = r.get("_meta", {})

        head = doc.add_paragraph()
        run = head.add_run(f"[{i:02d}]")
        run.bold = True
        run.font.color.rgb = RGBColor(0x1F, 0x6F, 0xB2)

        q = doc.add_paragraph()
        q.add_run("题：").bold = True
        q.add_run(r["prompt"].replace("\n", " ").replace("答：", "").strip())

        a = doc.add_paragraph()
        a.add_run("原答：").bold = True
        a.add_run(ans)

        c = doc.add_paragraph()
        c.add_run("续写：").bold = True
        if cont:
            c.add_run(cont)
        else:
            rr = c.add_run("（原答已完整，无续写）")
            rr.italic = True
            rr.font.color.rgb = RGBColor(0x88, 0x88, 0x88)

        n = doc.add_paragraph()
        n.add_run("备注：").bold = True

        small = doc.add_paragraph()
        sr = small.add_run(f"{meta.get('arm', '?')} · {meta.get('tokens', '?')} token · "
                           f"{meta.get('file', '')}")
        sr.font.size = Pt(8)
        sr.font.color.rgb = RGBColor(0x99, 0x99, 0x99)
        doc.add_paragraph("")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(f"写好：{OUT}（{len(rows)} 条）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
