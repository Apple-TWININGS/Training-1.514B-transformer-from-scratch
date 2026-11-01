# -*- coding: utf-8 -*-
"""盘点 `D:\\my_projects\\HTML`：哪些能进训练、能进哪一路（代码 / 知识 / 文案）。

为什么先盘点再动手：这个目录 40+ MB，但**PDF 占 33 MB**（多是外部论文/教材），
HTML/JS/MD 加起来只有 ~7.8 MB（≈ 500 万字符 ≈ 350 万 token）。
对一次 20B token 量级的预训练来说这是零头，但对 **SFT** 来说是一批"高价值小样本"——尤其 LeetCode 题解正好补我们 code 0/25 的死穴。

输出：
    docs/人设线-素材盘点.md（人看的表）
    ops/_html_materials.json（程序读的清单）
"""
from __future__ import annotations

import json
import pathlib
import re
import zipfile

SRC = pathlib.Path(r"D:\my_projects\HTML")
OUT_MD = pathlib.Path("docs/素材盘点.md")
OUT_JSON = pathlib.Path("ops/_html_materials.json")

CJK = re.compile(r"[\u4e00-\u9fff]")
CODE_HINT = re.compile(r"(def |class |function |#include|public |import |vector<|console\.log|const |let |for \(|while \()")


def html_text(p: pathlib.Path) -> str:
    raw = p.read_text(encoding="utf-8", errors="ignore")
    raw = re.sub(r"<script.*?</script>|<style.*?</style>", " ", raw, flags=re.S)
    raw = re.sub(r"<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", raw)


def md_text(p: pathlib.Path) -> str:
    return p.read_text(encoding="utf-8", errors="ignore")


def pdf_text(p: pathlib.Path) -> str:
    try:
        import pymupdf
        with pymupdf.open(p) as d:
            return re.sub(r"\s+", " ", " ".join(pg.get_text("text") for pg in d))
    except Exception:                                  # noqa: BLE001
        return ""


def docx_text(p: pathlib.Path) -> str:
    try:
        with zipfile.ZipFile(p) as z:
            xml = z.read("word/document.xml").decode("utf-8", "replace")
        return re.sub(r"<[^>]+>", " ", xml)
    except Exception:                                  # noqa: BLE001
        return ""


def classify(p: pathlib.Path) -> str:
    s = str(p.relative_to(SRC))
    if "Leetcode" in s or "ACM" in s:
        return "code-题解"
    if any(k in s for k in ("大模型", "LLM", "分布式", "算力", "全栈")):
        return "knowledge-大模型"
    if "计算机考试" in s or "贵系" in s or "数据结构" in s:
        return "knowledge-课程"
    if "工具" in s:
        return "tool-工具页"
    if "英文" in s or "英语" in s:
        return "knowledge-英语"
    return "other"


def main() -> int:
    rows = []
    for p in sorted(SRC.rglob("*")):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext in (".html", ".htm"):
            text = html_text(p)
        elif ext in (".md", ".txt"):
            text = md_text(p)
        elif ext == ".pdf":
            text = pdf_text(p)
        elif ext == ".docx":
            text = docx_text(p)
        elif ext == ".js":
            text = p.read_text(encoding="utf-8", errors="ignore")
        else:
            continue
        if len(text) < 200:
            continue
        code_hits = len(CODE_HINT.findall(text))
        rows.append({"path": str(p.relative_to(SRC)), "ext": ext, "kind": classify(p),
                     "chars": len(text), "cjk": len(CJK.findall(text)), "code_hits": code_hits})

    tot = sum(r["chars"] for r in rows)
    by_kind: dict[str, dict] = {}
    for r in rows:
        d = by_kind.setdefault(r["kind"], {"n": 0, "chars": 0, "code": 0})
        d["n"] += 1
        d["chars"] += r["chars"]
        d["code"] += r["code_hits"]

    OUT_JSON.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# HTML / 素材盘点（可训练性）", "",
             f"共 {len(rows)} 个可用文本文件 · {tot/1e6:.2f}M 字符 ≈ {tot/1.5/1e6:.2f}M token", "",
             "| 类别 | 文件 | 字符 | 代码行命中 | 用途 |", "|---|---:|---:|---:|---|"]
    use = {"code-题解": "SFT 代码（补 code 0/25）", "knowledge-大模型": "SFT 知识",
           "knowledge-课程": "SFT 知识 + 结构化", "knowledge-英语": "SFT 英语",
           "tool-工具页": "工具/指令数据", "other": "预训练或弃用"}
    for k, d in sorted(by_kind.items(), key=lambda kv: -kv[1]["chars"]):
        lines.append(f"| {k} | {d['n']} | {d['chars']/1e6:.2f}M | {d['code']} | {use.get(k, '—')} |")
    lines += ["", "## 结论", "",
              f"- 文本总量 **{tot/1e6:.2f}M 字符**：对 25B 预训练是零头（{tot/1.5/25e9*100:.4f}%），**不要拿去掺预训练**；",
              "- 但对 **SFT** 是高价值小样本：LeetCode/ACM 题解能补 code，课程笔记能补知识，工具页能补结构化输出；",
              "- PDF 33 MB 大多是外部论文/教材，**只用来抽知识点做 QA**，不要整本进语料（版权 + 噪声）。"]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
