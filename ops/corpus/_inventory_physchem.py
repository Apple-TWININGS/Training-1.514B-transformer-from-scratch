"""盘点 E 盘书库里的物理/化学书（只读，跑在本机）。

背景
----
corpus-v20 的领域实测：化学 **0 token**、物理 **0.023B**、书籍只占 **0.2%**。
用户说「物理 E 盘有一堆」，所以先把 E 盘 `_pdf_split.csv`（1791 本，含 pages / chars_per_page /
kind）按书名与路径分类，算出物理/化学各有多少本、多少页、多少是有文本层的。

输出
----
  docs/evidence-20261030/physchem_books_inventory.md   人看的
  docs/evidence-20261030/physchem_books_inventory.json 机器看的
"""
from __future__ import annotations

import csv
import json
import pathlib
import re

CSV = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027\_pdf_split.csv")
OUTDIR = pathlib.Path("docs/evidence-20261030")

# 先判化学（"物理化学" 同时含两个词，必须化学优先）
CHEM = ["化学", "有机", "无机", "分析化学", "结构化学", "配位", "电化学", "高分子", "chemistry",
        "organic", "inorganic", "biochemistry", "catalysis", "催化"]
PHYS = ["物理", "力学", "热学", "光学", "电磁", "电动力学", "量子", "统计物理", "固体物理",
        "原子物理", "核物理", "相对论", "场论", "凝聚态", "半导体物理", "physics", "mechanics",
        "electrodynamics", "quantum", "thermodynamics", "optics", "electromagnet", "relativity",
        "solid state", "statistical"]
MATH = ["数学", "代数", "几何", "微积分", "分析", "概率", "统计", "数论", "拓扑", "方程",
        "mathematics", "algebra", "calculus", "geometry", "topology", "probability"]
# 排除：这些词出现说明是别的学科（"化学工程"/"物理治疗"这类边缘也要看清）
NOISE = ["英语", "考研", "词汇", "词典", "字典", "语文", "历史", "政治", "经济", "管理",
         "法律", "医学", "中医", "药物", "护理", "体育", "美术", "音乐"]
# 机器学习/大模型：必须排在 CHEM 前面判，而且不能进 noise（那是要留的料）。
# 踩过的坑：`强化学习` 四个字里含 `化学`，于是《38-大模型（LLMs）强化学习——PPO面》、
# 《39-强化学习在自然语言处理下的应用篇》被算成化学书，把「化学 3 本」这个数字污染了。
ML = ["强化学习", "机器学习", "深度学习", "神经网络", "大模型", "llm", "ppo", "transformer",
      "nlp", "自然语言处理", "扩散模型", "预训练"]
# 计算机类（要留，别被 NOISE 里的「管理」吃掉，例如《现代数据库管理》）
CS = ["计算机", "数据库", "程序", "算法", "网络", "操作系统", "编译", "体系结构", "分布式",
      "software", "database", "compiler", "operating system"]


def tag(path: str, low: str) -> str:
    # `强化学习` 里的 `化学` 不是化学：先把这四个字抹掉再匹配
    probe = low.replace("强化学习", "")
    if any(k in probe for k in ML):
        return "other"
    if any(k in probe for k in CS):
        return "other"
    if any(k in probe for k in NOISE):
        return "noise"
    if any(k in probe for k in CHEM):
        return "chem"
    if any(k in probe for k in PHYS):
        return "phys"
    if any(k in probe for k in MATH):
        return "math"
    return "other"


def main() -> int:
    rows = list(csv.DictReader(open(CSV, encoding="utf-8-sig")))
    books = []
    for r in rows:
        p = r.get("path", "")
        low = pathlib.Path(p).stem.lower()
        kind_raw = (r.get("kind") or "").strip().lower()
        d = {
            "path": p,
            "name": pathlib.Path(p).stem,
            "pages": int(r.get("pages") or 0),
            "chars_per_page": float(r.get("chars_per_page") or 0),
            "kind": kind_raw,
            "tag": tag(p, low),
        }
        # 有文本层：kind 里带 text，或每页字符数够多
        d["has_text"] = ("text" in kind_raw) or d["chars_per_page"] >= 120
        books.append(d)

    def summarise(tag_name: str) -> dict:
        sel = [b for b in books if b["tag"] == tag_name]
        pages = sum(b["pages"] for b in sel)
        text = [b for b in sel if b["has_text"]]
        return {
            "books": len(sel),
            "pages": pages,
            "with_text_layer": len(text),
            "with_text_pages": sum(b["pages"] for b in text),
            "scanned_books": len(sel) - len(text),
            "scanned_pages": pages - sum(b["pages"] for b in text),
            # 经验折算：中文书 1 页 ≈ 700 字 ≈ 550 token，扫描版按 OCR 后半量
            "tok_est_digital": int(sum(b["pages"] for b in text) * 550),
            "tok_est_scanned": int((pages - sum(b["pages"] for b in text)) * 550 * 0.5),
        }

    report = {
        "source": str(CSV),
        "total_books": len(books),
        "by_tag": {t: summarise(t) for t in ("chem", "phys", "math", "other", "noise")},
        "books": books,
    }
    OUTDIR.mkdir(parents=True, exist_ok=True)
    (OUTDIR / "physchem_books_inventory.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# E 盘书库的物理/化学盘点", "",
             f"来源 `{CSV}`，共 **{len(books)}** 本 PDF（页数来自 pymupdf 元数据，"
             "有文本层判据 = `kind` 含 text 或每页字符数 ≥ 120）。", ""]
    lines += ["| 类别 | 本数 | 页数 | 有文本层 | 扫描版 | 估 token（有文本 / 扫描按半量） |",
              "|---|---|---|---|---|---|"]
    name = {"chem": "化学", "phys": "物理", "math": "数学", "other": "其它", "noise": "不算（外语/考研/社科）"}
    for t in ("chem", "phys", "math", "other", "noise"):
        s = report["by_tag"][t]
        tok = s["tok_est_digital"] + s["tok_est_scanned"]
        lines.append(f"| {name[t]} | {s['books']} | {s['pages']:,} | {s['with_text_layer']} | "
                     f"{s['scanned_books']} | {tok:,} |")
    lines.append("")
    for t in ("chem", "phys"):
        sel = sorted([b for b in books if b["tag"] == t], key=lambda b: -b["pages"])
        lines += [f"## {name[t]}（{len(sel)} 本，按页数降序）", "",
                  "| 书名 | 页数 | 文本层 |", "|---|---|---|"]
        for b in sel:
            mark = "有" if b["has_text"] else "扫描"
            lines.append(f"| {b['name'][:70]} | {b['pages']} | {mark} |")
        lines.append("")
    (OUTDIR / "physchem_books_inventory.md").write_text("\n".join(lines), encoding="utf-8")

    for t in ("chem", "phys", "math"):
        s = report["by_tag"][t]
        print(f"{name[t]}: {s['books']} 本 / {s['pages']:,} 页 / 有文本层 {s['with_text_layer']} 本 / "
              f"扫描 {s['scanned_books']} 本 / 估 token {s['tok_est_digital'] + s['tok_est_scanned']:,}")
    print(f"产物：{OUTDIR}/physchem_books_inventory.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
