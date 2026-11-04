"""从 OCR 工作清单里挑「本机 20 本」与「worker 20 本」。

选书标准（不是按页数堆量）
--------------------------
1. **领域价值**：数学基础 / 计算机核心 / 机器学习 权重高；经管、考试真题权重低
2. **每 vision-页的成本**：他们的瓶颈是「公式页要视觉转写，几小时一本」，
   所以优先选「正文以文字为主、只有少量公式」的书 —— 同样时间产出更多 token
3. **去重**：已转写的 6 本（离散数学/CSAPP/算法导论/AI-Foundations/神经网络与机器学习/
   Computational-Complexity）以及已 OCR 完的，一律排除
4. **中英配比**：中文优先（我们的语料中文占比高、英文已有 2.1%）

分机原则
--------
· **本机**：公式密集的数学/物理书（本机的公式密度分级 + 视觉转写链路成熟）
· **worker**：文字为主的计算机系统书（编译已在跑，接着上 OS/网络/数据库/组成）
"""
from __future__ import annotations

import csv
import pathlib
import re
from collections import defaultdict

BASE = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027")
OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261029\next20_books.md")

#: 领域权重（越高越优先）
DOMAIN = [
    ("数学基础", 10, r"离散数学|概率|线性代数|微积分|数学分析|高等代数|数值分析|数论|组合数学|抽象代数|拓扑|实变|复变|泛函|几何"),
    ("计算机核心", 10, r"编译原理|操作系统|计算机网络|数据库|计算机组成|体系结构|数据结构|程序设计语言|算法|并行|分布式|图形学|软件工程"),
    ("机器学习/AI", 9, r"机器学习|深度学习|神经网络|人工智能|统计学习|模式识别|强化学习|计算机视觉|自然语言"),
    ("物理", 7, r"物理|力学|量子|电磁|热学|光学|相对论|统计物理"),
    ("工程/电子", 5, r"电子|电路|信号|通信|控制|机器人"),
    ("金融/经济", 3, r"金融|经济|会计|管理|营销|投资|财务"),
    ("考试/真题", 1, r"真题|考研|试题|模拟|题库|习题集"),
]

#: 已转写/已 OCR：排除
DONE_PAT = re.compile(r"离散数学|深入理解计算机系统|CSAPP|算法导论|AI-Foundations|"
                      r"神经网络与机器学习|Computational-Complexity")

#: 文字型书（vision 页少）：书名含这些 → 加分
TEXTY = re.compile(r"操作系统|计算机网络|数据库|软件工程|程序设计|体系结构|组成|"
                   r"编译|数据结构|项目管理|架构|实践|指南|导论|概论|教程")


def score(title: str, pages: int) -> tuple[float, str, int]:
    dom, w = "其它", 2
    for name, weight, pat in DOMAIN:
        if re.search(pat, title, re.I):
            dom, w = name, weight
            break
    #: 体积分：对数，避免被超厚书垄断
    size = 1.0 + min(2.0, (pages or 0) / 400.0)
    #: 文字型加成
    texty = 1.25 if TEXTY.search(title) else 1.0
    #: 中文加成
    zh = 1.15 if sum(1 for c in title if "\u4e00" <= c <= "\u9fff") >= 4 else 1.0
    return w * size * texty * zh, dom, w


def main():
    rows = list(csv.DictReader(open(BASE / "_ocr_worklist.csv", encoding="utf-8-sig",
                                     errors="replace")))
    txtdir = BASE / "_txt_ocr"
    done = {p.stem for p in txtdir.glob("*.txt")} if txtdir.is_dir() else set()
    claimed = {ln.strip() for ln in (BASE / "_claimed.csv").read_text(encoding="utf-8").splitlines()
               if ln.strip()} if (BASE / "_claimed.csv").is_file() else set()

    cand = []
    for r in rows:
        t = r.get("title", "")
        stem = pathlib.Path(r.get("path", "")).stem
        if stem in done or stem in claimed or DONE_PAT.search(t):
            continue
        if any(c and (c in t or c in stem) for c in claimed):
            continue
        try:
            pages = int(r.get("pages") or 0)
        except Exception:  # noqa: BLE001
            pages = 0
        s, dom, w = score(t, pages)
        cand.append({"title": t, "path": r.get("path", ""), "tier": r.get("tier", "?"),
                     "pages": pages, "score": round(s, 2), "dom": dom, "w": w})

    print(f"候选 {len(cand)} 本（已排除已转写/已 OCR/认领的）")
    by_dom = defaultdict(int)
    for c in cand:
        by_dom[c["dom"]] += 1
    print("候选按领域：", dict(by_dom))

    #: 本机：数学基础 + 物理（公式密）
    lap_pool = [c for c in cand if c["dom"] in ("数学基础", "物理")]
    #: worker：计算机核心 + ML（文字多）
    wrk_pool = [c for c in cand if c["dom"] in ("计算机核心", "机器学习/AI")]

    lap = sorted(lap_pool, key=lambda x: -x["score"])[:20]
    wrk = sorted(wrk_pool, key=lambda x: -x["score"])[:20]

    lines = ["# 下一批 OCR 选书（各 20 本）", "",
             "选书标准：领域价值 × 体量（对数）× 文字型加成 × 中文加成；"
             "已转写/已 OCR/已被认领的一律排除。", "",
             f"候选池：数学基础+物理 {len(lap_pool)} 本 · 计算机核心+ML {len(wrk_pool)} 本", ""]

    for name, items, why in (("本机（公式密集：数学基础 + 物理）", lap,
                              "本机的公式密度分级 + 视觉转写链路成熟"),
                             ("worker（文字为主：计算机核心 + ML）", wrk,
                              "文字页几乎零人工成本，同样时间产出更多 token")):
        lines.append(f"## {name}")
        lines.append("")
        lines.append(f"> {why}。合计 {sum(i['pages'] for i in items):,} 页。")
        lines.append("")
        lines.append("| # | 页数 | 档 | 领域 | 分数 | 书名 |")
        lines.append("|---:|---:|:--:|---|---:|---|")
        for j, c in enumerate(items, 1):
            t = c["title"].replace("|", "/")[:78]
            lines.append(f"| {j} | {c['pages']} | {c['tier']} | {c['dom']} | {c['score']} | {t} |")
        lines.append("")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n写出 {OUT}")
    for name, items in (("本机", lap), ("worker", wrk)):
        print(f"\n=== {name} 前 20（共 {sum(i['pages'] for i in items):,} 页）===")
        for j, c in enumerate(items, 1):
            print(f"  {j:2d}. [{c['pages']:4d}页/{c['tier']}] {c['title'][:62]}")


if __name__ == "__main__":
    main()
