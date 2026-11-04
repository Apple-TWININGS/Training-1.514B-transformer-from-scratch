"""选下一批 OCR 书（定稿版）：版本去重 + 子领域配额 + 习题集降权。

选书判据
--------
1. **领域权重**：数学各分支/计算机核心/ML 权重高；金融、考试真题低
2. **体量**：对数缩放，避免被 1000 页的厚书垄断
3. **文字型加成**：书名含 操作系统/网络/数据库/教程 这类 → ×1.25
   （他们的瓶颈是「公式页要视觉转写」，文字页几乎零成本）
4. **中文加成** ×1.15（我们语料中文占比高）
5. **习题集降权** ×0.55（对预训练价值低，留给 SFT 阶段单独挑）
6. **同书多扫描版只留一份**：按「书名主体 = 剥系列前缀后的前 10 个汉字 + 卷号」去重
7. **正在扫的书排除**：电磁学(赵凯华)、编译原理（另两个会话在做）

分机原则
--------
· 本机 → 公式密集的数学/物理（它的公式密度分级与视觉转写链路成熟）
· worker → 文字为主的计算机系统书（同样时间产出更多 token）
"""
from __future__ import annotations

import csv
import json
import pathlib
import re
from collections import defaultdict

BASE = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027")
OUTDIR = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261029")

DOMAIN = [
    ("数学：分析/微积分", 10, r"微积分|数学分析|实变|复变|泛函|函数论"),
    ("数学：代数", 10, r"(?<![现古近当时])代数|线性代数|矩阵|群论|环论|域论|抽象代数"),
    ("数学：概率统计", 10, r"概率|统计|随机|测度|数理统计"),
    ("数学：数论/组合", 9, r"数论|组合|图论"),
    ("数学：几何/拓扑", 8, r"几何|拓扑|流形"),
    ("物理", 7, r"物理|力学|量子|电磁|热学|光学|相对论|统计物理"),
    ("计算机：编译", 10, r"编译"),
    ("计算机：操作系统", 10, r"操作系统|内核"),
    ("计算机：网络", 10, r"计算机网络|数据通信|网络设计|TCP"),
    ("计算机：数据库", 9, r"数据库|事务|SQL"),
    ("计算机：组成/体系", 10, r"计算机组成|体系结构|数字设计|硬件软件接口"),
    ("计算机：语言/程序", 8, r"C\+\+|程序设计语言|编程|程序设计|STL"),
    ("计算机：其它", 7, r"计算机|软件工程|数据结构|算法|分布式|并行|图形学"),
    ("机器学习/AI", 9, r"机器学习|深度学习|神经网络|人工智能|统计学习|模式识别|强化学习|视觉|自然语言"),
    ("工程/电子", 5, r"电子|电路|信号|通信|控制|机器人"),
    ("金融/经济", 3, r"金融|经济|会计|管理|营销|投资|财务"),
]

DONE_PAT = re.compile(r"离散数学|深入理解计算机系统|CSAPP|算法导论|AI-Foundations|"
                      r"神经网络与机器学习|Computational-Complexity|"
                      r"赵凯华.{0,6}电磁学|电磁学.{0,6}赵凯华|编译原理")
EXERCISE = re.compile(r"习题|题解|难题|解析|试题|真题|考研|模拟|题库")
TEXTY = re.compile(r"操作系统|计算机网络|数据库|软件工程|程序设计|体系结构|组成|"
                   r"编译|数据结构|导论|概论|教程|指南")

SERIES_PREFIX = re.compile(
    r"^(?:华章数学译丛|图灵数学[·.]?统计学丛书|俄罗斯数学教材选译|数学名著译丛|"
    r"新概念物理学教程|新概念物理教程|数学丛书\.?-?\.?\[[^\]]*\]\.?-?)"
    r"\s*\d*\s*[-—.]?")
BRACKET_PREFIX = re.compile(r"^[\[【(（][^\]】)）]{1,8}[\]】)）]")
VOLUME = re.compile(r"第\s*([0-9一二三四五六七八九十]+)\s*[卷册]|(?<![0-9])([0-9])\s*[卷册]")


def book_body(t: str) -> str:
    """书名主体 = 剥系列前缀与方括号标记后的前 10 个汉字 + 卷号。

    关键：在**第一个括号/点/间隔号处截断**，否则 `高等近世代数(中文版)` 与
    `高等近世代数(美国)Rotman` 会得到不同的 key（它们是同一本书的两份扫描）。
    """
    s = SERIES_PREFIX.sub("", t)
    s = BRACKET_PREFIX.sub("", s)
    vol = ""
    m = VOLUME.search(s)
    if m:
        vol = "#" + (m.group(1) or m.group(2))
    s = re.split(r"[\(（\[【.．·\-—_]", s)[0]
    cjk = re.findall(r"[\u4e00-\u9fff]", s)
    return "".join(cjk[:10]) + vol


def domain_of(t: str) -> tuple[str, int]:
    for name, w, pat in DOMAIN:
        if re.search(pat, t, re.I):
            return name, w
    return "其它", 2


def main():
    rows = list(csv.DictReader(open(BASE / "_ocr_worklist.csv", encoding="utf-8-sig",
                                     errors="replace")))
    txtdir = BASE / "_txt_ocr"
    done = {p.stem for p in txtdir.glob("*.txt")} if txtdir.is_dir() else set()
    cp = BASE / "_claimed.csv"
    claimed = {ln.strip() for ln in cp.read_text(encoding="utf-8").splitlines() if ln.strip()} \
        if cp.is_file() else set()

    cand = []
    for r in rows:
        t = r.get("title", "")
        stem = pathlib.Path(r.get("path", "")).stem
        if stem in done or DONE_PAT.search(t):
            continue
        if any(c and (c in t or c in stem) for c in claimed):
            continue
        try:
            pages = int(r.get("pages") or 0)
        except Exception:  # noqa: BLE001
            pages = 0
        dom, w = domain_of(t)
        size = 1.0 + min(2.0, pages / 400.0)
        texty = 1.25 if TEXTY.search(t) else 1.0
        zh = 1.15 if sum(1 for c in t if "\u4e00" <= c <= "\u9fff") >= 4 else 1.0
        ex = 0.55 if EXERCISE.search(t) else 1.0
        cand.append({"title": t, "path": r.get("path", ""), "tier": r.get("tier", "?"),
                     "pages": pages, "dom": dom, "dscore": w,
                     "score": round(w * size * texty * zh * ex, 2),
                     "core": book_body(t), "ex": bool(EXERCISE.search(t))})

    best: dict[str, dict] = {}
    merged = 0
    for c in sorted(cand, key=lambda x: -x["score"]):
        if c["core"] in best:
            merged += 1
            continue
        best[c["core"]] = c
    uniq = list(best.values())
    print(f"候选 {len(cand)} → 同书版本合并 {merged} → 剩 {len(uniq)} 本")
    dist = defaultdict(int)
    for c in uniq:
        dist[c["dom"]] += 1
    print("按领域：", dict(sorted(dist.items(), key=lambda kv: -kv[1])))

    def pick(pool, cap=4):
        out, cnt = [], defaultdict(int)
        for c in sorted(pool, key=lambda x: -x["score"]):
            if cnt[c["dom"]] >= cap:
                continue
            out.append(c)
            cnt[c["dom"]] += 1
            if len(out) >= 20:
                break
        return out

    lap = pick([c for c in uniq if c["dom"].startswith(("数学", "物理"))])
    wrk = pick([c for c in uniq if c["dom"].startswith(("计算机", "机器学习"))])

    OUTDIR.mkdir(parents=True, exist_ok=True)
    lines = ["# 下一批 OCR 选书（各 20 本，2026-10-29）", "",
             "判据：领域权重 × 体量(对数) × 文字型加成 × 中文加成 × 习题降权(0.55)；",
             "**同书不同扫描版只留一份**；正被扫描的（电磁学·编译原理）与已转写的已排除。", "",
             f"候选 {len(uniq)} 本（已合并 {merged} 个重复版本）", ""]
    for name, items, why in (
            ("本机：公式密集（数学基础 + 物理）", lap,
             "本机公式密度分级 + 视觉转写链路成熟，适合公式页多的书"),
            ("worker：文字为主（计算机核心 + ML）", wrk,
             "文字页几乎零人工成本；同样时间产出更多 token，抵消它「几小时一本」的慢")):
        lines += [f"## {name}", "", f"> {why}。合计 **{sum(i['pages'] for i in items):,} 页**。", "",
                  "| # | 页数 | 档 | 子领域 | 分数 | 书名 |", "|---:|---:|:--:|---|---:|---|"]
        for j, c in enumerate(items, 1):
            lines.append(f"| {j} | {c['pages']} | {c['tier']} | {c['dom']} | {c['score']} "
                         f"| {c['title'].replace('|', '/')[:76]} |")
        lines.append("")

    (OUTDIR / "next20_books.md").write_text("\n".join(lines), encoding="utf-8")
    (OUTDIR / "next20_books.json").write_text(
        json.dumps({"local": lap, "worker": wrk}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写出 {OUTDIR / 'next20_books.md'}")
    for name, items in (("本机", lap), ("worker", wrk)):
        print(f"\n=== {name}（{sum(i['pages'] for i in items):,} 页）===")
        for j, c in enumerate(items, 1):
            tag = " [习题]" if c["ex"] else ""
            print(f"  {j:2d}. {c['pages']:4d}页 {c['tier']} {c['dom'][:11]:11s} "
                  f"{c['title'][:50]}{tag}")


if __name__ == "__main__":
    main()
