"""选下一批 OCR 书（第 2 版）：加版本去重 + 子领域配额 + 习题集降权。

第 1 版的问题
------------
① `微积分和数学分析引论` 的 4 个不同扫描版占了本机 4 个名额，Rotman 抽象代数占 3 个
   → 必须按「去版本号后的书名」去重，只留最清晰/最全的一份
② 习题解析类占了本机一半名额。习题解答对**预训练**是低价值（知识密度低），
   对数学 SFT 才高价值 → 本轮先降权，后面的 SFT 阶段再单独挑
③ worker 侧数据库类占了 5 本、网络 4 本 → 加子领域配额（每类最多 4 本）
"""
from __future__ import annotations

import csv
import json
import pathlib
import re
from collections import defaultdict

BASE = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027")
OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261029\next20_books.md")

DOMAIN = [
    ("数学：分析/微积分", 10, r"微积分|数学分析|实变|复变|泛函|函数论"),
    ("数学：代数", 10, r"(?<![现古近当时])代数|线性代数|矩阵|群论|环论|域论|抽象代数"),
    ("数学：概率统计", 10, r"概率|统计|随机|测度|数理统计"),
    ("数学：数论/组合", 9, r"数论|组合|图论|离散数学"),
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
                      r"电磁学.*赵凯华|赵凯华.*电磁学|编译原理")   #: 后两项是正在扫的，别重复排
EXERCISE = re.compile(r"习题|题解|难题|解析|试题|真题|考研|模拟|题库")
TEXTY = re.compile(r"操作系统|计算机网络|数据库|软件工程|程序设计|体系结构|组成|"
                   r"编译|数据结构|导论|概论|教程|指南")


def book_body(t: str) -> str:
    """抽出「书名主体」：剥系列前缀与方括号标记，取前 10 个汉字 + 卷号。

    这样 `华章数学译丛27-高等近世代数(中文版)` 与 `[代数] 高等近世代数.(美国)Rotman.扫描版`
    会得到同一个 key（它们是同一本书的两份扫描）。
    """
    s = re.sub(r"^(?:华章数学译丛|图灵数学[·.]统计学丛书|俄罗斯数学教材选译|数学名著译丛|"
               r"新概念物理学教程|新概念物理教程|数学丛书\\.?-?\\.?\\[[^\\]]*\\]\\.?-?)\\s*\\d*\\s*[-—.]?", "", t)
    s = re.sub(r"^[\\[【(（][^\\]】)）]{1,8}[\\]】)）]", "", s)
    vol = ""
    m = re.search(r"第\\s*([0-9一二三四五六七八九十]+)\\s*[卷册]|([0-9])\\s*[卷册]", s)
    if m:
        vol = "#" + (m.group(1) or m.group(2))
    cjk = re.findall(r"[\\u4e00-\\u9fff]", s)
    return "".join(cjk[:10]) + vol


def core_title(t: str) -> str:
    s = re.sub(r"\.pdf$", "", t, flags=re.I)
    s = re.sub(r"_?\d{8,}(_\d+)?", "", s)
    s = re.sub(r"(?i)z-lib(rary)?(\.org)?|libgen|扫描版|清晰版|高清版|带提示版|有提示版", "", s)
    s = re.sub(r"第\s*[0-9一二三四五六七八九十]+\s*版", "", s)
    s = re.sub(r"[\[\]【】()（）]", "", s)
    s = re.sub(r"[\s_\-—·．.,，:：]+", "", s)
    return s.lower()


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
        ex = 0.55 if EXERCISE.search(t) else 1.0          #: 习题集降权（预训练低价值）
        cand.append({"title": t, "path": r.get("path", ""), "tier": r.get("tier", "?"),
                     "pages": pages, "dom": dom,
                     "score": round(w * size * texty * zh * ex, 2),
                     "core": book_body(t), "ex": bool(EXERCISE.search(t))})

    #: 版本去重：同一 core 只留分数最高的一份
    best: dict[str, dict] = {}
    dups = 0
    for c in sorted(cand, key=lambda x: -x["score"]):
        k = c["core"]
        if k in best:
            dups += 1
            continue
        best[k] = c
    uniq = list(best.values())
    print(f"候选 {len(cand)} 本 → 版本去重后 {len(uniq)} 本（同书多版本 {dups} 本被合并）")
    print("按领域：", dict(sorted(defaultdict(int, {d: sum(1 for x in uniq if x['dom'] == d)
                                                   for d in {y['dom'] for y in uniq}}).items(),
                                  key=lambda kv: -kv[1])))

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

    lap_pool = [c for c in uniq if c["dom"].startswith(("数学", "物理"))]
    wrk_pool = [c for c in uniq if c["dom"].startswith(("计算机", "机器学习"))]
    lap, wrk = pick(lap_pool), pick(wrk_pool)

    lines = ["# 下一批 OCR 选书（各 20 本，2026-10-29）", "",
             "判据：领域权重 × 体量（对数）× 文字型加成 × 中文加成 × 习题集降权(0.55)；",
             "**同书的不同扫描版只留最清晰一份**；已被转写/OCR/认领的一律排除。", "",
             f"候选池：数学+物理 {len(lap_pool)} 本 · 计算机+ML {len(wrk_pool)} 本", ""]
    for name, items, why in (
            ("本机：公式密集（数学基础 + 物理）", lap,
             "本机的公式密度分级 + 视觉转写链路成熟；这批公式页多，正适合它"),
            ("worker：文字为主（计算机核心 + ML）", wrk,
             "文字页几乎零人工成本；同样时间能产出更多 token，抵消它「几小时一本」的慢")):
        lines += [f"## {name}", "", f"> {why}。合计 **{sum(i['pages'] for i in items):,} 页**。", "",
                  "| # | 页数 | 档 | 子领域 | 分数 | 书名 |", "|---:|---:|:--:|---|---:|---|"]
        for j, c in enumerate(items, 1):
            lines.append(f"| {j} | {c['pages']} | {c['tier']} | {c['dom']} | {c['score']} "
                         f"| {c['title'].replace('|', '/')[:76]} |")
        lines.append("")

    OUT.write_text("\n".join(lines), encoding="utf-8")
    (OUT.parent / "next20_books.json").write_text(
        json.dumps({"local": lap, "worker": wrk}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写出 {OUT}")
    for name, items in (("本机", lap), ("worker", wrk)):
        print(f"\n=== {name}（{sum(i['pages'] for i in items):,} 页）===")
        for j, c in enumerate(items, 1):
            tag = " [习题]" if c["ex"] else ""
            print(f"  {j:2d}. {c['pages']:4d}页 {c['tier']} {c['dom'][:12]:12s} {c['title'][:52]}{tag}")


if __name__ == "__main__":
    main()
