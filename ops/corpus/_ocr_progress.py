"""算 OCR 进度：工作清单 vs 已完成上传清单（按 计算机/数学/物理 分类统计）。

数据来源
    E:\\BaiduNetdiskDownload\\_语料_20261027\\_ocr_worklist.csv   全量任务（书 + 页区间）
    D:\\my_projects\\_dsh_gpu\\_ocr_upload.json                    已完成并上传的 725 条
"""
from __future__ import annotations

import csv
import json
import pathlib
import re
from collections import defaultdict

WORKLIST = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027\_ocr_worklist.csv")
DONE = pathlib.Path(r"D:\my_projects\_dsh_gpu\_ocr_upload.json")

CAT = [
    ("计算机", r"计算机|数据结构|算法|操作系统|编译原理|计算机网络|数据库|体系结构|计网|CSAPP|编程"),
    ("数学", r"数学|代数|几何|微积分|概率|统计|数论|拓扑|方程"),
    ("物理", r"物理|力学|热学|光学|电磁|量子|统计物理|固体物理"),
    ("化学", r"化学|有机|无机|分析化学|结构化学"),
    ("英语", r"英语|词汇|语法|GRE|TOEFL|雅思"),
]


def cat_of(s: str) -> str:
    for name, pat in CAT:
        if re.search(pat, s, re.I):
            return name
    return "其它"


def main() -> int:
    rows = list(csv.DictReader(open(WORKLIST, encoding="utf-8-sig", errors="replace")))
    done = json.loads(DONE.read_text(encoding="utf-8"))
    done_set = {d["rel"] for d in done}
    print(f"工作清单 {len(rows)} 本 · 已完成上传 {len(done)} 本")

    tot = defaultdict(lambda: {"books": 0, "pages": 0})
    don = defaultdict(lambda: {"books": 0, "pages": 0})
    for r in rows:
        rel = (r.get("path") or "").replace("\\", "/")
        c = cat_of(rel)
        sel = int(r.get("sel_pages") or 0)
        tot[c]["books"] += 1
        tot[c]["pages"] += sel
        if rel in done_set or rel.split("/")[-1] in {d["rel"].split("/")[-1] for d in done}:
            don[c]["books"] += 1
            don[c]["pages"] += sel

    print(f"\n{'类别':<8}{'总书':>6}{'已完':>6}{'完成率':>8}{'总页':>10}{'已扫页':>10}")
    for c in sorted(tot, key=lambda x: -tot[x]["pages"]):
        t, d = tot[c], don[c]
        rate = d["books"] / max(t["books"], 1)
        print(f"{c:<8}{t['books']:>6}{d['books']:>6}{rate:>8.1%}{t['pages']:>10,}{d['pages']:>10,}")
    tp = sum(v["pages"] for v in tot.values())
    dp = sum(v["pages"] for v in don.values())
    tb = sum(v["books"] for v in tot.values())
    db = sum(v["books"] for v in don.values())
    print(f"{'合计':<8}{tb:>6}{db:>6}{db/max(tb,1):>8.1%}{tp:>10,}{dp:>10,}  → 页完成率 {dp/max(tp,1):.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
