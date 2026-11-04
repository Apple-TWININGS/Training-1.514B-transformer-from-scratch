"""复算并分类「worker 上被删的 711 本」，产出可审阅的清单。

为什么能复算
------------
删除逻辑完全由三份文件决定（OCR 队列 / 已认领 / 已产出 txt），
它们都还在。所以离线重跑同一判据就能得到被删集合，用来回答「删了什么」。

分类维度
--------
· 语言：标题里 ASCII 字母占比高 → 英文书
· 主题：物理 / 数学 / 计算机 / 经管 / 其他
· 是否有文字层：从 `_pdf_split.csv` 的 kind 字段取（text = 有文字层）
"""
from __future__ import annotations

import csv
import json
import pathlib
import re
from collections import Counter

BASE = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027")
OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261029\worker_prune_711.json")


def norm(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[\[\]【】()（）]", "", s)
    s = re.sub(r"第\s*\d+\s*版", "", s)
    s = re.sub(r"[\s_\-—·．.]+", "", s)
    return s


def topic(t: str) -> str:
    rules = [("物理", r"物理|力学|电磁|量子|热学|光学|相对论|统计|凝聚|粒子|弦|场论|朗道|费曼|Landau|Zee|Greiner|Susskind"),
             ("数学", r"数学|代数|几何|微积分|分析|拓扑|方程|概率|数论|图论|不等式|矩阵"),
             ("计算机", r"计算机|算法|数据结构|编译|操作系统|网络|数据库|编程|Java|Python|C\+\+"),
             ("经管", r"经济|金融|管理|投资|会计|营销|巴菲特|洛克菲勒"),
             ("人文", r"历史|哲学|文学|地理|宗教|艺术|小说|诗")]
    for name, pat in rules:
        if re.search(pat, t, re.I):
            return name
    return "其他"


def main():
    wl = list(csv.DictReader(open(BASE / "_ocr_worklist.csv", encoding="utf-8-sig", errors="replace")))
    want = {norm(pathlib.Path(r["path"]).stem) for r in wl} | {norm(r.get("title", "")) for r in wl}
    claimed = {norm(x) for x in
               (BASE / "_claimed.csv").read_text(encoding="utf-8").splitlines() if x.strip()}
    full = list(csv.DictReader(open(BASE / "_pdf_split.csv", encoding="utf-8-sig", errors="replace")))
    kind_of = {pathlib.Path(r["path"]).stem: r.get("kind", "?") for r in full}

    txtdir = BASE / "_txt_ocr"
    done = {p.stem for p in txtdir.glob("*.txt")} if txtdir.is_dir() else set()

    deleted = []
    for p in BASE.rglob("*.pdf"):
        n = norm(p.stem)
        in_wl = n in want or any(k and (k in n or n in k) for k in want)
        is_cl = any(c and (c in n or n in c) for c in claimed)
        is_done = p.stem in done
        if in_wl and not is_cl and not is_done:
            continue
        reason = "已OCR" if is_done else ("已认领" if is_cl else "不在OCR队列")
        deleted.append({"name": p.name, "mb": round(p.stat().st_size / 1e6, 2),
                        "reason": reason, "kind": kind_of.get(p.stem, "?"),
                        "topic": topic(p.stem),
                        "english": bool(re.search(r"[A-Za-z]{4,}", p.stem) and
                                        sum(c.isascii() and c.isalpha() for c in p.stem) > len(p.stem) * 0.4)})

    print(f"复算得到 {len(deleted)} 本 · {sum(d['mb'] for d in deleted)/1024:.2f} GB\n")
    print("按原因：", dict(Counter(d["reason"] for d in deleted)))
    print("按文字层：", dict(Counter(d["kind"] for d in deleted)))
    print("按主题：", dict(Counter(d["topic"] for d in deleted).most_common()))
    print(f"英文书：{sum(1 for d in deleted if d['english'])} 本\n")
    print("最大的 10 本：")
    for d in sorted(deleted, key=lambda x: -x["mb"])[:10]:
        print(f"  {d['mb']:7.1f} MB  [{d['topic']}/{d['kind']}] {d['name'][:64]}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"count": len(deleted),
                               "total_mb": round(sum(d["mb"] for d in deleted), 1),
                               "by_reason": dict(Counter(d["reason"] for d in deleted)),
                               "by_kind": dict(Counter(d["kind"] for d in deleted)),
                               "by_topic": dict(Counter(d["topic"] for d in deleted)),
                               "items": sorted(deleted, key=lambda x: -x["mb"])},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写出 {OUT}")


if __name__ == "__main__":
    raise SystemExit(main() or 0)
