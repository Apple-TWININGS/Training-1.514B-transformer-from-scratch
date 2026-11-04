"""看两件事：① 61 个重复组分别是什么 ② 「大模型/LLM」相关的书名有多少、是否相近。"""
from __future__ import annotations

import csv
import json
import pathlib
import re
from collections import defaultdict

BASE = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027")
PLAN = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261029\epdf_dedup_plan.json")


def core_title(name: str) -> str:
    """归一化书名。结尾的 -N / _N / (N) 视为**分卷号**，必须保留在键里。

    为什么：`2016-2023年清华大学912...答案-1.pdf ... -20.pdf` 是 20 个分卷，
    合起来才是一整套；并成一组后「留最全」会把其余 19 卷删掉。
    """
    vol = ""
    m = re.search(r"[-_ ](\d{1,3})(?:\.pdf)?$", name, re.I)
    if m:
        vol = "#" + m.group(1)
    s = name
    s = re.sub(r"\.pdf$", "", s, flags=re.I)
    s = re.sub(r"_?\d{12,}(_\d+)?", "", s)
    s = re.sub(r"(?i)z-lib(rary)?(\.org)?|libgen|epub", "", s)
    s = re.sub(r"(扫描版|清晰版|高清版|带笔记|带书签|完整版|修订版|原书|影印版|中文版|英文版|珍藏版)", "", s)
    s = re.sub(r"第\s*[0-9一二三四五六七八九十]+\s*版", "", s)
    s = re.sub(r"[\[\]【】()（）「」《》]", "", s)
    s = re.sub(r"[\s_\-—·．.,，:：]+", "", s)
    s = re.sub(r"\d+$", "", s)
    return (s.strip().lower() + vol)


def is_zh(n: str) -> bool:
    han = sum(1 for c in n if "\u4e00" <= c <= "\u9fff")
    return han >= max(2, len(n) * 0.2)


def main():
    pages = {}
    for r in csv.DictReader(open(BASE / "_pdf_split.csv", encoding="utf-8-sig", errors="replace")):
        try:
            pages[pathlib.Path(r["path"]).stem] = int(r.get("pages") or 0)
        except Exception:  # noqa: BLE001
            pass

    groups: dict[tuple, list] = defaultdict(list)
    for p in sorted(BASE.rglob("*.pdf")):
        groups[(core_title(p.stem), "zh" if is_zh(p.stem) else "en")].append(
            (pages.get(p.stem, 0), round(p.stat().st_size / 1e6, 1), p.name))

    dup = {k: v for k, v in groups.items() if len(v) > 1}
    print(f"=== 重复组 {len(dup)} 个（按组内本数排）===\n")
    for (t, lang), items in sorted(dup.items(), key=lambda kv: -len(kv[1]))[:18]:
        items.sort(key=lambda x: (-x[0], -x[1]))
        print(f"[{lang}] {t[:46]} · {len(items)} 本")
        for i, (pg, mb, nm) in enumerate(items):
            print(f"   {'留' if i == 0 else '删'} {pg:5d} 页 {mb:7.1f} MB  {nm[:56]}")
        print()

    print("=== 标题含「大模型 / LLM / GPT / Agent」的全部书 ===")
    hits = [(p.stem, pages.get(p.stem, 0)) for p in BASE.rglob("*.pdf")
            if re.search(r"大模型|LLM|GPT|Agent|AIGC|提示词|RAG", p.stem, re.I)]
    print(f"共 {len(hits)} 本：")
    for nm, pg in sorted(hits, key=lambda x: x[0])[:40]:
        print(f"   {pg:5d} 页  {nm[:74]}")


if __name__ == "__main__":
    main()
