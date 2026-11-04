"""E 盘 PDF 去重：同书同语种只留「最权威/最全」的一本。

分组规则
--------
· 归一化标题：去掉 `(Z-Library)`、`z-lib.org`、`_202505050045_15239` 这类采集后缀、
  方括号书名号、`扫描版/清晰版/高清版/带笔记`、以及「第N版」（不同版次视为同一本书的不同版本）
· 语种：汉字占比 ≥20% 视为中文，否则英文（用户要求：中文留一本、英文留一本）
· 组内择优：**页数最多**（最全）→ 平手时取文件最大 → 再平手取文件名短的

只输出清单与统计，**不删除**；加 `--apply` 才真删。
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
from collections import defaultdict

BASE = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027")
OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261029\epdf_dedup_plan.json")


def page_map() -> dict[str, int]:
    p = BASE / "_pdf_split.csv"
    m = {}
    if p.is_file():
        for r in csv.DictReader(open(p, encoding="utf-8-sig", errors="replace")):
            try:
                m[pathlib.Path(r["path"]).stem] = int(r.get("pages") or 0)
            except Exception:  # noqa: BLE001
                pass
    return m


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


def is_zh(name: str) -> bool:
    han = sum(1 for c in name if "\u4e00" <= c <= "\u9fff")
    return han >= max(2, len(name) * 0.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--focus", default="大模型")
    a = ap.parse_args()

    pages = page_map()
    pdfs = sorted(BASE.rglob("*.pdf"))
    groups: dict[tuple[str, str], list] = defaultdict(list)
    for p in pdfs:
        key = (core_title(p.stem), "zh" if is_zh(p.stem) else "en")
        groups[key].append({"path": str(p), "name": p.name,
                            "mb": round(p.stat().st_size / 1e6, 2),
                            "pages": pages.get(p.stem, 0)})
    print(f"PDF {len(pdfs)} 个 → {len(groups)} 组（书名+语种）")

    keep, drop = [], []
    for (title, lang), items in groups.items():
        items.sort(key=lambda x: (-x["pages"], -x["mb"], len(x["name"])))
        keep.append(items[0])
        for it in items[1:]:
            it["dup_of"] = items[0]["name"]
            it["group"] = f"{title}·{lang}"
            drop.append(it)

    print(f"保留 {len(keep)} 本 · 可删 {len(drop)} 本 "
          f"（{sum(d['mb'] for d in drop)/1024:.2f} GB）")
    multi = [(t, l, len(v)) for (t, l), v in groups.items() if len(v) > 1]
    print(f"有重复的组 {len(multi)} 个 · 其中 ≥3 本 {sum(1 for _t, _l, n in multi if n >= 3)} 个\n")

    print(f"=== 重点：标题含「{a.focus}」的组 ===")
    shown = 0
    for (title, lang), items in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if a.focus not in title or len(items) < 2:
            continue
        items.sort(key=lambda x: (-x["pages"], -x["mb"]))
        print(f"  [{lang}] {title[:44]}  {len(items)} 本")
        for i, it in enumerate(items):
            mark = "留" if i == 0 else "删"
            print(f"     {mark}  {it['pages']:5d} 页 · {it['mb']:7.1f} MB · {it['name'][:58]}")
        shown += 1
        if shown >= 12:
            break
    if shown == 0:
        print("  （没有 ≥2 本的组）")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"pdfs": len(pdfs), "groups": len(groups),
                               "keep": len(keep), "drop": len(drop),
                               "drop_mb": round(sum(d["mb"] for d in drop), 1),
                               "drop_items": sorted(drop, key=lambda x: -x["mb"])[:800]},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n清单写出 {OUT}")
    if not a.apply:
        print("（dry-run，未删除；加 --apply 执行）")
        return 0
    n = 0
    for d in drop:
        try:
            pathlib.Path(d["path"]).unlink()
            n += 1
        except OSError:
            pass
    print(f"已删除 {n}/{len(drop)} 个")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
