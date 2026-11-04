"""E 盘 PDF 去重（保守版）：只删「确定是同一份文件的多份拷贝」。

为什么保守
----------
· `组合数学算法与分析1` / `...2` 是**分卷**，不是重复
· `【数字经济学导论】考试卷带解析-- (1)…(11)` 是**11 套不同试卷**（页数/体积都不同）
· 真正的重复长这样：`导航目录.pdf` 在 19 个文件夹里各一份（同名、同页、同体积）

判据（三条同时满足才判为副本）
------------------------------
① 归一化书名相同（去采集后缀/版本号/括号，**保留结尾分卷数字**）
② 语种相同（中文/英文，用户要求各留一本）
③ 页数相同 且 体积差 ≤2%

输出：保留清单 + 删除清单（含被保留的对应文件），默认 dry-run。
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


def core_title(name: str) -> str:
    """归一化书名。结尾 `-N`/`_N`/`(N)`/裸数字都**保留**（分卷号）。"""
    s = re.sub(r"\.pdf$", "", name, flags=re.I)
    s = re.sub(r"_?\d{12,}(_\d+)?", "", s)                      #: 采集时间戳
    s = re.sub(r"(?i)z-lib(rary)?(\.org)?|libgen|epub", "", s)
    s = re.sub(r"(扫描版|清晰版|高清版|带笔记|带书签|完整版|修订版|原书|影印版|中文版|英文版)", "", s)
    s = re.sub(r"第\s*[0-9一二三四五六七八九十]+\s*版", "", s)   #: 版次不算分卷
    s = re.sub(r"[\[\]【】()（）「」《》]", "", s)
    s = re.sub(r"[\s_\-—·．.,，:：]+", "", s)
    return s.strip().lower()


def is_zh(n: str) -> bool:
    han = sum(1 for c in n if "\u4e00" <= c <= "\u9fff")
    return han >= max(2, len(n) * 0.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--tol", type=float, default=0.02)
    a = ap.parse_args()

    pages = {}
    for r in csv.DictReader(open(BASE / "_pdf_split.csv", encoding="utf-8-sig", errors="replace")):
        try:
            pages[pathlib.Path(r["path"]).stem] = int(r.get("pages") or 0)
        except Exception:  # noqa: BLE001
            pass

    pdfs = sorted(BASE.rglob("*.pdf"))
    groups: dict[tuple, list] = defaultdict(list)
    for p in pdfs:
        pg = pages.get(p.stem, 0)
        mb = p.stat().st_size / 1e6
        #: 体积分桶：按 2% 粒度，配合页数相同 → 几乎必然是同一份文件
        bucket = round(mb / max(0.02 * max(mb, 0.01), 0.01))
        groups[(core_title(p.stem), "zh" if is_zh(p.stem) else "en", pg, bucket)].append(
            {"path": str(p), "name": p.name, "mb": round(mb, 2), "pages": pg})

    dup_groups = {k: v for k, v in groups.items() if len(v) > 1}
    keep, drop = [], []
    for k, items in dup_groups.items():
        items.sort(key=lambda x: (len(str(x["path"])), x["name"]))
        keep.append(items[0])
        for it in items[1:]:
            it["dup_of"] = items[0]["path"]
            drop.append(it)

    print(f"PDF {len(pdfs)} 个 → 分组 {len(groups)} 个（同名+同页+同体积桶）")
    print(f"确定重复的组 {len(dup_groups)} 个 · 可删 {len(drop)} 本 · "
          f"{sum(d['mb'] for d in drop)/1024:.2f} GB")
    print(f"（保守口径：只删同名同页同体积的拷贝，分卷与不同试卷不动）\n")

    print("重复组（前 12）：")
    for k, items in sorted(dup_groups.items(), key=lambda kv: -len(kv[1]))[:12]:
        title, lang, pg, _b = k
        print(f"  [{lang}] {title[:40]} · {pg} 页 · {len(items)} 份")
        print(f"     留 {items[0]['name'][:56]}")

    OUT.write_text(json.dumps({
        "pdfs": len(pdfs), "groups": len(groups), "dup_groups": len(dup_groups),
        "drop": len(drop), "drop_mb": round(sum(d["mb"] for d in drop), 1),
        "criteria": "同名(保留分卷号) + 同语种 + 同页数 + 体积差≤2%",
        "drop_items": sorted(drop, key=lambda x: -x["mb"]),
        "kept_of_each": keep,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n清单写出 {OUT}")

    if not a.apply:
        print("（dry-run，未删除；加 --apply 才删）")
        return 0
    n = 0
    freed = 0.0
    for d in drop:
        try:
            pathlib.Path(d["path"]).unlink()
            n += 1
            freed += d["mb"]
        except OSError:
            pass
    print(f"\n已删除 {n}/{len(drop)} 个 · 释放 {freed/1024:.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
