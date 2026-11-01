"""在现有 SFT 数据里搜「北京城市知识 / 清华 / 路线」类关键词，看已经做过多少。

搜索对象：小模型语料/out 下所有 sft-*.json（按原文匹配，不解析 JSON，快）
"""
from __future__ import annotations

import pathlib

D = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\小模型语料\out")
KEYS = ["清华", "食堂", "中关村", "三里屯", "五道口", "贵系", "计算机系", "课程",
        "地铁", "打车", "路线", "公交", "换乘", "北京", "海淀", "朝阳", "景点", "大学"]


def main():
    files = sorted(D.glob("sft-*.json"))
    print(f"{len(files)} 个文件\n")
    tot = {k: 0 for k in KEYS}
    per = {}
    for p in files:
        try:
            t = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:  # noqa: BLE001
            continue
        row = {}
        for k in KEYS:
            c = t.count(k)
            tot[k] += c
            if c:
                row[k] = c
        if row:
            per[p.name] = row
    print(f"{'关键词':10s}{'总出现次数':>10s}  出现在几个文件")
    for k in KEYS:
        nfiles = sum(1 for r in per.values() if k in r)
        print(f"  {k:10s}{tot[k]:>10,}{nfiles:>10d}")
    print("\n命中文件（按总次数前 8）：")
    for name, row in sorted(per.items(), key=lambda kv: -sum(kv[1].values()))[:8]:
        top3 = sorted(row.items(), key=lambda kv: -kv[1])[:3]
        print(f"  {name:30s} {sum(row.values()):>8,} 条命中 · 主要：{top3}")


if __name__ == "__main__":
    raise SystemExit(main() or 0)
