#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""找出**近似重复**的书（同一个题库/讲义被反复收录）。

用户 2026-10-31：「0011_5、严蔚敏《数据结构》配套题库_271页.pdf、0013_6、严蔚敏《数据结构》
笔记和习题（详解_324页.pdf 这本书反复出现了 5-6 次」

为什么 md5 去重没抓到
--------------------
这些文件**不是同一份**：页数不同（271/322/324/306…）、来源不同（不同网站重新扫的），
但内容是同一本书的不同版本/题库。所以按「归一化书名」分组：
    · 去掉开头的序号与网页编号数字（`5、`、`0011_`、`_271页`）
    · 去掉修饰词（配套题库/笔记和习题/详解/精讲/真题/习题/答案/资料/页）
    · 合并空白与标点
剩下「严蔚敏《数据结构》」这样的核心名，同名组里只留**页数最多**的一本。

产物
----
    E:\\_transfer\\books_neardup.csv   每组：核心名 / 成员 / 保留 / 删除原因
"""
from __future__ import annotations

import csv
import pathlib
import re

AUDIT = pathlib.Path(r"E:\_transfer\books_audit.csv")
OUT = pathlib.Path(r"E:\_transfer\books_neardup.csv")

STRIP = re.compile(
    r"^\s*(?:\d{2,4}_)?\d{1,3}[、.\-_ ]*"          # 开头序号 0011_ / 5、 / 6.
    r"|_\d{2,4}页?"                                  # _271页
    r"|配套题库|笔记和习题|习题详解|课后题答案|真题解析|精讲|真题|习题|题库|答案|详解|讲义|资料|笔记"
    r"|第\s*\d+\s*版|\d{2,4}\s*页|（\s*）|\(\s*\)"
    r"|[\s，,。.、:：;；!！?？《》\"'（）()\-_\[\]【】]+"
)


def core(name: str) -> str:
    n = re.sub(r"\.pdf$", "", name, flags=re.I)
    n = STRIP.sub("", n)
    return n[:24]


def main() -> int:
    rows = [r for r in csv.DictReader(open(AUDIT, encoding="utf-8-sig"))
            if r["verdict"] in ("keep", "text_layer")]
    groups: dict[str, list[dict]] = {}
    for r in rows:
        p = pathlib.Path(r["source"])
        groups.setdefault(core(p.name), []).append(r)

    out, dups = [], 0
    for key, members in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if len(members) < 2:
            continue
        members.sort(key=lambda r: (-(int(r["pages"]) if r["pages"].isdigit() else 0),
                                    -pathlib.Path(r["source"]).stat().st_size))
        keep = members[0]
        print(f"== {key or '(空)'}  ×{len(members)}")
        for r in members:
            p = pathlib.Path(r["source"])
            mark = "保留" if r is keep else "删除"
            print(f"   {mark}  {r['pages']:>4}页  {p.stat().st_size / 1e6:6.1f} MB  {p.name[:56]}")
            out.append([key, p.name, r["pages"], round(p.stat().st_size / 1e6, 1), mark, str(p)])
            if r is not keep:
                dups += 1
    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["core", "file", "pages", "mb", "action", "source"])
        w.writerows(out)
    print(f"\n近似重复：{dups} 本待删 · 明细 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
