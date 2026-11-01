"""看现有 SFT 里有没有「报错→修复」类样本（subject=pitfall/instr 等），并统计相关词频。

如果 `pitfall` 里其实是「常见坑」而不是「报错定位修复」，那模型给废话就是必然的——
它没有可检索的模式，只能拼凑通用措辞。
"""
from __future__ import annotations

import json
import pathlib
import re

D = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\小模型语料\out")
FILE = D / "sft-qa5-r23.json"          #: 取最新一轮看现状
KEYS = ["段错误", "Segmentation fault", "野指针", "内存泄漏", "Valgrind",
        "gdb", "core dump", "malloc", "free", "缺页", "TLB", "编译错误",
        "undefined reference", "segfault", "stack overflow", "assert"]


def main():
    if not FILE.is_file():
        print("没有 r23")
        return
    d = json.loads(FILE.read_text(encoding="utf-8"))
    items = d.get("sft") or []
    print(f"{FILE.name}: {len(items):,} 条")

    #: subject 分布
    from collections import Counter
    c = Counter(str(x.get("subject")) for x in items)
    print("subject 分布:", dict(c.most_common(12)))

    #: pitfall 样本抽样
    pit = [x for x in items if str(x.get("subject")) == "pitfall"]
    print(f"\npitfall {len(pit):,} 条，抽样 4 条：")
    for x in pit[:4]:
        print("  Q:", str(x.get("prompt"))[:110].replace("\n", " "))
        print("  A:", str(x.get("answer"))[:150].replace("\n", " "))
        print()

    #: 报错类关键词命中
    blob = "\n".join((str(x.get("prompt", "")) + "\n" + str(x.get("answer", ""))) for x in items)
    print("报错/调试类关键词命中：")
    for k in KEYS:
        n = blob.count(k)
        if n:
            print(f"  {k:22s} {n:>5d}")


if __name__ == "__main__":
    main()
