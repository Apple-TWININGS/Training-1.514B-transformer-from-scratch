# -*- coding: utf-8 -*-
"""盘点代码类 SFT 数据：条数、格式、任务类型覆盖，判断要补什么。"""
import json
import pathlib
import re
from collections import Counter

P = pathlib.Path("/root/autodl-tmp/sft/pair_v9_clean5.json")
d = json.loads(P.read_text(encoding="utf-8"))
it = d["sft"] if isinstance(d, dict) else d

TAGS = ("code_impl", "code", "code_zh", "debug", "code_sft", "tool_call")
rows = [x for x in it if x.get("tag") in TAGS]
print("代码类合计 %d 条（%.2f%%）" % (len(rows), 100 * len(rows) / len(it)))
for k, v in Counter(x["tag"] for x in rows).most_common():
    print("  %-14s %d" % (k, v))

#: 任务类型判定
DIM = {
    "写函数/实现": r"写一?个|实现|编写|def |class ",
    "解释代码": r"解释|这段代码|这行|是什么意思|作用",
    "找 bug/修复": r"bug|错误|报错|异常|修复|为什么(不)?能|调试",
    "改/重构": r"重构|优化|改写|改成|改进",
    "测试": r"测试|单元测试|pytest|断言|test_",
    "SQL": r"SELECT|INSERT|UPDATE|JOIN|sql",
    "算法/复杂度": r"复杂度|时间复杂度|算法|排序|递归",
    "语言对比/概念": r"区别|对比|vs|原理|机制",
}
print("\n任务类型覆盖：")
for name, pat in DIM.items():
    n = sum(1 for x in rows if re.search(pat, str(x.get("prompt", "")) + str(x.get("answer", "")),
                                         re.I))
    print("  %-14s %5d 条  %s" % (name, n, "⚠️ 偏少" if n < 500 else ""))

#: 语言覆盖
LANG = {"Python": r"python|def |import ", "JS/TS": r"javascript|typescript|const |=>",
        "Java": r"java\b|public static", "C/C++": r"#include|printf|c\+\+|std::",
        "Go": r"func |package main", "SQL": r"SELECT .*FROM", "Shell": r"bash|shell|\$\(",
        "Rust": r"fn main|let mut"}
print("\n语言覆盖：")
for name, pat in LANG.items():
    n = sum(1 for x in rows if re.search(pat, str(x.get("prompt", "")) + str(x.get("answer", "")),
                                         re.I))
    print("  %-10s %5d 条  %s" % (name, n, "⚠️ 偏少" if n < 300 else ""))

print("\n=== 抽样 4 条 ===")
for x in rows[:4]:
    print("-" * 66)
    print("  [%s] P: %s" % (x["tag"], str(x.get("prompt", "")).replace("\n", " ")[:140]))
    print("       A: %s" % str(x.get("answer", "")).replace("\n", " ")[:160])
