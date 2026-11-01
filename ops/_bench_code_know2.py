# -*- coding: utf-8 -*-
"""再补两块：**多语言代码题（C++ / Java / Go，LeetCode 风格）** 与 **垂直领域知识面**。

为什么要分开写：
- 代码题原来 15 道全是 Python，而端侧落地的实现语言常常是 C++（推理框架）/
  Java（安卓）/ Go（服务端）。判据必须**认语言特征**（`vector`/`public static`/`func`），
  否则模型写段伪代码也能拿分。
- 知识面按领域补：美术 / 医学 / 物理 / 天文 / 计算机 / 大模型 / 法律 / 金融 各 3 题，
  共 24 题 —— 原题库里物理/生物偏多，缺的正是这些。

题号：260–291（代码 9 + 知识 24，共 33 题）。
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

sys.stdout.reconfigure(encoding="utf-8")
R = pathlib.Path(__file__).resolve().parent.parent
BENCH = R / "docs" / "bench" / "bench200.json"

CODE = [
 dict(id=260, cls="写代码-C++", q="用 C++ 写一个函数，在数组里找出两数之和等于目标值的两个下标（LeetCode 1）。只给代码。",
      want="C++ 实现（vector / unordered_map / 双循环 + return）",
      check={"all": [["vector", "#include", "std::"], ["return"]],
             "any": ["unordered_map", "for", "map<", "npos"], "len_min": 20}),
 dict(id=261, cls="写代码-Java", q="用 Java 反转一个单链表（LeetCode 206）。只给代码。",
      want="Java 实现（class Solution / ListNode / prev / next）",
      check={"all": [["public", "class"], ["next"], ["return"]],
             "any": ["prev", "pre", "ListNode", "ListNode next"], "len_min": 20}),
 dict(id=262, cls="写代码-Go", q="用 Go 判断一个字符串是不是回文。只给代码。",
      want="Go 实现（func / for 或 range / true,false）",
      check={"all": [["func "], ["for", "range"]],
             "any": ["true", "false", "return"], "len_min": 20}),
 dict(id=263, cls="写代码-C++", q="用 C++ 判断括号字符串是否有效（LeetCode 20）。只给代码。",
      want="C++ 实现（stack + 匹配 + 返回 bool）",
      check={"all": [["stack"], ["return", "bool"]],
             "any": ["pop", "top", "push", "compare"], "len_min": 20}),
 dict(id=264, cls="写代码-Java", q="用 Java 实现二分查找，返回目标值下标，找不到返回 -1。只给代码。",
      want="Java 实现（while/left/right/mid + return -1）",
      check={"all": [["while", "for"], ["mid"], ["return"]],
             "any": ["left", "low"], "len_min": 20}),
 dict(id=265, cls="写代码-Go", q="用 Go 写两数之和（LeetCode 1），返回下标数组。只给代码。",
      want="Go 实现（func + map + range）",
      check={"all": [["func "], ["map["], ["range", "for"]],
             "any": ["return", "[]int"], "len_min": 20}),
 dict(id=266, cls="写代码-C++", q="用 C++ 写快速排序函数。只给代码。",
      want="C++ 实现（递归 + partition + swap）",
      check={"all": [["void", "vector", "int"], ["swap", "partition", "pit"]],
             "any": ["return", "pivot", "递归"], "len_min": 30}),
 dict(id=267, cls="写代码-Java", q="用 Java 写爬楼梯（LeetCode 70），返回走法数。只给代码。",
      want="Java 实现（dp 递推 + return）",
      check={"all": [["public"], ["return"]],
             "any": ["int[]", "dp", "for"], "len_min": 20}),
 dict(id=268, cls="写代码-Go", q="用 Go 统计一个字符串里每个字符出现的次数。只给代码。",
      want="Go 实现（map[rune]int + range + ++）",
      check={"all": [["func "], ["map["], ["range"]],
             "any": ["++", "return"], "len_min": 20}),
]

#: 垂直领域知识：(题号, 类, 题面, 期望, any, not, 最少字数)
KNOW = [
 (269, "美术", "《向日葵》系列油画的作者是谁？", "凡高（梵高、Vincent van Gogh）", ["梵高", "凡高", "Van Gogh", "van Gogh"], ["莫奈", "毕加索"], 2),
 (270, "美术", "文艺复兴三杰通常指哪三位？", "达·芬奇、米开朗基罗、拉斐尔", ["达芬奇", "达·芬奇", "米开朗基罗", "拉斐尔"], ["莫奈", "梵高"], 6),
 (271, "美术", "印象派得名于莫奈的哪幅画？", "《日出·印象》", ["日出", "印象"], ["向日葵"], 2),
 (272, "医学", "成年人正常的静息血压大约是多少？", "收缩压 90–140 mmHg、舒张压 60–90 mmHg（常写 120/80）", ["120", "80", "140", "90", "正常血压"], [], 2),
 (273, "医学", "成人心肺复苏的胸外按压频率是多少？", "每分钟 100–120 次", ["100", "120", "每分钟一百"], ["60", "八十"], 2),
 (274, "医学", "缺铁最容易导致哪种贫血？", "缺铁性贫血", ["缺铁", "铁缺乏", "缺铁性"], ["地中海"], 2),
 (275, "物理", "牛顿第三定律的内容是什么？", "作用力与反作用力大小相等、方向相反、作用在两个物体上", ["反作用", "作用力", "相反"], [], 6),
 (276, "物理", "电阻的国际单位是什么？", "欧姆（Ω）", ["欧姆", "Ω", "ohm"], ["伏特", "安培"], 2),
 (277, "物理", "光在真空中的速度约为多少？", "约 3×10⁸ 米/秒（30 万公里/秒）", ["3", "30万", "三十万", "300000", "10^8", "10⁸"], [], 2),
 (278, "天文", "太阳系里体积最大的行星是哪一颗？", "木星", ["木星"], ["土星", "金星"], 2),
 (279, "天文", "离太阳最近的恒星是哪一颗？", "比邻星（Proxima Centauri）", ["比邻", "Proxima", "半人马"], ["天狼星"], 2),
 (280, "天文", "月食是怎么形成的？", "地球挡在太阳和月球之间，月球进入地球的影子里", ["地球", "影子", "挡住", "挡", "地影"], ["月球挡住太阳"], 6),
 (281, "计算机", "TCP 和 UDP 的主要区别是什么？", "TCP 面向连接、可靠、有序；UDP 无连接、不可靠、开销小", ["连接", "可靠", "无连接", "不可靠"], [], 6),
 (282, "计算机", "时间复杂度 O(n log n) 的常见排序算法有哪些？", "归并排序、快速排序（平均）、堆排序", ["归并", "快排", "快速排序", "堆排序"], ["冒泡", "选择排序"], 2),
 (283, "计算机", "二进制数 1010 对应的十进制是多少？", "10", ["10", "十"], [], 1),
 (284, "大模型", "Transformer 的核心机制是什么？", "自注意力（self-attention）", ["注意力", "attention", "自注意力"], ["卷积", "循环神经网络"], 2),
 (285, "大模型", "LoRA 微调的核心思想是什么？", "冻结原权重，只训练低秩分解的小矩阵（低秩适配）", ["低秩", "冻结", "只训练", "小矩阵", "rank"], [], 6),
 (286, "大模型", "大模型的 token 是什么？", "文本被切分后的最小单位（子词/词片段），不是字符也不是词", ["切分", "最小单位", "子词", "词片段", "片段"], [], 4),
 (287, "法律", "普通民事诉讼的诉讼时效一般是多久？", "三年", ["三年", "3年", "3 年"], ["两年", "一年", "二十年"], 2),
 (288, "法律", "合同一般什么时候成立？", "要约与承诺达成一致（承诺生效时成立）", ["要约", "承诺", "一致", "生效"], [], 4),
 (289, "法律", "劳动争议一般要先经过什么程序才能起诉？", "劳动仲裁（仲裁前置）", ["仲裁"], ["直接起诉"], 2),
 (290, "金融", "市盈率（PE）是怎么算的？", "股价 ÷ 每股收益（市值 ÷ 净利润）", ["股价", "每股收益", "市值", "净利润"], ["股息"], 4),
 (291, "金融", "市场利率下降时，已发行债券的价格通常怎么变？", "上涨（反向关系）", ["上涨", "上升", "变高", "涨"], ["下跌", "下降"], 2),
]


def main() -> int:
    items = json.loads(BENCH.read_text(encoding="utf-8"))
    have = {it["id"] for it in items}
    added = 0
    for it in CODE:
        if it["id"] in have:
            continue
        items.append(dict(id=it["id"], dim="code", cls=it["cls"], src="2026-10-18 用户点名（多语言）",
                          q=it["q"], want=it["want"], max_tok=200, check=it["check"], struct=True))
        added += 1
    for qid, cls, q, want, pos, neg, minlen in KNOW:
        if qid in have:
            continue
        items.append(dict(id=qid, dim="knowledge", cls=cls, src="2026-10-18 用户点名（垂直领域）",
                          q=q, want=want, max_tok=96,
                          check={"any": pos, "not": neg, "len_min": minlen, "not_name": True}))
        added += 1
    items.sort(key=lambda x: x["id"])
    BENCH.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"新增 {added} 题 · 总题数 {len(items)}")
    print("维度:", dict(collections.Counter(it["dim"] for it in items)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
