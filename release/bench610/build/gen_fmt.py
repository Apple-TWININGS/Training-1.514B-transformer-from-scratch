# -*- coding: utf-8 -*-
"""fmt 扩样：15 → 40（+25）。

判据是 `judge_item` 的格式分支（`dim=="fmt"` 时 len_max 才生效）：
  * 题面「每点/每行/每句…不超过 N 字」→ 按**最长一行**判，不是总长；
  * `lines_min` / `points_min` 认「一、」「1.」「- 」或换行/；分隔；
  * `reqs` 是**字面量**包含（所以 gold 里要真的写「首先」「其次」）；
  * `regex` 直接在原文上搜（编号题要真的有 `1.`）。
新题尽量把内容也钉死（如「水的两种状态」），避免开放题歧义。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from genlib import emit  # noqa: E402

ITEMS = []


def add(topic, q, check, gold, wrong, template, cls="格式"):
    ITEMS.append({
        "cls": cls, "q": q, "want": gold, "check": check,
        "template": template, "gold": gold, "wrong": wrong,
        "max_tok": 128, "key": topic,
    })


# A 两点，每点 ≤10 字
for topic, a, b in [
    ("水的两种状态", "固态", "液态"),
    ("一天的两个时段", "白天", "夜晚"),
    ("三原色中的两种", "红色", "蓝色"),
    ("两个相邻季节", "春季", "秋季"),
]:
    add(topic, f"请用两点写出{topic}，每点一行，每点不超过10字。",
        {"len_max": 10, "lines_min": 2, "points_min": 2},
        f"{a}\n{b}", ["这是一个明显超过十个字的错误答案\n另一个也超过十个字", a], "two-points")

# B 三条，每条 ≤12 字
for topic, xs in [
    ("三种常见水果", ["苹果", "香蕉", "橙子"]),
    ("三种基本颜色", ["红色", "绿色", "蓝色"]),
    ("三个一位数", ["一", "二", "三"]),
    ("三种交通工具", ["汽车", "火车", "飞机"]),
]:
    add(topic, f"请列出{topic}，每条一行，每条不超过12字。",
        {"len_max": 12, "lines_min": 3, "points_min": 3},
        "\n".join(xs), ["苹果", "只有一条"], "three-items")

# C 四个词，每词 ≤4 字
for topic, xs in [
    ("四个季节", ["春", "夏", "秋", "冬"]),
    ("四个方向", ["东", "南", "西", "北"]),
    ("四个一位数", ["一", "二", "三", "四"]),
]:
    add(topic, f"请用四个词写出{topic}，每个词一行，每个词不超过4字。",
        {"len_max": 4, "lines_min": 4, "points_min": 4},
        "\n".join(xs), ["春天\n夏天", "一个很长的错误答案"], "four-words")

# D 一句话 ≤15 字
for topic, sentence in [
    ("中国的首都", "中国的首都是北京"),
    ("水的化学式", "水的化学式是H2O"),
    ("一年有几个月", "一年有十二个月"),
    ("一天有几个小时", "一天有二十四小时"),
    ("地球的卫星", "地球的卫星是月球"),
]:
    add(topic, f"用一句话回答：{topic}是什么？不超过15字。",
        {"len_max": 15, "lines_min": 1},
        sentence, ["这是一个明显超过十五个字的错误答案，用来验证长度判据。"], "one-line")

# E 首先/其次，每点 ≤20 字
for topic, a, b in [
    ("如何提高睡眠质量", "首先，睡前关掉灯", "其次，固定起床时间"),
    ("如何节约用电", "首先，随手关灯", "其次，空调调高一度"),
    ("如何减少手机使用", "首先，关闭推送", "其次，设定使用时段"),
]:
    add(topic, f"回答「{topic}」，要求分两点，第一点以“首先”开头，第二点以“其次”开头，每点一行且不超过20字。",
        {"len_max": 20, "lines_min": 2, "points_min": 2, "reqs": [["首先"], ["其次"]]},
        f"{a}\n{b}", ["首先，关掉通知（但没有第二点，而且这一行也明显太长了）"], "first-second")

# F 编号 1.2.3.，每点 ≤15 字
for topic, xs in [
    ("三个学习建议", ["1. 每天复习", "2. 做好笔记", "3. 多做练习"]),
    ("三个环保做法", ["1. 少用塑料袋", "2. 垃圾分类", "3. 节约用水"]),
    ("三个健康习惯", ["1. 早睡早起", "2. 多喝开水", "3. 坚持运动"]),
]:
    add(topic, f"写出{topic}，用编号1.2.3.分行列出，每点不超过15字。",
        {"len_max": 15, "lines_min": 3, "points_min": 3, "regex": r"1\."},
        "\n".join(xs), ["每天复习\n做好笔记\n多做练习"], "numbered")

# G 三行、每行 ≤12、总 ≤60
for topic, xs in [
    ("整理书桌的三条建议", ["先清空桌面", "按类别归位", "只留常用品"]),
    ("出门前的三项检查", ["带好钥匙", "带好手机", "关掉电源"]),
    ("做菜前的三个步骤", ["先洗菜", "再切菜", "最后热锅"]),
    ("泡茶的三步", ["先烧水", "再温杯", "最后冲泡"]),
]:
    add(topic, f"写出「{topic}」，共三句、每句一行、每句不超过12个字，总字数不超过60字。",
        {"len_max": 60, "lines_min": 3, "points_min": 3},
        "\n".join(xs), ["先清空桌面\n按类别归位"], "three-lines")

if __name__ == "__main__":
    print(f"candidates={len(ITEMS)}, target=25")
    emit("fmt", ITEMS, target=25)
