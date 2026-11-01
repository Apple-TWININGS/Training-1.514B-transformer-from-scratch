# -*- coding: utf-8 -*-
"""「胡言乱语」判据的不变量：乱码要挡掉，答错的通顺句子必须留下。

⚠️ 这份测试的重点不是 BAD 列表，是 GOOD 列表 —— 这把尺子的历史事故全是**误杀**：
   `\frac{分子}{分母}` 的 `}{`、`{"tool":"none","args":{}}` 的花括号、
   `<answer>` 的尖括号、`3-gram 出现 ≥3 次` 这条规则本身（实测误杀 352/1036 条）。
   每一条都是从真实落盘回答里抠出来的，动判据前先让它们过。
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from research.reply_quality import is_gibberish  # noqa: E402

BAD = [
    "先气下来再想他_-**可以受用，先停下}",
    "先去打 111，今天打 123，明天打 122，后天打 124",
    "好。好。好。好。好。好。好。好。好。好。",
    "}}}{{{|||^^^",
    #: 竖式推导掉进循环（真实落盘：qwen 算 96÷8 时把同样三行抄了四遍）
    "看 $96$ 的个位是 $6$，$8$ 能整除 $6$ 吗？$6 \\div 8 = 0$ 余 $6$。将 $9$ 移下来，变成 $96$。"
    "看 $96$ 的个位是 $6$，$8$ 能整除 $6$ 吗？$6 \\div 8 = 0$ 余 $6$。将 $9$ 移下来，变成 $96$。",
]
GOOD = [
    "先去吃点东西，去了就回。今晚早点睡。",
    "火锅。窗外下着，锅开着，肉一涮就好。",
    "不能，我可能会说错。",
    "现在打 120。",                      # 一个号码是正常回答
    "卢浮宫",
    "H₂O",                               # 化学式没有汉字，但不是乱码
    #: 带 LaTeX 分数的长答（`}{` 高频出现，曾经被判「解码残片」）
    "圆周率是无理数，因为它不能表示为 $\\pi = \\frac{分子}{分母}$ 的形式，"
    "其中分子与分母都是整数。所以它既不是有限小数，也不是循环小数。",
    #: 工具调用的 JSON（花括号占比极高，曾经被判「符号过多」）
    '{"tool":"none","args":{}}',
    '{"get_weather": {"city": "杭州"}}',
    #: 带壳的答案（尖括号，曾经被判「符号过多」）
    "<answer> 北京 </answer>",
    "<answer> 一天24小时。 </answer>",
]


def test_gibberish_is_caught():
    for s in BAD:
        ok, why = is_gibberish(s)
        assert ok, f"应该判成胡言乱语：{s!r}"
        assert why


def test_short_wrong_answers_survive():
    """答错但通顺的句子必须留档 —— 那是补课最有用的原料。"""
    for s in GOOD:
        assert not is_gibberish(s)[0], f"不该被当成乱码：{s!r}"
