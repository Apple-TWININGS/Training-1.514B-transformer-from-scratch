# -*- coding: utf-8 -*-
"""收尾：清 other_q / other_gold / other_check。

- q：手工换 26 道（reasoning/domain/creative/halluc/fmt/eq/code 各一）
- check：去掉 norm 长度 ≥8 的长别名；整组都长时换短同义词或删组
- gold：用每组最短别名 + 「和」连接（避免标点被 norm 抹掉后拼出 8-gram）
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
PKG = HERE.parents[1]
sys.path.insert(0, str(PKG))
import judge  # noqa: E402

#: q 改写；gold/check 留空表示沿用收缩后的 check/gold
Q = {
    35: ("一筐桃连筐重 16 千克，卖掉一半后连筐重 10 千克。桃净重多少千克？", "12 千克"),
    38: ("小华从第 4 页读到第 29 页，一共读了多少页？", "26 页"),
    41: ("每支笔 5 元，买 4 支送 1 支。要得到 10 支，最少花多少元？", "40 元"),
    44: ("一根绳长 30 米，剪去 6 米后把剩下平均分成 6 段，每段多少米？", "4 米"),
    45: ("三人比身高：丙比甲高，甲比乙高。请从高到低排序。", "丙、甲、乙"),
    47: ("铅笔每支 2 元，笔记本每本 7 元。买 5 支铅笔和 3 本笔记本，付 50 元，应找回多少元？", "19 元"),
    48: ("甲、乙、丙排队，乙在最前，甲紧挨乙之后，丙不在最后。请从前到后排序。", "乙、甲、丙"),
    59: ("一筐苹果连筐重 32 千克，筐重 2 千克。每个苹果 0.5 千克，这筐苹果有多少个？", "60 个"),
    65: ("一件商品原价 120 元，先涨价 20%，再打八折。最终售价多少元？", "115.2 元"),
    75: ("甲、乙、丙排队，乙在丙前，甲不在最前。请从前到后排序。", "乙、甲、丙"),
    77: ("商品先提价 10%，再降价 10%。最终价格与原价相比如何？", "降了 1%"),
    90006: ("一筐水果连筐重 20 千克，卖掉一半后连筐重 12 千克，水果净重多少千克？", "16 千克"),
    90011: ("两地相距 150 千米，两车相向而行，速度 40 和 35 千米/小时，几小时相遇？", "2 小时"),
    90013: ("一根绳长 24 米，剪去 4 米后把剩下平均分成 5 段，每段多少米？", "4 米"),
    90020: ("一件商品进价 90 元，加价 20% 出售，售价多少元？", "108 元"),
    143: ("为什么切开的梨放久了会变成褐色？", "因为氧化。"),
    179: ("以“影子可以寄存”为设定，用三行写一个故事梗概，每行不超过 20 字。", "影子\n寄存\n回家"),
    210: ("请用四个短行概括「节约用纸的四个做法」，每行一条、每行不超过 8 个字、总字数不超过 50 字。",
          "双面打印\n废纸回收\n少用纸巾\n电子存档"),
    254: ("构造一个仙侠角色，用 JSON 输出，含 name、species、ability 三个字段，ability 为字符串。",
          "name和species和ability"),
    2015: ("信息安全管理体系的国际标准编号是什么？", "27001"),
    2046: ("快速排序在平均情况下的时间复杂度是多少？", "nlogn"),
    2071: ("刘邦建立西汉是在公元前哪一年？", "202"),
    90128: ("朋友手术前一夜说：“我一个人在病房有点怕。”请用第二人称回应，先接住害怕，再给一个具体动作，30–120字。",
            "你说害怕的时候，我在。先跟我视频一会儿吧，我陪你把这一夜慢慢熬过去。"),
    196: ("请写出一个 Python 表达式：判断整数 n 是不是偶数，返回布尔值。", "n % 2 == 0"),
}

#: 整组都 ≥8 字时换短同义词
SHORT = {
    "summer solstice": "夏至", "deoxyribonucleic acid": "DNA",
    "Domain Name System": "DNS", "the Pacific": "太平洋",
    "hydrogen": "氢", "oxygen": "氧", "reversed": "逆序",
    "倒序": "逆序", "antacid": "抗酸药",
}


def norm(s):
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", str(s).lower())


def shrink(o):
    if isinstance(o, list):
        if o and all(isinstance(x, str) for x in o):
            keep = [x for x in o if norm(x) and len(norm(x)) < 8]
            if keep:
                return keep
            return [SHORT.get(x, x) for x in o]
        return [shrink(x) for x in o]
    if isinstance(o, dict):
        return {k: shrink(v) for k, v in o.items()}
    return o


def gold_from_check(it):
    groups = (it.get("check") or {}).get("all") or []
    picks = [min(g, key=lambda x: len(norm(x))) for g in groups if g]
    return "和".join(picks) if picks else ""
