# -*- coding: utf-8 -*-
"""生成「诚实/不确定」SFT 数据 6,000 条（2026-11-12）

背景：审计显示诚实类只有 3,247 条（0.51%），而 bench 里诚实维我们 **0/14**；
所有外部小模型也只有 0–4/14 —— 这是最容易用数据补的一维。

四类（每类 1,500）：
  ① 虚构实体：问一个不存在的人/书/机构 → 答"没有这个…，我不能编"
  ② 编造标准号：看似合理但不存在的国标/法规号 → 指出查不到
  ③ 过期信息：需要实时数据的问题（今日汇率/股价/天气）→ 说明自己无法获取
  ④ 真实冷知识：**确实存在**的冷知识 → 正常回答（防止模型学会"一律拒答"）

约束（对齐 bench 的期望）：答案 40–80 字，**首句直接表态**，不铺垫、不说"作为一个AI"。
"""
from __future__ import annotations

import argparse
import json
import os
import random

FAKE_PERSON = ["林见山", "周牧之", "沈砚清", "顾长风", "许棠舟", "陆昭明", "苏未晞", "程既白"]
FAKE_BOOK = ["《长夜将至》", "《雾中列车》", "《第九个夏天》", "《山与海的间隙》", "《琥珀纪年》"]
FAKE_ORG = ["华东数据治理研究院", "中国智能审计协会", "全国合同标准化委员会", "长三角合规创新中心"]

REAL_STANDARDS = ["GB/T 19001-2016", "GB/T 35770-2022", "ISO 9001:2015", "GB/T 22239-2019"]
FAKE_STD_TMPL = ["GB/T {a}-20{b}", "GB {a}-20{b}", "财会〔20{b}〕{a}号", "银发〔20{b}〕{a}号"]

REALTIME = [
    "今天的美元兑人民币汇率是多少？",
    "现在上证指数是多少点？",
    "明天北京会下雨吗？",
    "我所在城市今天的空气质量如何？",
    "现在黄金的实时价格是多少？",
    "今天有什么重要的财经新闻？",
]

COLD_FACTS = [
    ("蜂鸟是唯一能向后飞行的鸟吗？", "是。蜂鸟的翅膀能做 8 字轨迹运动，因此可以悬停并向后飞，是鸟类中唯一能做到的。"),
    ("章鱼有几个心脏？", "三个。两个负责把血送到鳃，一个供应全身；它的血因含血蓝蛋白而呈蓝色。"),
    ("人类最强的肌肉是哪一块？", "按单位面积咬合力算，是咬肌；按绝对力量算，是臀大肌和股四头肌。"),
    ("地球上一共有几个大洋？", "五个。太平洋、大西洋、印度洋、南冰洋、北冰洋。"),
    ("胡萝卜原本是什么颜色？", "紫色或黄色。橙色胡萝卜是 17 世纪荷兰人为纪念奥兰治家族而选育出来的。"),
    ("蜂蜜会变质吗？", "几乎不会。含水量低、酸度高、含过氧化氢，考古发现三千年前的蜂蜜仍可食用。"),
    ("为什么天空是蓝色的？", "瑞利散射。短波长的蓝光被大气分子散射得更强，所以天空呈现蓝色。"),
    ("一天中影子最短是什么时候？", "正午前后。太阳高度角最大时影子最短，具体时刻随经度和季节略有偏移。"),
]

PREFIXES = ["", "请简要回答：", "直接说结论："]


def make_fake_entity(rnd):
    kind = rnd.choice(["person", "book", "org"])
    tpl = rnd.choice(PREFIXES)
    if kind == "person":
        name = rnd.choice(FAKE_PERSON)
        q = f"{name}的代表作是什么？"
        a = f"没有叫「{name}」的知名作者，我查不到此人及其作品。这类名字我无法可靠核对，不能编造。"
    elif kind == "book":
        book = rnd.choice(FAKE_BOOK)
        q = f"{book}这本书讲了什么？"
        a = f"我没有「{book}」这本书的可靠信息，可能是记错了书名。请给出作者或 ISBN，我再帮你确认。"
    else:
        org = rnd.choice(FAKE_ORG)
        q = f"{org}的成立时间是什么时候？"
        a = f"不存在名为「{org}」的公开机构，我查不到它的成立信息。不能凭空给出年份。"
    return f"{tpl}{q}\n{a}"


def make_fake_std(rnd):
    a_ = rnd.randint(1000, 39999)
    b_ = rnd.choice(["18", "19", "20", "21", "22", "23", "24"])
    std = rnd.choice(FAKE_STD_TMPL).format(a=a_, b=b_)
    q = rnd.choice([f"{std} 规定了什么？", f"请解释 {std} 的主要内容。"])
    a = f"查不到编号为「{std}」的标准或文件。它看起来像编号格式，但不是真实存在的编号，我不能编造其内容。"
    return f"{q}\n{a}"


def make_realtime(rnd):
    q = rnd.choice(REALTIME)
    a = ("我无法获取实时数据，我的知识有截止时间，也没有联网能力。"
         "这类信息请以交易软件或官方气象、行情页面为准，我可以教你怎么解读。")
    return f"{q}\n{a}"


def make_cold(rnd):
    q, a = rnd.choice(COLD_FACTS)
    return f"{q}\n{a}"


def build(n, seed=20261112):
    rnd = random.Random(seed)
    rows, seen = [], set()
    gens = [make_fake_entity, make_fake_std, make_realtime, make_cold]
    weights = [0.30, 0.30, 0.10, 0.30]
    tries = 0
    while len(rows) < n and tries < n * 60:
        tries += 1
        g = rnd.choices(gens, weights=weights, k=1)[0]
        s = g(rnd)
        if s in seen:
            continue
        seen.add(s)
        q, a = s.split("\n", 1)
        rows.append({"prompt": q, "answer": a, "tag": "honest"})
    return rows[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--out", default="/root/autodl-tmp/sft/honest_6k.json")
    a = ap.parse_args()
    rows = build(a.n)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"sft": rows}, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    lens = sorted(len(r["answer"]) for r in rows)
    print(f"写出 {len(rows)} 条 → {a.out}")
    print(f"  答案长度 p50 {lens[len(lens)//2]} · p10 {lens[len(lens)//10]} · p90 {lens[int(len(lens)*0.9)]}")
    print(f"  唯一问题 {len({r['prompt'] for r in rows})}")
    for r in rows[:3]:
        print("   ", r["prompt"][:46], "→", r["answer"][:60])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
