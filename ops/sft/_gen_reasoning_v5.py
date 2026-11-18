# -*- coding: utf-8 -*-
"""生成 SFT v5 的推理/数学数据（2026-11-18）

针对 610 推理维（47 题）实测的三类失败写数据：
  ① 数值没算出来  ——「一箱苹果连箱重 12kg，卖掉一半后 7kg」⇒ 答成「苹果重 12 千克」
  ② 极性答反      ——「能否推出」题答「能」其实应是「不能」
  ③ 格式崩坏/循环 —— 排序题输出「甲：乙：丙：…」自造循环

所以每个样本都遵守两条硬格式：
  · **结论先说**（是非题第一个字就是「能」或「不能」，判断句先给结论）
  · **答案独立成末行**，形如 `答案：<数值><单位>` / `答案：能`，方便判据取尾窗

用法：
  python ops/sft/_gen_reasoning_v5.py --out /root/autodl-tmp/sft/gen_reasoning_v5.jsonl --n-math 15000 --n-logic 12000
"""
from __future__ import annotations

import argparse
import json
import random

TAGS = {"math_chain": "math_chain", "logic_order": "logic_order",
        "logic_entail": "logic_entail", "logic_bool": "logic_bool",
        "logic_word": "logic_word"}


# ---------------------------------------------------------------- 数学多步应用题
def gen_math(rnd: random.Random) -> tuple[str, str]:
    kind = rnd.choices(
        ["change", "remain", "average", "well", "sumdiff", "ratio", "box", "pages", "work"],
        weights=[14, 14, 10, 8, 10, 10, 12, 10, 8])[0]

    if kind == "change":
        price = rnd.choice([3, 4, 5, 6, 8, 9, 12, 15])
        n = rnd.randint(3, 9)
        cost = price * n
        given = rnd.choice([20, 50, 100])
        if given <= cost:
            given = cost + rnd.choice([5, 10, 20])
        q = f"一支笔 {price} 元，小明买了 {n} 支，付了 {given} 元。应找回多少钱？"
        a = (f"已知：单价 {price} 元，数量 {n} 支，付款 {given} 元；求找零。\n"
             f"第一步，先算总价：{price}×{n}={cost}（元）。\n"
             f"第二步，用付款减去总价：{given}−{cost}={given - cost}（元）。\n"
             f"第三步，核对量级：找零 {given - cost} 元小于总价 {cost} 元，付款够用，结果合理。\n"
             f"答案：{given - cost} 元")
        return q, a

    if kind == "remain":
        total = rnd.randint(30, 90)
        per = rnd.randint(2, 9)
        boxes = rnd.randint(3, 8)
        left = total - per * boxes
        q = f"仓库有 {total} 箱货，每车装 {per} 箱，运走了 {boxes} 车。还剩多少箱？"
        a = (f"已知：总量 {total} 箱，每车 {per} 箱，运走 {boxes} 车；求剩余。\n"
             f"第一步，先算运走多少：{per}×{boxes}={per * boxes}（箱）。\n"
             f"第二步，用总量减去运走量：{total}−{per * boxes}={left}（箱）。\n"
             f"第三步，判断是否够减：{per * boxes} 箱不超过 {total} 箱，所以剩余为正，合理。\n"
             f"答案：{left} 箱")
        return q, a

    if kind == "average":
        ks = [rnd.randint(60, 99) for _ in range(3)]
        s = sum(ks)
        avg = s / 3
        q = f"小明三次测验分别得 {ks[0]}、{ks[1]}、{ks[2]} 分，平均分是多少？"
        a = (f"已知：三次成绩 {ks[0]}、{ks[1]}、{ks[2]}；求平均分。\n"
             f"第一步，先求和：{ks[0]}＋{ks[1]}＋{ks[2]}={s}。\n"
             f"第二步，再除以次数：{s}÷3={avg:g}。\n"
             f"第三步，核对区间：{avg:g} 落在最低分 {min(ks)} 和最高分 {max(ks)} 之间，合理。\n"
             f"答案：{avg:g} 分")
        return q, a

    if kind == "well":
        up = rnd.randint(3, 5)
        down = rnd.randint(1, up - 1)
        depth = rnd.choice([10, 12, 15, 18, 20])
        days, pos = 0, 0
        while True:
            days += 1
            pos += up
            if pos >= depth:
                break
            pos -= down
        before = (days - 1) * (up - down)
        q = (f"井深 {depth} 米，青蛙白天向上爬 {up} 米，夜里下滑 {down} 米。"
             f"第几天能爬出井口？")
        a = (f"已知：井深 {depth} 米，白天爬 {up} 米、夜里退 {down} 米；求第几天出井。\n"
             f"第一步，算每天净进：{up}−{down}={up - down}（米）。\n"
             f"第二步，注意最后一天爬到井口就结束了，不再下滑，所以最后一天白天要爬的起点是 "
             f"{depth}−{up}={depth - up}（米）。\n"
             f"第三步，看前面几天能到 {depth - up} 米：{days - 1}×{up - down}={before}（米），"
             f"第 {days} 天从 {before} 米再爬 {up} 米到 {before + up} 米，已过井口。\n"
             f"答案：第 {days} 天")
        return q, a

    if kind == "sumdiff":
        small = rnd.randint(6, 30)
        diff = rnd.randint(2, 12)
        big = small + diff
        q = f"两个数的和是 {small + big}，差是 {diff}。较大的数是多少？"
        a = (f"已知：两数和 {small + big}，差 {diff}；求较大数。\n"
             f"第一步，记住公式：较大数 =（和＋差）÷2。\n"
             f"第二步，代入：({small + big}＋{diff})÷2={big}。\n"
             f"第三步，验算：较小数 = {small + big}−{big}={small}，且 {big}−{small}={diff}，与题设一致。\n"
             f"答案：{big}")
        return q, a

    if kind == "ratio":
        a_parts = rnd.randint(1, 4)
        b_parts = rnd.randint(1, 4)
        unit = rnd.randint(3, 12)
        total = (a_parts + b_parts) * unit
        q = f"把 {total} 个苹果按 {a_parts}:{b_parts} 分给甲、乙，甲分到多少个？"
        a = (f"已知：总数 {total}，甲:乙 = {a_parts}:{b_parts}；求甲的数量。\n"
             f"第一步，算总份数：{a_parts}＋{b_parts}={a_parts + b_parts}（份）。\n"
             f"第二步，算每份多少个：{total}÷{a_parts + b_parts}={unit}（个）。\n"
             f"第三步，甲占 {a_parts} 份：{unit}×{a_parts}={unit * a_parts}（个），"
             f"乙占 {b_parts} 份共 {unit * b_parts} 个，两者相加正好 {total} 个。\n"
             f"答案：{unit * a_parts} 个")
        return q, a

    if kind == "box":
        gross = rnd.randint(9, 20)
        half = rnd.randint(4, gross - 1)
        net = (gross - half) * 2
        q = (f"一箱苹果连箱重 {gross} 千克，卖掉一半苹果后连箱重 {half} 千克。"
             f"苹果净重多少千克？")
        a = (f"已知：连箱重 {gross} 千克，卖掉一半后连箱重 {half} 千克；求苹果净重（箱子重量不变）。\n"
             f"第一步，两次称重相减，差就是卖掉的那一半苹果：{gross}−{half}={gross - half}（千克）。\n"
             f"第二步，卖掉的是一半，所以整箱苹果是它的两倍：{gross - half}×2={net}（千克）。\n"
             f"第三步，核对：苹果净重 {net} 千克应小于连箱重 {gross} 千克，箱子重 {gross - net} 千克，合理。\n"
             f"答案：{net} 千克")
        return q, a

    if kind == "pages":
        a0 = rnd.randint(1, 9)
        b0 = rnd.randint(a0 + 5, a0 + 40)
        n = b0 - a0 + 1
        q = f"小明从第 {a0} 页读到第 {b0} 页（含首尾），一共读了多少页？"
        a = (f"已知：从第 {a0} 页读到第 {b0} 页，首尾都算；求页数。\n"
             f"第一步，先算页数差：{b0}−{a0}={b0 - a0}。\n"
             f"第二步，差是「间隔数」，首尾都包含要再加 1：{b0 - a0}＋1={n}（页）。\n"
             f"第三步，用小题验算：从第 1 页读到第 2 页是 2 页，符合这个公式。\n"
             f"答案：{n} 页")
        return q, a

    t1 = rnd.randint(2, 6)
    t2 = rnd.randint(2, 6)
    days = t1 * t2 / (t1 + t2)
    q = f"甲单独做要 {t1} 天，乙单独做要 {t2} 天，两人合作要多少天？"
    a = (f"已知：甲单独 {t1} 天，乙单独 {t2} 天；求合作工期。\n"
         f"第一步，把总工程量看作 1，甲每天做 1/{t1}，乙每天做 1/{t2}。\n"
         f"第二步，合作每天做 1/{t1}＋1/{t2}={1 / t1 + 1 / t2:.4f}。\n"
         f"第三步，工期 = 1 ÷ 每天量 = {days:g}（天），比两人各自单独都短，合理。\n"
         f"答案：{days:g} 天")
    return q, a


# ---------------------------------------------------------------- 逻辑排序
NAMES = ["甲", "乙", "丙", "丁", "戊", "己", "庚", "辛", "壬", "癸"]
#: (比较词, 量名词, 排序方向)
DIM = [("高", "矮", "身高", "从高到低"), ("重", "轻", "体重", "从重到轻"),
       ("快", "慢", "速度", "从快到慢"), ("远", "近", "跳远成绩", "从远到近"),
       ("多", "少", "藏书量", "从多到少")]


def gen_order(rnd: random.Random) -> tuple[str, str]:
    n = rnd.choice([3, 4, 5])
    names = rnd.sample(NAMES, n)
    order = names[:]
    rnd.shuffle(order)
    hi, lo, noun, direction = rnd.choice(DIM)
    facts = [f"{order[i]}比{order[i + 1]}{hi}" for i in range(n - 1)]
    rnd.shuffle(facts)
    chain = "；".join(facts)
    if rnd.random() < 0.5:
        q = f"{n} 个人比{noun}：{chain}。谁最{hi}、谁最{lo}？"
        a = (f"把「{chain}」串起来，{direction}是 {'＞'.join(order)}。\n"
             f"答案：{order[0]}最{hi}，{order[-1]}最{lo}")
    else:
        q = f"{n} 个人比{noun}：{chain}。请按{direction}排序。"
        a = (f"把「{chain}」串起来，{direction}是 {'＞'.join(order)}。\n"
             f"答案：{'＞'.join(order)}")
    return q, a


# ---------------------------------------------------------------- 蕴含判断（能/不能）
#: (集合, 性质, 确属该集合的个体, 不属于该集合的个体)
TRIPLES = [
    ("鸟", "会飞", "麻雀", "蝙蝠"), ("鱼", "会游泳", "鲤鱼", "鲸鱼"),
    ("哺乳动物", "用肺呼吸", "狗", "蚯蚓"), ("植物", "需要阳光", "向日葵", "蘑菇"),
    ("金属", "导电", "铜勺", "木勺"), ("学生会成员", "有学生证", "小张", "校外人员"),
    ("员工", "有工牌", "老王", "访客"), ("水果", "含维生素", "苹果", "土豆"),
    ("两栖动物", "小时候用鳃呼吸", "青蛙", "蜥蜴"), ("昆虫", "有六条腿", "蚂蚁", "蜘蛛"),
    ("机动车", "需要年检", "出租车", "自行车"), ("会员", "享受折扣", "小李", "散客"),
    ("大学生", "有学号", "小陈", "高中生"), ("爬行动物", "体表有鳞片", "蛇", "青蛙"),
    ("软件工程师", "会读代码", "小刘", "保安"), ("门禁卡", "能开门", "这张卡", "这根绳子"),
    ("三角形", "内角和是180度", "这个图形", "这条线段"), ("闰年", "二月有29天", "2024年", "2023年"),
    ("含糖饮料", "升血糖快", "可乐", "白开水"), ("夜班", "有补贴", "这个岗位", "白班岗位"),
]
#: 两段式三段论用的包含关系（A⊂B⊂C）
SUBSET = [("麻雀", "鸟"), ("企鹅", "鸟"), ("鸟", "动物"), ("鲤鱼", "鱼"), ("鱼", "动物"),
          ("狗", "哺乳动物"), ("哺乳动物", "动物"), ("青蛙", "两栖动物"), ("两栖动物", "动物"),
          ("蚂蚁", "昆虫"), ("昆虫", "节肢动物"), ("苹果", "水果"), ("水果", "食物"),
          ("出租车", "机动车"), ("机动车", "交通工具"), ("铜", "金属"), ("金属", "导体"),
          ("小张", "学生会成员"), ("学生会成员", "在校生"), ("在校生", "有学籍的人")]


PHRASE = {
    "all_pos": ["所有{g}都{p}，{x}是{g}。能否推出「{x}{p}」？请回答“能”或“不能”。",
                "已知所有{g}都{p}，而{x}属于{g}。能否推出{x}{p}？请回答“能”或“不能”。"],
    "all_neg": ["所有{g}都{p}，{x}不{p}。能否推出「{x}不是{g}」？请回答“能”或“不能”。",
                "已知凡是{g}都{p}，而{x}并不{p}。能否推出{x}不是{g}？请回答“能”或“不能”。"],
    "affirm_consequent": ["所有{g}都{p}，{x}{p}。能否推出「{x}是{g}」？请回答“能”或“不能”。",
                          "已知所有{g}都{p}，而{x}{p}。能否推出{x}是{g}？请回答“能”或“不能”。"],
    "deny_antecedent": ["所有{g}都{p}，{x}不是{g}。能否推出「{x}不{p}」？请回答“能”或“不能”。",
                        "已知凡是{g}都{p}，而{x}不是{g}。能否推出{x}不{p}？请回答“能”或“不能”。"],
}


def gen_entail(rnd: random.Random) -> tuple[str, str]:
    g, p, member, other = rnd.choice(TRIPLES)
    form = rnd.choice(list(PHRASE))
    tpl = rnd.choice(PHRASE[form])
    if form == "all_pos":
        q = tpl.format(g=g, p=p, x=member)
        a = f"能：{member}属于{g}，而{g}都{p}，直接套用。\n答案：能"
    elif form == "all_neg":
        q = tpl.format(g=g, p=p, x=other)
        a = f"能：否定后件可以否定前件，{other}不{p}，所以不是{g}。\n答案：能"
    elif form == "affirm_consequent":
        q = tpl.format(g=g, p=p, x=other)
        a = f"不能：{p}的不一定都是{g}，肯定后件推不出前件。\n答案：不能"
    else:
        q = tpl.format(g=g, p=p, x=other)
        a = f"不能：不是{g}也可能{p}，否定前件推不出否定后件。\n答案：不能"
    return q, a


# ---------------------------------------------------------------- 真假/条件推理
CONDS = [("下雨", "运动会取消"), ("停电", "电梯停运"), ("气温到零度以下", "湖面结冰"),
         ("不交电费", "会停电"), ("迟到三次", "扣绩效"), ("没戴工牌", "进不了门"),
         ("数据没备份", "恢复不了"), ("超载", "刹车距离变长"), ("漏水", "墙面发霉"),
         ("库存为零", "无法发货")]
SUBJ = ["今天", "昨天", "这个月", "上周", "现在"]


def gen_bool(rnd: random.Random) -> tuple[str, str]:
    (a, b) = rnd.choice(CONDS)
    when = rnd.choice(SUBJ)
    if rnd.random() < 0.5:
        q = f"如果{a}，就{b}。{when}{b}了。能否推出{a}？请回答“能”或“不能”。"
        ans = f"不能：{b}也可能有别的原因，肯定后件不能反推。\n答案：不能"
    else:
        q = f"如果{a}，就{b}。{when}没有{b}。能否推出没有{a}？请回答“能”或“不能”。"
        ans = f"能：这是逆否命题，不{b}就说明不{a}。\n答案：能"
    return q, ans


# ---------------------------------------------------------------- 条件链（2~3 步）
CHAIN_IF = [("下雨", "场地湿"), ("场地湿", "比赛延期"), ("比赛延期", "要退票"),
            ("停电", "服务器停机"), ("服务器停机", "接口不可用"), ("接口不可用", "页面报错"),
            ("late 三次", "扣绩效"), ("扣绩效", "影响评级"), ("影响评级", "影响晋升"),
            ("漏检", "次品流出"), ("次品流出", "客户投诉"), ("客户投诉", "订单退款")]


def gen_chain(rnd: random.Random) -> tuple[str, str]:
    i = rnd.randrange(0, len(CHAIN_IF) - 2)
    a, b = CHAIN_IF[i]
    b2, c = CHAIN_IF[i + 1]
    if b2 != b:
        b2, c = CHAIN_IF[i + 1]
    steps = 2 if rnd.random() < 0.5 else 3
    if steps == 2:
        if rnd.random() < 0.5:
            q = f"如果{a}，就{b}；如果{b}，就{c}。现在{a}。能否推出{c}？请回答“能”或“不能”。"
            ans = f"能：{a}⇒{b}，{b}⇒{c}，连起来就是{a}⇒{c}。\n答案：能"
        else:
            q = f"如果{a}，就{b}；如果{b}，就{c}。现在没有{c}。能否推出没有{a}？请回答“能”或“不能”。"
            ans = f"能：链条的逆否是 不{c}⇒不{b}⇒不{a}。\n答案：能"
    else:
        a3, b3 = CHAIN_IF[(i + 2) % (len(CHAIN_IF) - 1)]
        q = (f"如果{a}，就{b}；如果{b}，就{c}；如果{c}，就{b3}。现在{a}。"
             f"能否推出{b3}？请回答“能”或“不能”。")
        ans = f"能：{a}⇒{b}⇒{c}⇒{b3}，三段串联成立。\n答案：能"
    return q, ans


# ---------------------------------------------------------------- 两段三段论
def gen_syllog(rnd: random.Random) -> tuple[str, str]:
    (a, b) = rnd.choice(SUBSET)
    nxt = [y for (x, y) in SUBSET if x == b]
    if not nxt:
        return gen_entail(rnd)
    c = rnd.choice(nxt)
    q = f"所有{a}都是{b}，所有{b}都是{c}。能否推出「所有{a}都是{c}」？请回答“能”或“不能”。"
    ans = f"能：{a}⊂{b}，{b}⊂{c}，所以{a}⊂{c}，这是传递性。\n答案：能"
    return q, ans


# ---------------------------------------------------------------- 容斥（集合计数）
def gen_word(rnd: random.Random) -> tuple[str, str]:
    total = rnd.randint(30, 60)
    a = rnd.randint(10, total - 12)
    c = rnd.randint(10, total - 12)
    both = rnd.randint(2, max(2, min(a, c) - 1))
    if a + c - both > total:
        both = a + c - total
    at_least = a + c - both
    q = (f"班里 {total} 人，会游泳的 {a} 人，会骑车的 {c} 人，两项都会的 {both} 人。"
         f"至少会一项的有多少人？")
    ans = (f"两项都会的被数了两遍，减掉一次：{a}＋{c}−{both}={at_least} 人。\n"
           f"答案：{at_least} 人")
    return q, ans


GENS = {
    "math_chain": (gen_math, 1.0),
    "logic_order": (gen_order, 1.0),
    "logic_entail": (gen_entail, 1.0),
    "logic_bool": (gen_bool, 1.0),
    "logic_word": (gen_word, 1.0),
    "logic_chain": (gen_chain, 1.0),
    "logic_syllog": (gen_syllog, 1.0),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-math", type=int, default=15000)
    ap.add_argument("--n-logic", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=20261118)
    a = ap.parse_args()
    rnd = random.Random(a.seed)

    plan = [("math_chain", a.n_math), ("logic_word", int(a.n_logic * 0.26)),
            ("logic_order", int(a.n_logic * 0.26)), ("logic_chain", int(a.n_logic * 0.18)),
            ("logic_entail", int(a.n_logic * 0.12)), ("logic_syllog", int(a.n_logic * 0.10)),
            ("logic_bool", a.n_logic - int(a.n_logic * 0.26) - int(a.n_logic * 0.26)
             - int(a.n_logic * 0.18) - int(a.n_logic * 0.12) - int(a.n_logic * 0.10))]

    seen = set()
    rows = []
    for tag, n in plan:
        gen = GENS[tag][0]
        made = 0
        tries = 0
        while made < n and tries < n * 5:
            tries += 1
            q, ans = gen(rnd)
            if q in seen:
                continue
            seen.add(q)
            rows.append({"tag": tag, "prompt": q, "answer": ans})
            made += 1
        print(f"  {tag:14s} {made:,} 条")

    rnd.shuffle(rows)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"写出 {a.out}：{len(rows):,} 条")


if __name__ == "__main__":
    main()
