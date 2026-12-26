# -*- coding: utf-8 -*-
"""生成「格式维」SFT 数据（2026-11-12，v2：程序化造唯一题，避免死循环）

背景：bench300-v3 的格式维（15 题）**所有模型都只有 0–3/15**，包括外部 instruct 模型。
模型不是不会答，是不会「只答那么短」。这一维是最便宜的胜利点。

v1 的 bug：靠「事实 × 模板」组合出题，唯一组合只有 ~170 个，
而目标是 5000 → while 循环永远凑不满（无限循环）。v2 改为：
  · 60% 程序化算术（随机 a op b，天然唯一）
  · 25% 事实问答（模板变换）
  · 15% 参数化 JSON（随机字段值）
并加唯一性上限保护（最多尝试 n*50 次）。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re

FACTS = [
    ("中国最长的河流是哪条？", "长江"),
    ("世界上最高的山峰是哪座？", "珠穆朗玛峰"),
    ("中华人民共和国的首都是哪里？", "北京"),
    ("一年有多少个月？", "12"),
    ("一周有几天？", "7"),
    ("水的化学式是什么？", "H2O"),
    ("地球的卫星叫什么？", "月球"),
    ("我国现行宪法是哪一年颁布的？", "1982"),
    ("内部控制五要素中第一个是什么？", "控制环境"),
    ("增值税标准税率是多少？", "13%"),
    ("一个季度有几个月？", "3"),
    ("会计恒等式中资产等于什么加什么？", "负债加所有者权益"),
    ("企业年度财务报表通常包括几张主表？", "4"),
    ("审计意见有几种基本类型？", "4"),
    ("劳动合同试用期最长不得超过多少个月？", "6"),
    ("企业会计准则由哪个部门制定？", "财政部"),
    ("人民币的货币符号是什么？", "¥"),
    ("太阳系有几颗行星？", "8"),
    ("人体最大的器官是什么？", "皮肤"),
    ("光的速度约多少万公里每秒？", "30"),
]

FACT_TEMPLATES = [
    ("只答一个词：{q}", "{a}"),
    ("回答不超过 5 个字：{q}", "{a}"),
    ("只写答案，不要任何解释：{q}", "{a}"),
    ("一个词回答我：{q}", "{a}"),
    ("答案只能是一个词：{q}", "{a}"),
    ("别解释，直接给答案：{q}", "{a}"),
]

#: 算术模板：程序化生成，天然唯一
ARITH = [
    ("{a} 乘 {b} 等于多少？", lambda a, b: a * b),
    ("{a} 加 {b} 等于多少？", lambda a, b: a + b),
    ("{a} 减 {b} 等于多少？", lambda a, b: a - b),
    ("{a} 除以 {b} 等于多少？", lambda a, b: a // b),
    ("{a} 的平方是多少？", None),
]
NUM_TEMPLATES = [
    ("只输出一个数：{q}", "{a}"),
    ("只答数字，不要其他字：{q}", "{a}"),
    ("直接给结果：{q}", "{a}"),
]

JSON_TEMPLATES = [
    ('把信息转成 JSON，只输出 JSON：合同名称={name}，金额={amt}',
     '{{"contract":"{name}","amount":{amt}}}'),
    ('只输出一个 JSON 对象，字段 status 的值是 {st}', '{{"status":"{st}"}}'),
    ('用 JSON 表示：姓名 {name}，年龄 {age}（只输出 JSON）',
     '{{"name":"{name}","age":{age}}}'),
]


def build(n: int, seed: int = 20261112):
    rnd = random.Random(seed)
    rows, seen, tries = [], set(), 0

    def add(q, a):
        key = (q, a)
        if key in seen or len(rows) >= n:
            return
        seen.add(key)
        rows.append({"messages": [
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ]})

    names = ["采购合同", "服务协议", "租赁合同", "保密协议", "框架协议", "补充协议"]
    while len(rows) < n and tries < n * 50:
        tries += 1
        r = rnd.random()
        if r < 0.60:                                  #: 算术（唯一）
            a, b = rnd.randint(2, 99), rnd.randint(2, 99)
            kind = rnd.randrange(len(ARITH))
            tpl, fn = ARITH[kind]
            if kind == 2:
                a, b = max(a, b), min(a, b)
            if kind == 3:
                a = a * b                             #: 保证整除
            ans = (a * a) if fn is None else fn(a, b)
            if ans < 0:
                continue
            q = tpl.format(a=a, b=b)
            t, _ = rnd.choice(NUM_TEMPLATES)
            add(t.format(q=q), str(ans))
        elif r < 0.85:                                 #: 事实（模板变换）
            q, a = rnd.choice(FACTS)
            t, _ = rnd.choice(FACT_TEMPLATES)
            add(t.format(q=q), a)
        else:                                          #: JSON（参数化）
            t, a_fmt = rnd.choice(JSON_TEMPLATES)
            kw = {"name": rnd.choice(names), "amt": rnd.randint(1000, 999999),
                  "st": rnd.choice(["ok", "error", "pending"]), "age": rnd.randint(18, 70)}
            add(t.format(**kw), a_fmt.format(**kw))
    return rows[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--out", default="<HOME>/repo/ops/sft/out/format_5k.json")
    a = ap.parse_args()
    rows = build(a.n)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"sft": rows}, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"写出 {len(rows)} 条 → {a.out}")
    long_ans = [r for r in rows
                if not r["messages"][1]["content"].strip().startswith("{")
                and len(re.sub(r"\s", "", r["messages"][1]["content"])) > 20]
    print(f"  答案 >20 字：{len(long_ans)} 条（应为 0）")
    print(f"  唯一问题数：{len({r['messages'][0]['content'] for r in rows})}")
    for r in rows[:3]:
        print("   ", r["messages"][0]["content"][:44], "→", r["messages"][1]["content"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
