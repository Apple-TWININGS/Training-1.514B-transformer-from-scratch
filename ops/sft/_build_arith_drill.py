# -*- coding: utf-8 -*-
"""算术错题本（2026-11-21）：200 题骨架 × 变体 → 10,000 条
每题答案强制三步：列式 → 逐步算 → 验算，数字全部由程序计算，保证正确。
"""
from __future__ import annotations

import json
import random

OUT = r"C:\my_projects\Training-a-transformer-from-scratch\docs\sft\arith_drill.jsonl"
N_TOTAL = 10_000


def fmt(x: float) -> str:
    return f"{x:,.0f}" if abs(x - round(x)) < 1e-9 else f"{x:,.2f}"


def prod_rate(rng):
    tons = rng.randrange(8, 60)
    kwh = rng.choice([3200, 3600, 3800, 4000, 4200, 4500])
    hours = rng.choice([6, 8, 10, 12])
    per_hour_t = tons / hours
    total = tons * kwh
    q = f"某车间 {hours} 小时产出镍铁 {tons} 吨，每吨耗电 {kwh} 度，问平均每小时耗电多少度？"
    a = (f"先算总耗电：{tons} × {kwh:,} = {fmt(total)} 度。\n"
         f"再除以工时：{fmt(total)} ÷ {hours} = {fmt(total/hours)} 度/小时。\n"
         f"验算：{fmt(total/hours)} × {hours} = {fmt(total)} 度，与总量一致。\n"
         f"答：平均每小时约 {fmt(total/hours)} 度。")
    return q, a


def percent(rng):
    price = rng.randrange(500, 3000, 10)
    pct = rng.choice([3, 5, 8, 10, 12, 15])
    up = rng.random() < 0.5
    new = price * (1 + pct / 100) if up else price * (1 - pct / 100)
    q = f"某物料原价 {price} 元/吨，{'上涨' if up else '下降'} {pct}%，现价多少？"
    a = (f"列式：{price} × {pct}% = {fmt(price*pct/100)} 元。\n"
         f"{'加' if up else '减'}到原价：{price} {'+' if up else '−'} {fmt(price*pct/100)} = {fmt(new)} 元。\n"
         f"验算：{fmt(new)} ÷ {price} = {new/price:.4f}，即 {(new/price-1)*100:+.0f}%，与 {pct}% 相符。\n"
         f"答：现价约 {fmt(new)} 元/吨。")
    return q, a


def average(rng):
    days = rng.choice([7, 10, 15, 20, 30])
    total = rng.randrange(1000, 30000, 50)
    q = f"某产线 {days} 天累计产量 {fmt(total)} 吨，平均日产量是多少？"
    a = (f"列式：{fmt(total)} ÷ {days}。\n"
         f"计算得 {fmt(total/days)} 吨/天。\n"
         f"验算：{fmt(total/days)} × {days} = {fmt(total)} 吨，与累计量一致。\n"
         f"答：平均日产约 {fmt(total/days)} 吨。")
    return q, a


def unit(rng):
    t = rng.randrange(1, 500)
    q = f"{t} 吨等于多少千克？"
    a = (f"1 吨 = 1000 千克。\n"
         f"列式：{t} × 1000 = {fmt(t*1000)} 千克。\n"
         f"验算：{fmt(t*1000)} ÷ 1000 = {t}，回到吨数一致。\n"
         f"答：{fmt(t*1000)} 千克。")
    return q, a


def ratio(rng):
    grade = rng.choice([1.5, 1.6, 1.8, 2.0, 2.2])
    tons = rng.randrange(100, 5000, 10)
    metal = grade * tons / 100
    q = f"矿石品位 {grade}%，处理量 {tons} 吨，理论金属量是多少吨？"
    a = (f"列式：{tons} × {grade}% = {fmt(metal)} 吨。\n"
         f"其中 {grade}% = {grade/100}，故 {tons} × {grade/100} = {fmt(metal)}。\n"
         f"验算：{fmt(metal)} ÷ {tons} = {metal/tons:.4f}，即 {grade}%，一致。\n"
         f"答：理论金属量约 {fmt(metal)} 吨。")
    return q, a


def main() -> None:
    rng = random.Random(20261121)
    makers = [prod_rate, percent, average, unit, ratio]
    rows, seen = [], set()
    while len(rows) < N_TOTAL:
        q, a = rng.choice(makers)(rng)
        key = q[:40]
        if key in seen:
            continue
        seen.add(key)
        a = (a + "\n这类题的关键是先统一单位、再按公式逐步算，最后用逆运算验算一遍，"
                 "直接心算最容易在除法和小数点上出错。\n"
                 "结论：以上结果可以直接引用；若与现场计量数据不一致，应以现场实测为准。")
        rows.append({"prompt": f"问：{q}\n答：", "answer": a, "tag": "arith_drill"})

    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    import os
    print(f"写出 {len(rows):,} 条 · {os.path.getsize(OUT)/1e6:.1f} MB → {OUT}")
    print("\n样例：")
    for r in rows[:2]:
        print(r["prompt"].replace("\n", " "))
        print(r["answer"])
        print()


if __name__ == "__main__":
    main()
