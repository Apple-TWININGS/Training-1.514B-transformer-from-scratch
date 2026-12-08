# -*- coding: utf-8 -*-
"""K12 computation/generalization eval: 200 unambiguous items with programmatically verified gold.

Categories: arithmetic, percentages/fractions, units, equations, geometry, physics formulas,
chemistry mass, logic word problems, sequence analogy, objective general knowledge.
"""
from __future__ import annotations

import json
import math
import pathlib
import random

OUT = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\.cache\eval_k12_calc.jsonl")
RND = random.Random(20261208)
PI = 3.14


def fmt(x):
    if isinstance(x, float):
        if abs(x - round(x)) < 1e-9:
            return str(int(round(x)))
        return f"{round(x, 2):g}"
    return str(x)


def gen(n_arith=40, n_pct=20, n_unit=20, n_eq=20, n_geo=20, n_phys=20, n_chem=10, n_logic=20, n_seq=10, n_kn=20):
    rows = []

    def add(cat, q, a):
        rows.append({"cat": cat, "q": q, "a": fmt(a)})

    for _ in range(n_arith):
        a, b = RND.randint(12, 999), RND.randint(12, 999)
        op = RND.choice(["+", "-", "×"])
        if op == "+":
            add("算术", f"计算：{a} + {b} = ？", a + b)
        elif op == "-":
            a, b = max(a, b), min(a, b)
            add("算术", f"计算：{a} - {b} = ？", a - b)
        else:
            a, b = RND.randint(3, 99), RND.randint(3, 99)
            add("算术", f"计算：{a} × {b} = ？", a * b)
    for _ in range(10):
        b = RND.randint(2, 19)
        q = RND.randint(3, 99)
        add("算术", f"计算：{b * q} ÷ {b} = ？", q)
    for _ in range(n_pct):
        k = RND.choice(["pct", "frac", "avg"])
        if k == "pct":
            base, p = RND.randint(20, 900), RND.choice([5, 10, 15, 20, 25, 30, 40, 50, 60, 75])
            add("百分数", f"计算：{base} 的 {p}% 等于多少？", round(base * p / 100, 4))
        elif k == "frac":
            n, d = RND.randint(1, 5), RND.randint(2, 9)
            base = d * RND.randint(2, 30)
            add("百分数", f"计算：{base} 的 {n}/{d} 等于多少？", round(base * n / d, 4))
        else:
            vals = [RND.randint(10, 100) for _ in range(RND.choice([3, 4, 5]))]
            add("平均数", "计算：" + "、".join(map(str, vals)) + f" 的平均数是多少？", round(sum(vals) / len(vals), 4))
    for _ in range(n_unit):
        k = RND.choice(["km", "kg", "min", "cm2", "L"])
        if k == "km":
            x = RND.randint(2, 99)
            add("单位换算", f"{x} 千米等于多少米？", x * 1000)
        elif k == "kg":
            x = RND.randint(2, 99)
            add("单位换算", f"{x} 千克等于多少克？", x * 1000)
        elif k == "min":
            x = RND.randint(2, 90)
            add("单位换算", f"{x} 分钟等于多少秒？", x * 60)
        elif k == "cm2":
            x = RND.randint(2, 50)
            add("单位换算", f"{x} 平方米等于多少平方厘米？", x * 10000)
        else:
            x = RND.randint(2, 30)
            add("单位换算", f"{x} 升等于多少毫升？", x * 1000)
    for _ in range(n_eq):
        k = RND.choice(["ax+b=c", "ax-b=c", "x/a+b=c"])
        if k == "ax+b=c":
            a = RND.randint(2, 9); x = RND.randint(2, 30); b = RND.randint(1, 60)
            add("解方程", f"解方程：{a}x + {b} = {a * x + b}，求 x。", x)
        elif k == "ax-b=c":
            a = RND.randint(2, 9); x = RND.randint(3, 30); b = RND.randint(1, 40)
            add("解方程", f"解方程：{a}x - {b} = {a * x - b}，求 x。", x)
        else:
            a = RND.randint(2, 8); x = RND.randint(2, 20); b = RND.randint(1, 30)
            add("解方程", f"解方程：x/{a} + {b} = {x / a + b:.4g}，求 x。", x)
    for _ in range(n_geo):
        k = RND.choice(["rect", "tri", "circ", "cube", "cuboid"])
        if k == "rect":
            w, h = RND.randint(2, 40), RND.randint(2, 40)
            add("几何", f"一个长方形长 {w} 厘米、宽 {h} 厘米，面积是多少平方厘米？", w * h)
        elif k == "tri":
            b, h = RND.randint(2, 40), RND.randint(2, 40)
            add("几何", f"一个三角形底 {b} 厘米、高 {h} 厘米，面积是多少平方厘米？", round(b * h / 2, 4))
        elif k == "circ":
            r = RND.randint(1, 20)
            add("几何", f"一个圆的半径是 {r} 厘米，面积是多少平方厘米？（π 取 {PI}）", round(PI * r * r, 4))
        elif k == "cube":
            a = RND.randint(2, 15)
            add("几何", f"一个正方体棱长 {a} 厘米，体积是多少立方厘米？", a ** 3)
        else:
            a, b, c = RND.randint(2, 15), RND.randint(2, 15), RND.randint(2, 15)
            add("几何", f"一个长方体长 {a}、宽 {b}、高 {c} 厘米，体积是多少立方厘米？", a * b * c)
    for _ in range(n_phys):
        k = RND.choice(["speed", "density", "work", "ohm", "convert"])
        if k == "speed":
            s, t = RND.randint(10, 900), RND.randint(2, 20)
            add("物理计算", f"一辆车 {t} 秒行驶 {s} 米，速度是多少米/秒？", round(s / t, 4))
        elif k == "density":
            m, v = RND.randint(20, 900), RND.randint(2, 40)
            add("物理计算", f"某物体质量 {m} 克、体积 {v} 立方厘米，密度是多少克/立方厘米？", round(m / v, 4))
        elif k == "work":
            f, s = RND.randint(10, 500), RND.randint(2, 40)
            add("物理计算", f"用 {f} 牛的力沿力的方向移动 {s} 米，做功多少焦耳？", f * s)
        elif k == "ohm":
            i, r = RND.randint(1, 20), RND.randint(2, 60)
            add("物理计算", f"通过电阻的电流 {i} 安、电阻 {r} 欧，电压是多少伏？", i * r)
        else:
            kmh = RND.choice([18, 36, 54, 72, 90, 108])
            add("物理计算", f"{kmh} 千米/小时等于多少米/秒？", round(kmh / 3.6, 4))
    for _ in range(n_chem):
        k = RND.choice(["h2o", "co2", "nacl", "o2"])
        masses = {"h2o": 2 * 1 + 16, "co2": 12 + 2 * 16, "nacl": 23 + 35.5, "o2": 2 * 16}
        names = {"h2o": "H₂O（H=1，O=16）", "co2": "CO₂（C=12，O=16）", "nacl": "NaCl（Na=23，Cl=35.5）",
                 "o2": "O₂（O=16）"}
        add("化学计算", f"计算相对分子质量：{names[k]}。", masses[k])
    for _ in range(n_logic):
        k = RND.choice(["chicken", "age", "work", "sum"])
        if k == "chicken":
            c = RND.randint(2, 20); r = RND.randint(2, 20)
            heads, legs = c + r, 2 * c + 4 * r
            add("逻辑应用", f"鸡兔同笼，共有 {heads} 个头、{legs} 只脚，鸡有多少只？", c)
        elif k == "age":
            child = RND.randint(3, 15); diff = RND.randint(20, 40)
            add("逻辑应用", f"父亲比孩子大 {diff} 岁，今年孩子 {child} 岁，父亲今年多少岁？", child + diff)
        elif k == "work":
            a = RND.randint(2, 12); b = RND.randint(2, 12)
            add("逻辑应用", f"甲单独完成需要 {a} 天，乙单独完成需要 {b} 天，两人合作一天完成全部工作的几分之几？"
                "（用小数表示，保留两位）", round(1 / a + 1 / b, 4))
        else:
            nums = [RND.randint(1, 50) for _ in range(RND.choice([3, 4, 5]))]
            add("逻辑应用", "求 " + "、".join(map(str, nums)) + " 中最大数与最小数的差。", max(nums) - min(nums))
    for _ in range(n_seq):
        a = RND.randint(1, 9); d = RND.randint(2, 9)
        seq = [a + i * d for i in range(5)]
        add("数列规律", "数列 " + "、".join(map(str, seq)) + " 的下一项是多少？", seq[-1] + d)
    for _ in range(n_kn):
        k = RND.choice(["h2o", "capital", "speedlight", "km", "element", "year", "solar"])
        if k == "h2o":
            add("客观常识", "水的化学式是什么？", "H2O")
        elif k == "capital":
            add("客观常识", "中国的首都是哪里？", "北京")
        elif k == "speedlight":
            add("客观常识", "光在真空中的速度大约是多少米/秒？（写数字）", 299792458)
        elif k == "km":
            add("客观常识", "1 千米等于多少米？", 1000)
        elif k == "element":
            add("客观常识", "氧元素的元素符号是什么？", "O")
        elif k == "year":
            add("客观常识", "地球绕太阳公转一周大约需要多少天？（写整数）", 365)
        else:
            add("客观常识", "太阳系共有几颗行星？", 8)
    return rows


def main():
    rows = gen()
    with open(OUT, "w", encoding="utf-8") as f:
        for i, r in enumerate(rows, 1):
            r["id"] = i
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", len(rows), "->", OUT)
    from collections import Counter
    print(Counter(r["cat"] for r in rows))


if __name__ == "__main__":
    main()
