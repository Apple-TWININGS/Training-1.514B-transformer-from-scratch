# -*- coding: utf-8 -*-
"""程序生成「数学 80 + k12 40」评测题：答案由程序算出，100% 可信。

为什么这样做：这两类题的答案是确定的，只要题目由程序生成、答案由同一段程序算，
就不存在"模型给的答案对不对"的判分争议，也不需要人工校对。

输出 docs/bench/twoversion/gen_math.json（math 80 + k12 40）
字段与四卷 schema 一致：uid/volume/dim/q/want/points/check/max_tok/src/holdout
"""
import json
import pathlib
import random

OUT = pathlib.Path("docs/bench/twoversion/gen_math.json")
rng = random.Random(20261108)
rows = []


def add(dim, q, want, tol=0, unit="", note=""):
    rows.append({
        "uid": "%s-gen%03d" % (dim, len([r for r in rows if r["dim"] == dim]) + 1),
        "volume": "common",
        "dim": dim,
        "q": q,
        "want": want,
        "points": [],
        "check": "numeric",
        "tol": tol,
        "unit": unit,
        "max_tok": 256,
        "src": "gen:math" if dim == "math" else "gen:k12",
        "holdout": True,
        "note": note,
    })


#: ─────────────────────────── 数学 80 ───────────────────────────
#: A 四则混合（20）—— 纯整数，答案精确
for i in range(20):
    a, b, c = rng.randint(12, 99), rng.randint(3, 19), rng.randint(2, 9)
    op = rng.choice(["+", "-"])
    if op == "+":
        q = "%d × %d + %d 等于多少？只给数字。" % (a, b, c)
        w = a * b + c
    else:
        q = "%d × %d - %d 等于多少？只给数字。" % (a, b, c)
        w = a * b - c
    add("math", q, str(w))

#: B 打折/百分比（15）
for i in range(15):
    price = rng.choice([80, 120, 240, 360, 480, 600, 750, 980])
    pct = rng.choice([10, 15, 20, 25, 30])
    q = "一件商品原价 %d 元，打 %d 折上折（先打 8 折再减 %d%%）后是多少元？只给数字，保留两位小数。" % (
        price, 12, pct) if False else \
        "一件商品原价 %d 元，先打 8 折，再在此基础上减 %d%%，最终价格是多少元？只给数字。" % (price, pct)
    w = round(price * 0.8 * (1 - pct / 100.0), 2)
    add("math", q, ("%.2f" % w), tol=0.01, unit="元")

#: C 单位换算（10）
for i in range(10):
    km = rng.randint(3, 40)
    q = "%d 公里等于多少米？只给数字。" % km
    add("math", q, str(km * 1000), unit="米")

#: D 几何面积（10）
for i in range(10):
    a, b = rng.randint(6, 30), rng.randint(4, 20)
    if i % 2 == 0:
        q = "一个长方形长 %d 厘米、宽 %d 厘米，面积是多少平方厘米？只给数字。" % (a, b)
        add("math", q, str(a * b), unit="平方厘米")
    else:
        q = "一个三角形底 %d 厘米、高 %d 厘米，面积是多少平方厘米？只给数字。" % (a * 2, b)
        add("math", q, str(a * b), unit="平方厘米")

#: E 行程（10）
for i in range(10):
    v = rng.choice([40, 60, 75, 80, 90, 120])
    t = rng.choice([1.5, 2, 2.5, 3, 4])
    q = "一辆车以每小时 %d 公里的速度行驶 %.1f 小时，走了多少公里？只给数字。" % (v, t)
    add("math", q, ("%g" % (v * t)), tol=1e-6, unit="公里")

#: F 平均数/加权（8）
for i in range(8):
    ns = [rng.randint(60, 99) for _ in range(4)]
    q = "四个数分别是 %s，它们的平均数是多少？只给数字。" % "、".join(map(str, ns))
    add("math", q, ("%.2f" % (sum(ns) / 4.0)), tol=0.01)

#: G 竖式乘法（7）—— 多位数，答案是精确整数
for i in range(7):
    a, b = rng.randint(120, 999), rng.randint(11, 99)
    q = "%d × %d 等于多少？只给数字。" % (a, b)
    add("math", q, str(a * b))

#: ─────────────────────────── k12 40 ───────────────────────────
#: 分数加减（10）—— 答案给既约分数，同时给小数容差
def frac_str(num, den):
    from math import gcd
    g = gcd(abs(num), abs(den))
    num, den = num // g, den // g
    return "%d/%d" % (num, den) if den != 1 else str(num)

for i in range(10):
    d1 = rng.choice([3, 4, 5, 6, 8, 10])
    d2 = rng.choice([2, 3, 4, 5, 6])
    n1, n2 = rng.randint(1, d1 - 1), rng.randint(1, d2 - 1)
    num = n1 * d2 + n2 * d1
    den = d1 * d2
    q = "%d/%d + %d/%d 等于多少？请给既约分数。" % (n1, d1, n2, d2)
    add("k12", q, frac_str(num, den), tol=0.01)

#: 比例（8）
for i in range(8):
    a, b = rng.choice([(2, 3), (3, 4), (4, 5), (5, 7), (2, 5)])
    k = rng.randint(2, 12)
    q = "已知 x : %d = %d : %d，求 x。只给数字。" % (a, b * k, a * k) if False else \
        "若 %d : %d = x : %d，求 x。只给数字。" % (a, b, b * k)
    add("k12", q, str(a * k))

#: 周长面积（8）
for i in range(8):
    s = rng.randint(4, 20)
    q = "一个正方形的边长是 %d 厘米，它的周长是多少厘米？只给数字。" % s
    add("k12", q, str(4 * s), unit="厘米")

#: 时间计算（7）
for i in range(7):
    h, m = rng.randint(7, 20), rng.choice([10, 20, 25, 40, 50])
    add_min = rng.choice([35, 45, 50, 75, 90])
    t0 = h * 60 + m
    t1 = t0 + add_min
    q = "现在是 %02d:%02d，再过 %d 分钟是几点几分？用 HH:MM 回答。" % (h, m, add_min)
    add("k12", q, "%02d:%02d" % (t1 // 60 % 24, t1 % 60), note="时间题")

#: 简单应用题（7）—— 鸡兔同笼变体，答案整数
for i in range(7):
    rab = rng.randint(3, 15)
    chi = rng.randint(3, 15)
    heads = rab + chi
    legs = rab * 4 + chi * 2
    q = "笼子里有鸡和兔共 %d 只，共 %d 条腿。兔子有几只？只给数字。" % (heads, legs)
    add("k12", q, str(rab), note="应用题")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

from collections import Counter
c = Counter(r["dim"] for r in rows)
print("写出 %s" % OUT)
print("  math %d · k12 %d · 合计 %d" % (c["math"], c["k12"], len(rows)))
print("\n抽样 4 条：")
for r in rows[:2] + rows[80:82]:
    print("  [%s] %s  ->  %s" % (r["dim"], r["q"][:60], r["want"]))
