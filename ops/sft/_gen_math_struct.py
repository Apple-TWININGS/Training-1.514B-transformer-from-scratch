# -*- coding: utf-8 -*-
"""Structured math items for two experiments:
  A) tool-execution SFT: prompt -> {"tool":"calc"|"table", ...}
  B) R3: prompt + gold -> teacher generates a solution, verifier keeps correct traces

Outputs JSONL with fields: id, kind, prompt, ans, expr, values, op, solution
"""
import json
import pathlib
import random

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = REPO / ".cache"
R = random.Random(20261205)
items = []


def add(kind, prompt, ans, expr="", values=None, op="", solution=""):
    items.append({"id": f"{kind}-{len(items):05d}", "kind": kind, "prompt": prompt,
                  "ans": str(ans), "expr": expr, "values": values or [], "op": op,
                  "solution": solution})


def gen_basic(n=900):
    made = 0
    while made < n:
        kind = R.randrange(6)
        if kind == 0:
            a, b = R.randint(11, 999), R.randint(11, 999)
            add("basic", f"计算：{a} + {b} =？", a + b, f"{a}+{b}")
        elif kind == 1:
            a, b = R.randint(100, 999), R.randint(1, 99)
            add("basic", f"计算：{a} - {b} =？", a - b, f"{a}-{b}")
        elif kind == 2:
            a, b = R.randint(11, 99), R.randint(2, 12)
            add("basic", f"计算：{a} × {b} =？", a * b, f"{a}*{b}")
        elif kind == 3:
            b, q = R.randint(3, 12), R.randint(2, 40)
            add("basic", f"计算：{b*q} ÷ {b} =？", q, f"{b*q}/{b}")
        elif kind == 4:
            a, b = R.randint(37, 987), R.randint(7, 29)
            add("basic", f"计算：{a} ÷ {b} 的余数是多少？", a % b, f"{a}%{b}")
        else:
            a, b, c = R.randint(11, 99), R.randint(2, 9), R.randint(2, 9)
            add("basic", f"计算：{a} + {b} × {c} =？", a + b * c, f"{a}+{b}*{c}")
        made += 1


def gen_word(n=1000):
    made = 0
    while made < n:
        k = R.randrange(9)
        if k == 0:
            p = R.randint(2, 90) * 10
            d = R.choice([4, 5, 6, 7, 8])
            ans = p * d // 10
            add("word", f"一件商品原价 {p} 元，打 {d} 折出售，现价是多少元？", ans,
                f"{p}*{d}/10", solution=f"打 {d} 折 = 原价 × {d}/10。\n{p} × {d} ÷ 10 = {ans} 元。\n答案：{ans} 元。")
        elif k == 1:
            p = R.choice([200, 300, 400, 500, 600])
            r = R.choice([10, 15, 20, 25])
            ans = p * (100 + r) // 100
            add("word", f"一件商品原价 {p} 元，涨价 {r}%，现价是多少元？", ans,
                f"{p}*({100+r})/100", solution=f"现价 = {p} × {100+r}%。\n{p} × {100+r} ÷ 100 = {ans} 元。\n答案：{ans} 元。")
        elif k == 2:
            a, x, b, y = R.randint(2, 40), R.randint(2, 40), R.randint(2, 40), R.randint(2, 40)
            ans = a * x + b * y
            add("word", f"买 {a} 个 {x} 元的本子，再买 {b} 支 {y} 元的笔，一共多少元？", ans,
                f"{a}*{x}+{b}*{y}",
                solution=f"本子 {a}×{x}={a*x}；笔 {b}×{y}={b*y}；合计 {a*x}+{b*y}={ans} 元。\n答案：{ans} 元。")
        elif k == 3:
            d = R.choice([24, 26, 28, 30, 32, 34, 36, 38])
            c = R.randint(8, 20)
            s = 2 * c + d
            add("word", f"父亲比儿子大 {d} 岁，两人年龄和是 {s} 岁，儿子多少岁？", c,
                f"({s}-{d})/2",
                solution=f"父亲=儿子+{d}，2×儿子+{d}={s}，儿子=({s}-{d})÷2={c} 岁。\n答案：{c} 岁。")
        elif k == 4:
            h = R.randint(10, 30)
            rabbit = R.randint(1, h - 1)
            chicken = h - rabbit
            legs = chicken * 2 + rabbit * 4
            add("word", f"鸡兔同笼，共 {h} 个头、{legs} 条腿，鸡有多少只？", chicken,
                f"(4*{h}-{legs})/2",
                solution=f"假设全是鸡，腿={h}×2={2*h}；多出 {legs-2*h} 条腿，兔={rabbit}；鸡={h}-{rabbit}={chicken} 只。\n答案：{chicken} 只。")
        elif k == 5:
            xs = [R.randrange(60, 101, 5) for _ in range(5)]
            ans = sum(xs) // 5
            add("word", f"五次测验成绩分别是 {'、'.join(map(str,xs))} 分，平均分是多少？", ans,
                f"({'+'.join(map(str,xs))})/5",
                solution=f"总分={'+'.join(map(str,xs))}={sum(xs)}；平均={sum(xs)}÷5={ans} 分。\n答案：{ans} 分。")
        elif k == 6:
            p = R.choice([2, 3, 4, 5]) * 100
            d = R.choice([10, 20, 25])
            ans = p - p * d // 100
            add("word", f"一件商品原价 {p} 元，降价 {d}% 出售，现价是多少元？", ans,
                f"{p}-{p}*{d}/100",
                solution=f"降价 {p}×{d}%={p*d//100}；现价 {p}-{p*d//100}={ans} 元。\n答案：{ans} 元。")
        else:
            km = R.randint(3, 30)
            add("word", f"{km} 千米等于多少米？", km * 1000, f"{km}*1000",
                solution=f"1 千米=1000 米，{km}×1000={km*1000} 米。\n答案：{km*1000} 米。")
        made += 1


def gen_table(n=700):
    made = 0
    while made < n:
        k = R.randint(3, 7)
        vals = [R.randint(10, 400) for _ in range(k)]
        op = R.choice(["sum", "max", "min", "avg", "count"])
        if op == "avg":
            vals[-1] += (-sum(vals)) % k
        if op == "sum":
            ans = sum(vals)
        elif op == "max":
            ans = max(vals)
        elif op == "min":
            ans = min(vals)
        elif op == "avg":
            ans = sum(vals) // k
        else:
            ans = sum(1 for v in vals if v > 100)
        labels = [f"项目{i+1}" for i in range(k)]
        table = "项目,金额\n" + "\n".join(f"{labels[i]},{vals[i]}" for i in range(k))
        q = {"sum": "这张表里金额的总和是多少？", "max": "金额最大的一项是多少元？",
             "min": "金额最小的一项是多少元？", "avg": f"{k} 项金额的平均值是多少元？",
             "count": "金额超过 100 的项目一共有几个？"}[op]
        add("table", table + "\n\n" + q, ans, values=vals, op=op,
            solution=f"读取金额列 {vals}，按 {op} 计算，答案：{ans}。")
        made += 1


def main():
    gen_basic()
    gen_word()
    gen_table()
    R.shuffle(items)
    OUT.mkdir(exist_ok=True)
    train = items[:1800]
    held = items[1800:]
    for name, rows in [("math_struct_train.jsonl", train), ("math_struct_heldout.jsonl", held)]:
        p = OUT / name
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(name, len(rows))
    print("sample", json.dumps(train[0], ensure_ascii=False)[:300])


if __name__ == "__main__":
    main()
