# -*- coding: utf-8 -*-
"""Build HardSFT v0: arithmetic + table SFT data for Laniakea (1.5B).

Design follows the "structure over volume" recipe:
  - pure arithmetic warmup items (with optional strict output)
  - word problems with explicit solution traces + distractors
  - table tasks with anonymised headers / operation sketch
  - strict-output variants ("只输出数字", no JSON)

Held-out: HardBench v0 uses seed 20261202 and different templates; this uses
seed 20261203 and generates fresh numbers, so HardBench stays a test set.
"""
import csv
import io
import json
import pathlib
import random

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = REPO / ".cache" / "hard_sft_v0.jsonl"
R = random.Random(20261203)
seen = set()
rows = []


def add(tag, prompt, answer):
    key = (prompt, answer)
    if key in seen or len(prompt) > 900:
        return
    seen.add(key)
    rows.append({"prompt": prompt, "answer": answer, "tag": tag})


# ───────────────────────── pure arithmetic ─────────────────────────
def gen_basic(n=1500):
    made = 0
    while made < n:
        kind = R.randrange(6)
        if kind == 0:
            a, b = R.randint(11, 999), R.randint(11, 999)
            q, ans = f"计算：{a} + {b} =？", a + b
        elif kind == 1:
            a, b = R.randint(100, 999), R.randint(1, 99)
            q, ans = f"计算：{a} - {b} =？", a - b
        elif kind == 2:
            a, b = R.randint(11, 99), R.randint(2, 12)
            q, ans = f"计算：{a} × {b} =？", a * b
        elif kind == 3:
            b, ans = R.randint(3, 12), R.randint(2, 40)
            a = b * ans
            q = f"计算：{a} ÷ {b} =？"
        elif kind == 4:
            a, b = R.randint(37, 987), R.randint(7, 29)
            q, ans = f"计算：{a} ÷ {b} 的余数是多少？", a % b
        else:
            a, b, c = R.randint(11, 99), R.randint(2, 9), R.randint(2, 9)
            q, ans = f"计算：{a} + {b} × {c} =？", a + b * c
        body = q.split("：", 1)[1].replace("？", "").strip()
        add("hard_arith_basic", q + "请写出计算过程，最后一行写“答案：数字”。",
            f"计算：{body}\n答案：{ans}")
        if R.random() < 0.5:
            add("hard_arith_basic_strict", q + "只输出数字，不要过程。", str(ans))
        made += 1


# ───────────────────────── word problems ─────────────────────────
DISTRACT = ["（仓库里还有一批旧包装。）", "（这项活动是上周开始的。）",
            "（旁边的货架已经清空。）", "（负责人姓王。）"]


def trace(discount_p, discount, ans):
    return f"打 {discount} 折就是按原价的 {discount / 10} 计算。\n{discount_p} × {discount} ÷ 10 = {ans} 元。\n答案：{ans} 元。"


def gen_word(n=1800):
    made = 0
    while made < n:
        kind = R.randrange(10)
        dis = R.choice(DISTRACT) if R.random() < 0.35 else ""
        if kind == 0:
            p = R.randint(2, 90) * 10
            d = R.choice([4, 5, 6, 7, 8])
            if p * d % 10:
                continue
            ans = p * d // 10
            q = f"一件商品原价 {p} 元，打 {d} 折出售，现价是多少元？{dis}"
            a = trace(p, d, ans)
        elif kind == 1:
            p = R.choice([200, 300, 400, 500, 600])
            r = R.choice([10, 15, 20, 25, 30])
            ans = p * (100 + r) // 100
            q = f"一件商品原价 {p} 元，涨价 {r}%，现价是多少元？{dis}"
            a = f"涨价 {r}% 就是按原价的 {100 + r}% 计算。\n{p} × {100 + r} ÷ 100 = {ans} 元。\n答案：{ans} 元。"
        elif kind == 2:
            a1, x, b1, y = R.randint(2, 40), R.randint(2, 40), R.randint(2, 40), R.randint(2, 40)
            ans = a1 * x + b1 * y
            q = f"买 {a1} 个 {x} 元的本子，再买 {b1} 支 {y} 元的笔，一共多少元？{dis}"
            a = f"本子：{a1} × {x} = {a1 * x} 元。\n笔：{b1} × {y} = {b1 * y} 元。\n合计：{a1 * x} + {b1 * y} = {ans} 元。\n答案：{ans} 元。"
        elif kind == 3:
            d = R.choice([24, 26, 28, 30, 32, 34, 36, 38])
            c = R.randint(8, 20)
            s = 2 * c + d
            q = f"父亲比儿子大 {d} 岁，两人年龄和是 {s} 岁，儿子多少岁？{dis}"
            a = f"父亲 = 儿子 + {d}，所以 2 × 儿子 + {d} = {s}。\n儿子 = ({s} - {d}) ÷ 2 = {c} 岁。\n答案：{c} 岁。"
            ans = c
        elif kind == 4:
            h = R.randint(10, 30)
            rabbit = R.randint(1, h - 1)
            chicken = h - rabbit
            legs = chicken * 2 + rabbit * 4
            q = f"鸡兔同笼，共 {h} 个头、{legs} 条腿，鸡有多少只？{dis}"
            a = f"假设全是鸡，腿数 = {h} × 2 = {2 * h}。\n多出的腿 = {legs} - {2 * h} = {legs - 2 * h}，每只兔多 2 条腿，所以兔 = {rabbit} 只。\n鸡 = {h} - {rabbit} = {chicken} 只。\n答案：{chicken} 只。"
            ans = chicken
        elif kind == 5:
            base = R.randrange(60, 81, 5)
            xs = [base] + [R.randrange(60, 101, 5) for _ in range(4)]
            R.shuffle(xs)
            ans = sum(xs) // 5
            q = f"五次测验成绩分别是 {'、'.join(map(str, xs))} 分，平均分是多少？{dis}"
            a = f"总分 = {' + '.join(map(str, xs))} = {sum(xs)} 分。\n平均分 = {sum(xs)} ÷ 5 = {ans} 分。\n答案：{ans} 分。"
        elif kind == 6:
            a, b = R.randint(100, 900), R.randint(7, 29)
            q_, r = divmod(a, b)
            q = f"{a} 除以 {b} 的余数是多少？{dis}"
            a = f"{a} ÷ {b} = {q_} 余 {r}。\n答案：{r}。"
            ans = r
        elif kind == 7:
            h, m, plus = R.randint(6, 22), R.choice([5, 10, 15, 20, 25]), R.choice([40, 50, 75, 90])
            total = h * 60 + m + plus
            ans = f"{total // 60:02d}:{total % 60:02d}"
            q = f"{h} 点 {m:02d} 分开始，{plus} 分钟后是几点几分？{dis}"
            a = f"{h}:{m:02d} + {plus} 分钟 = {ans}。\n答案：{ans}。"
        elif kind == 8:
            km = R.randint(3, 30)
            ans = km * 1000
            q = f"{km} 千米等于多少米？{dis}"
            a = f"1 千米 = 1000 米，所以 {km} × 1000 = {ans} 米。\n答案：{ans} 米。"
        else:
            p = R.choice([2, 3, 4, 5]) * 100
            d = R.choice([10, 20, 25])
            off = p * d // 100
            ans = p - off
            q = f"一件商品原价 {p} 元，降价 {d}% 出售，现价是多少元？{dis}"
            a = f"降价金额 = {p} × {d} ÷ 100 = {off} 元。\n现价 = {p} - {off} = {ans} 元。\n答案：{ans} 元。"
        add("hard_arith_word", q + "请分步计算，最后写“答案：数字”。", a)
        if R.random() < 0.5:
            add("hard_arith_word_strict", q + "只输出最终数字，不要过程。", str(ans))
        made += 1


# ───────────────────────── table tasks ─────────────────────────
def table_text(headers, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(headers)
    for r in rows:
        w.writerow(r)
    return buf.getvalue().strip()


def gen_table(n=1200):
    made = 0
    while made < n:
        kind = R.choice(["sum", "max", "min", "avg", "count", "sum_anon", "avg_anon"])
        k = R.randint(3, 7)
        vals = [R.randint(10, 400) for _ in range(k)]
        if kind in ("avg", "avg_anon"):
            s = sum(vals)
            vals[-1] += (-s) % k
        anon = kind.endswith("anon") or R.random() < 0.3
        headers = ["A", "B"] if anon else ["项目", "金额"]
        labels = [f"X{i+1}" for i in range(k)] if anon else [f"项目{i+1}" for i in range(k)]
        table = table_text(headers, [(labels[i], vals[i]) for i in range(k)])
        col = "B" if anon else "金额"
        if kind in ("sum", "sum_anon"):
            ans = sum(vals)
            q = f"求 {col} 列的总和。"
            sketch = f"操作草图：定位 {col} 列，把该列 {k} 个数字相加。"
            a = f"第 1 步：找到 {col} 列。\n第 2 步：{' + '.join(map(str, vals))} = {ans}。\n答案：{ans}。"
        elif kind in ("max", "min"):
            ans = max(vals) if kind == "max" else min(vals)
            q = f"求 {col} 列的最大值。" if kind == "max" else f"求 {col} 列的最小值。"
            sketch = f"操作草图：比较 {col} 列所有数字，找{'最大' if kind == 'max' else '最小'}的一个。"
            a = f"第 1 步：{col} 列数字是 {', '.join(map(str, vals))}。\n第 2 步：{'最大' if kind == 'max' else '最小'}值是 {ans}。\n答案：{ans}。"
        elif kind in ("avg", "avg_anon"):
            ans = sum(vals) // k
            q = f"求 {col} 列的平均值。"
            sketch = f"操作草图：先求 {col} 列总和，再除以 {k}。"
            a = f"第 1 步：总和 = {' + '.join(map(str, vals))} = {sum(vals)}。\n第 2 步：平均 = {sum(vals)} ÷ {k} = {ans}。\n答案：{ans}。"
        else:
            ans = sum(1 for v in vals if v > 100)
            q = f"求 {col} 列中大于 100 的数值有多少个。"
            sketch = f"操作草图：逐个检查 {col} 列数字是否大于 100，计数。"
            a = f"第 1 步：{col} 列数字是 {', '.join(map(str, vals))}。\n第 2 步：大于 100 的有 {ans} 个。\n答案：{ans}。"
        prompt = f"{table}\n\n{q}\n{sketch}\n请分步计算，最后写“答案：数字”。"
        add("hard_table", prompt, a)
        if R.random() < 0.5:
            add("hard_table_strict", f"{table}\n\n{q}\n只输出最终数字，不要过程。", str(ans))
        made += 1


# ───────────────────────── strict-output routing ─────────────────────────
def gen_format(n=500):
    made = 0
    while made < n:
        a, b = R.randint(11, 99), R.randint(2, 9)
        kind = made % 4
        if kind == 0:
            add("hard_format", f"只输出数字，不要解释：{a} × {b} 等于多少？", str(a * b))
        elif kind == 1:
            add("hard_format", f"请只输出一个数字，不要写过程、不要输出 JSON：{a} + {b} 等于多少？", str(a + b))
        elif kind == 2:
            add("hard_format", f"下面这道题只要最终答案：{a} × 3 + {b} =？只输出数字。", str(a * 3 + b))
        else:
            add("hard_format", f"回答格式：只允许数字。题目：{a} × {b} - {a} =？", str(a * b - a))
        made += 1


def main():
    gen_basic()
    gen_word()
    gen_table()
    gen_format()
    R.shuffle(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print("rows", len(rows), Counter(r["tag"] for r in rows))
    print("sample:", json.dumps(rows[0], ensure_ascii=False)[:400])


if __name__ == "__main__":
    main()
