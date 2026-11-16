#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""造 25k 可验证算术 CoT + 200 题算术留出集（2026-11-16）

背景：610 的 reasoning 只有 47 题，±3 条就跨过显著线；而且实测模型「12×13」
从 156 退化成 168 并陷入循环 —— 这类**真退化** 610 测不出来。所以要两样东西：

  ① 训练数据：25k 条，全部**程序验证过答案**
     题型：加 / 减 / 乘（1×2、2×2、2×3）/ 除（整除与带余）/ 多步带括号 /
           应用题（打折、单价、行程、工效、配方缩放）
     格式：`问：…\n答：` → 分步过程 → **最后一句「所以答案是 X。」**
           （把数字放最后，判据才能稳定抽取）

  ② 留出集：200 题（每类 40），`{q, want, kind}`，用 `_grade_arith.py` 精确判分

用法：
  python ops/sft/_build_arith_25k.py --n 25000 --out E:/corpus_local/小模型语料/out/sft_arith_25k.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random

RNG = random.Random(20261116)


def fmt(x: float | int) -> str:
    if isinstance(x, int) or float(x).is_integer():
        return str(int(x))
    return f"{x:.2f}".rstrip("0").rstrip(".")


# ── 各题型：返回 (题面, 解答, 答案) ────────────────────────────────────
def gen_add() -> tuple[str, str, str]:
    a, b = RNG.randint(11, 9999), RNG.randint(11, 9999)
    res = a + b
    return (f"计算 {a} + {b}，写出过程。",
            f"{a} + {b}：\n"
            f"个位：{a % 10} + {b % 10} = {(a % 10) + (b % 10)}\n"
            f"十位：{a // 10 % 10} + {b // 10 % 10} = {a // 10 % 10 + b // 10 % 10}\n"
            f"合起来：{a} + {b} = {res}。\n所以答案是 {res}。", str(res))


def gen_sub() -> tuple[str, str, str]:
    a = RNG.randint(50, 9999)
    b = RNG.randint(11, a)
    res = a - b
    return (f"计算 {a} - {b}，写出过程。",
            f"{a} - {b}：\n"
            f"个位：{a % 10} - {b % 10}（不够向十位借 1）\n"
            f"十位：{a // 10 % 10} - {b // 10 % 10}\n"
            f"合起来：{a} - {b} = {res}。\n所以答案是 {res}。", str(res))


def gen_mul() -> tuple[str, str, str]:
    style = RNG.choice(("1x2", "2x2", "2x3"))
    if style == "1x2":
        a, b = RNG.randint(2, 9), RNG.randint(11, 99)
        lo, hi = b % 10, b // 10 * 10
    elif style == "2x2":
        a, b = RNG.randint(11, 99), RNG.randint(11, 99)
        lo, hi = b % 10, b // 10 * 10
    else:
        a, b = RNG.randint(11, 99), RNG.randint(101, 999)
        lo, hi = b % 10, b // 10 * 10
    res = a * b
    return (f"计算 {a} × {b}，写出过程。",
            f"{a} × {b}：\n"
            f"把 {b} 拆成 {hi} 和 {lo}：\n"
            f"  {a} × {hi} = {a * hi}\n"
            f"  {a} × {lo} = {a * lo}\n"
            f"  相加：{a * hi} + {a * lo} = {res}\n所以答案是 {res}。", str(res))


def gen_div() -> tuple[str, str, str]:
    b = RNG.randint(2, 99)
    q = RNG.randint(2, 999)
    if RNG.random() < 0.5:                       #: 整除
        a = b * q
        return (f"计算 {a} ÷ {b}，写出过程。",
                f"{a} ÷ {b}：\n"
                f"{b} × {q} = {a}，正好整除。\n所以答案是 {q}。", str(q))
    r = RNG.randint(1, b - 1)
    a = b * q + r
    return (f"计算 {a} ÷ {b}，写出商和余数。",
            f"{a} ÷ {b}：\n"
            f"{b} × {q} = {b * q}，还差 {a - b * q}。\n"
            f"商是 {q}，余数是 {r}。\n所以答案是 商 {q} 余 {r}。",
            f"商{q}余{r}")


def gen_multi() -> tuple[str, str, str]:
    a, b, c = RNG.randint(2, 40), RNG.randint(2, 40), RNG.randint(2, 20)
    kind = RNG.choice(("ab+", "a+b*c", "(a+b)*c", "a*b-c"))
    if kind == "ab+":
        res = a * b + c
        text = f"先算乘法 {a} × {b} = {a * b}，再加 {c}：{a * b} + {c} = {res}。"
        q = f"计算 {a} × {b} + {c}，写出过程。"
    elif kind == "a+b*c":
        res = a + b * c
        text = f"先算乘法 {b} × {c} = {b * c}，再加 {a}：{a} + {b * c} = {res}。"
        q = f"计算 {a} + {b} × {c}，写出过程。"
    elif kind == "(a+b)*c":
        res = (a + b) * c
        text = (f"先算括号 {a} + {b} = {a + b}，再乘 {c}：{a + b} × {c} = {res}。")
        q = f"计算 ({a} + {b}) × {c}，写出过程。"
    else:
        if a * b <= c:
            c = max(1, a * b - 1)
        res = a * b - c
        text = f"先算乘法 {a} × {b} = {a * b}，再减 {c}：{a * b} - {c} = {res}。"
        q = f"计算 {a} × {b} - {c}，写出过程。"
    return (q, text + f"\n所以答案是 {res}。", str(res))


def gen_word() -> tuple[str, str, str]:
    style = RNG.choice(("discount", "unit", "travel", "work", "recipe"))
    if style == "discount":
        p = RNG.choice([20, 40, 60, 80, 100, 120, 200, 240, 300, 480])
        d = RNG.choice([10, 15, 20, 25, 30, 40, 50])
        off = p * d / 100
        res = p - off
        q = f"一件商品原价 {p} 元，打 {10 - d // 10 if d % 10 == 0 else d} 折出售，现价多少元？"
        q = f"一件商品原价 {p} 元，降价 {d}% 出售，现价多少元？"
        text = (f"降价的金额是 {p} × {d}% = {fmt(off)} 元，\n"
                f"现价 = {p} - {fmt(off)} = {fmt(res)} 元。")
    elif style == "unit":
        n, price = RNG.randint(3, 30), RNG.randint(2, 60)
        res = n * price
        q = f"每件 {price} 元，买 {n} 件一共多少元？"
        text = f"单价 {price} 元 × 数量 {n} = {res} 元。"
    elif style == "travel":
        v, t = RNG.choice([40, 50, 60, 80, 90, 100, 120]), RNG.randint(2, 9)
        res = v * t
        q = f"汽车每小时行驶 {v} 公里，行驶 {t} 小时，共走多少公里？"
        text = f"路程 = 速度 × 时间 = {v} × {t} = {res} 公里。"
    elif style == "work":
        n, days = RNG.randint(2, 12), RNG.randint(2, 20)
        res = n * days
        q = f"一个工人每天做 {n} 个零件，{days} 天做多少个？"
        text = f"总量 = {n} × {days} = {res} 个。"
    else:
        base, k = RNG.choice([2, 3, 4, 5]), RNG.randint(2, 8)
        res = base * k
        q = f"一份配方用 {base} 克盐，做 {k} 份需要多少克盐？"
        text = f"总量 = {base} × {k} = {res} 克。"
    return (q, text + f"\n所以答案是 {fmt(res)}。", fmt(res))


KINDS = {
    "add": gen_add, "sub": gen_sub, "mul": gen_mul,
    "div": gen_div, "multi": gen_multi, "word": gen_word,
}
MIX = {"add": 0.16, "sub": 0.16, "mul": 0.20, "div": 0.16, "multi": 0.16, "word": 0.16}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25_000)
    ap.add_argument("--out", default="sft_arith_25k.jsonl")
    ap.add_argument("--holdout", default="arith_holdout_200.jsonl")
    args = ap.parse_args()

    kinds = list(MIX)
    weights = [MIX[k] for k in kinds]
    rows, seen = [], set()
    while len(rows) < args.n:
        kind = RNG.choices(kinds, weights)[0]
        q, a, ans = KINDS[kind]()
        key = q[:70]
        if key in seen:
            continue
        seen.add(key)
        rows.append({"prompt": f"问：{q}\n答：", "answer": a, "tag": f"arith_{kind}"})

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"✅ {out}: {len(rows):,} 条 · {out.stat().st_size/1e6:.1f} MB")
    for tag in KINDS:
        print(f"   {tag:<6}{sum(1 for r in rows if r['tag'] == f'arith_{tag}'):>7}")

    #: 留出集：每类 40 题，独立随机（换个种子，避免和训练重题）
    global RNG
    RNG = random.Random(99991)
    hold, hseen = [], set()
    per = 200 // len(KINDS)
    for kind in KINDS:
        got = 0
        while got < per:
            q, _, ans = KINDS[kind]()
            if q[:70] in hseen:
                continue
            hseen.add(q[:70])
            hold.append({"q": f"问：{q}\n答：", "want": ans, "kind": kind})
            got += 1
    hp = pathlib.Path(args.holdout)
    with hp.open("w", encoding="utf-8") as f:
        for r in hold:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"✅ {hp}: {len(hold)} 题（每类 {per}）· {hp.stat().st_size/1e3:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
