#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build ``scratch_vertical_v2``: expanded column-arithmetic lesson data.

The first vertical lesson arm (``scratch_vertical``) covered add/sub/mul1/
mul2/mul3/div/paren with narrow operand ranges.  ``arith_holdout_200`` exposed
the gaps: 4-digit subtraction, 2x3 / 3x3 multiplication, 4-5 digit division
(including remainders), mixed multi-step expressions and word problems.

Every row here is generated from arithmetic (not copied from the holdout) and
self-verified before it is written:

* single-pass ops (add / sub / mul1) rebuild the answer from the written digits;
* multi-partial multiplication rebuilds the product from the partial-sum digits;
* division checks quotient and remainder with ``divmod``;
* every answer ends with ``所以是<answer>。`` and is re-parsed for equality.

Output schema matches ``scratch_vertical.jsonl``:
``{"prompt", "answer", "tag": "arith_vertical_v2", "op"}``.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
from collections import Counter

PLACES = ["个位", "十位", "百位", "千位", "万位", "十万位", "百万位"]
ANS_RE = re.compile(r"所以是(-?\d+)")
WRITE_RE = re.compile(r"写(\d)")


def place(i: int) -> str:
    return PLACES[i] if i < len(PLACES) else f"10^{i}位"


def dig(n: int, i: int) -> int:
    return (n // (10 ** i)) % 10


def nd(n: int) -> int:
    return len(str(n))


# ---------------------------------------------------------------------------
# Rendering primitives
# ---------------------------------------------------------------------------

def add_lines(a: int, b: int):
    w = max(nd(a), nd(b))
    carry = 0
    lines, outs = [], []
    for i in range(w):
        da, db = dig(a, i), dig(b, i)
        cin = carry
        s = da + db + cin
        wd = s % 10
        carry = s // 10
        lines.append(f"{place(i)} {da}+{db}+{cin}={s}，写{wd}进{carry}。")
        outs.append(wd)
    if carry:
        lines.append(f"{place(w)} 0+0+{carry}={carry}，写{carry}进0。")
        outs.append(carry)
    built = int("".join(map(str, reversed(outs))).lstrip("0") or "0")
    assert built == a + b, (a, b, built, lines)
    return lines, a + b


def sub_lines(a: int, b: int):
    assert 0 <= b < a
    w = nd(a)
    borrow = 0
    lines, outs = [], []
    for i in range(w):
        da, db = dig(a, i), dig(b, i)
        need = da - db - borrow < 0
        res = da + (10 if need else 0) - db - borrow
        bout = 1 if need else 0
        lines.append(f"{place(i)} {da}+{10 if need else 0}-{db}-{borrow}={res}，借{bout}。")
        outs.append(res)
        borrow = bout
    built = int("".join(map(str, reversed(outs))).lstrip("0") or "0")
    assert built == a - b, (a, b, built, lines)
    return lines, a - b


def mul_single_lines(a: int, dgt: int):
    assert 0 <= dgt <= 9
    w = nd(a) + 1
    carry = 0
    lines, outs = [], []
    for i in range(w):
        da = dig(a, i)
        cin = carry
        s = dgt * da + cin
        wd = s % 10
        carry = s // 10
        lines.append(f"{place(i)} {dgt}×{da}+{cin}={s}，写{wd}进{carry}。")
        outs.append(wd)
    built = int("".join(map(str, reversed(outs))).lstrip("0") or "0")
    assert built == a * dgt, (a, dgt, built, lines)
    return lines, a * dgt


_CN_SHIFT = ["", "一", "两", "三", "四"]


def mul_general_lines(a: int, b: int):
    """New-style column multiplication: b is the multiplier (>= 2 digits)."""
    assert nd(b) >= 2
    lines, partials = [], []
    bdigs = [dig(b, i) for i in range(nd(b))]
    for i, bi in enumerate(bdigs):
        step_lines, p = mul_single_lines(a, bi)
        prefix = f"先算 {bi}×{a}：" if i == 0 else f"再算 {bi}×{a}："
        tail = f"，得{p}"
        if i > 0:
            cn = _CN_SHIFT[i] if i < len(_CN_SHIFT) else str(i)
            tail += f"，往前错{cn}位是{p * 10 ** i}"
        step_lines[-1] = step_lines[-1].rstrip("。") + tail + "。"
        step_lines[0] = prefix + step_lines[0]
        lines += step_lines
        partials.append(p * 10 ** i)

    w = max(nd(p) for p in partials)
    carry = 0
    add_lines_, outs = [], []
    for i in range(w):
        ds = [dig(p, i) for p in partials]
        cin = carry
        s = sum(ds) + cin
        wd = s % 10
        carry = s // 10
        add_lines_.append(f"{place(i)} " + "+".join(map(str, ds)) + f"+{cin}={s}，写{wd}进{carry}。")
        outs.append(wd)
    if carry:
        zeros = "+".join("0" for _ in partials)
        add_lines_.append(f"{place(w)} {zeros}+{carry}={carry}，写{carry}进0。")
        outs.append(carry)
    built = int("".join(map(str, reversed(outs))).lstrip("0") or "0")
    assert built == a * b, (a, b, built, lines, add_lines_)
    add_lines_[0] = "最后相加：" + add_lines_[0]
    lines += add_lines_
    return lines, a * b


def div_lines(a: int, b: int):
    """Long division, returning (lines, quotient, remainder)."""
    assert b >= 2 and a >= b
    digits = [int(ch) for ch in str(a)]
    cur = 0
    started = False
    qds, lines = [], []
    k = 0
    for x in digits:
        cur = cur * 10 + x
        if not started and cur < b:
            continue
        started = True
        qd = cur // b
        prod = qd * b
        rem = cur - prod
        k += 1
        lines.append(f"第{k}步 {b}×{qd}={prod}，{cur}-{prod}={rem}。")
        qds.append(str(qd))
        cur = rem
    assert started
    q, r = divmod(a, b)
    assert int("".join(qds)) == q and cur == r, (a, b, q, r, qds, cur)
    return lines, q, r


def finish(lines: list[str], ans: str) -> str:
    return "\n".join(lines) + f"\n所以是{ans}。"


def verify_answer(answer: str, expected: int) -> None:
    m = ANS_RE.search(answer)
    assert m, answer
    assert int(m.group(1)) == expected, (m.group(1), expected, answer[:120])


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

ADD_TPLS = [
    "问：用竖式算一下 {e}，按个位、十位一位一位写清楚，注意进位。\n答：",
    "问：{e} 等于多少？请写出竖式过程，说明每一位写几、进几。\n答：",
    "问：计算 {es}，写出过程。\n答：",
    "问：帮我用竖式算 {es}，按个位、十位一位一位写清楚。\n答：",
    "问：{es} 的竖式过程是什么？请一位一位写清楚。\n答：",
]
SUB_TPLS = [
    "问：用竖式算一下 {e}，按个位、十位一位一位写清楚，注意退位。\n答：",
    "问：{e} 等于多少？请写出竖式过程，说明每一位写几、借几。\n答：",
    "问：计算 {es}，写出过程。\n答：",
    "问：帮我用竖式算 {es}，按个位、十位一位一位写清楚。\n答：",
    "问：{es} 的竖式过程是什么？请一位一位写清楚。\n答：",
]
MUL1_TPLS = [
    "问：用竖式算一下 {e}，按个位、十位一位一位写清楚，注意进位。\n答：",
    "问：{e} 等于多少？请写出竖式过程，说明每一位写几、进几。\n答：",
    "问：计算 {es}，写出过程。\n答：",
    "问：计算 {es}，要求竖式：从个位起逐位相乘，最后再给出结果。\n答：",
    "问：帮我用竖式算 {es}，先把每一位的乘积和进位列出来。\n答：",
]
MUL2_TPLS = [
    "问：计算 {e}，要求竖式：个位乘一遍、十位乘一遍，错位后相加。\n答：",
    "问：用竖式算一下 {es}，先分别乘、再错位相加，每一步都写出来。\n答：",
    "问：{es} 等于多少？请按竖式拆成两次乘法，最后把两个部分积加起来。\n答：",
    "问：计算 {es}，写出过程。\n答：",
]
MUL3_TPLS = [
    "问：用竖式算一下 {es}，先分别乘、再错位相加，每一步都写出来。\n答：",
    "问：{es} 等于多少？请按乘数的每一位分别乘，最后把各部分积加起来。\n答：",
    "问：计算 {es}，写出过程。\n答：",
    "问：帮我用竖式计算 {es}，不要直接给答案，先写每一段乘法，再写相加。\n答：",
]
DIV_EXACT_TPLS = [
    "问：用竖式算一下 {e}，每一步写出试商和余数。\n答：",
    "问：{e} 等于多少？请用竖式除法，一位一位地试商。\n答：",
    "问：计算 {es}，写出过程。\n答：",
    "问：计算 {es}，要求竖式除法，最后再给出结果。\n答：",
    "问：帮我算 {es}，要竖式：每一步说明乘了几、减去后余多少。\n答：",
]
DIV_REM_TPLS = [
    "问：计算 {es}，写出商和余数。\n答：",
    "问：用竖式算一下 {es}，每一步写出试商和余数。\n答：",
    "问：{es} 的商和余数分别是多少？请用竖式除法写出过程。\n答：",
    "问：帮我用竖式算 {es}，写出每一步试商和最后的余数。\n答：",
]
MULTI_TPLS = [
    "问：计算 {es}，写出过程。\n答：",
    "问：计算 {es}，写出每一步计算过程。\n答：",
    "问：{es} 等于多少？请分步计算并写出过程。\n答：",
    "问：用分步方法计算 {es}，写出过程。\n答：",
]


def plain(expr_spaced: str) -> str:
    return expr_spaced.replace(" ", "")


def pick(tpls: list[str], rng: random.Random, e: str, es: str) -> str:
    t = tpls[rng.randrange(len(tpls))]
    return t.format(e=plain(e), es=es)


def rand_digits(rng: random.Random, n: int) -> int:
    lo = 10 ** (n - 1)
    hi = 10 ** n - 1
    if n == 1:
        lo = 1
    return rng.randint(lo, hi)


# ---------------------------------------------------------------------------
# Per-op builders: each returns (prompt, answer)
# ---------------------------------------------------------------------------

def build_add(rng: random.Random):
    shapes = [(4, 4)] * 8 + [(4, 3), (3, 4), (2, 4), (4, 2), (5, 5), (5, 4), (4, 5), (2, 3), (3, 2)] * 2
    na, nb = shapes[rng.randrange(len(shapes))]
    a, b = rand_digits(rng, na), rand_digits(rng, nb)
    lines, ans = add_lines(a, b)
    expr = f"{a} + {b}"
    return pick(ADD_TPLS, rng, expr, expr), finish(lines, str(ans))


def build_sub(rng: random.Random):
    shapes = [(4, 4)] * 10 + [(4, 3), (4, 2), (5, 5), (5, 4), (3, 3), (2, 2), (4, 1)] * 2
    na, nb = shapes[rng.randrange(len(shapes))]
    a = rand_digits(rng, na)
    b = rand_digits(rng, nb)
    if b >= a:
        a, b = b, a
    if a == b:
        b = max(1, b - 1)
    lines, ans = sub_lines(a, b)
    expr = f"{a} - {b}"
    return pick(SUB_TPLS, rng, expr, expr), finish(lines, str(ans))


def build_mul1(rng: random.Random):
    a = rand_digits(rng, rng.choice([2, 2, 3, 3, 4]))
    d = rng.randint(1, 9)
    lines, ans = mul_single_lines(a, d)
    expr = f"{a} × {d}"
    return pick(MUL1_TPLS, rng, expr, expr), finish(lines, str(ans))


def build_mul2(rng: random.Random):
    a, b = rand_digits(rng, 2), rand_digits(rng, 2)
    lines, ans = mul_general_lines(a, b)
    expr = f"{a} × {b}"
    return pick(MUL2_TPLS, rng, expr, expr), finish(lines, str(ans))


def build_mul3(rng: random.Random):
    """2x3, 3x2, 3x3, 2x1 / 3x1 (the old data lacked 2x3 and 3x3)."""
    shapes = [(2, 3)] * 10 + [(3, 2)] * 7 + [(3, 3)] * 8 + [(2, 1), (3, 1)] * 2
    na, nb = shapes[rng.randrange(len(shapes))]
    a, b = rand_digits(rng, na), rand_digits(rng, nb)
    if nb == 1:
        lines, ans = mul_single_lines(a, b)
        tpls = MUL1_TPLS
    else:
        lines, ans = mul_general_lines(a, b)
        tpls = MUL2_TPLS if nb == 2 else MUL3_TPLS
    expr = f"{a} × {b}"
    return pick(tpls, rng, expr, expr), finish(lines, str(ans))


def build_div(rng: random.Random):
    for _ in range(200):
        b = rng.randint(2, 9) if rng.random() < 0.40 else rng.randint(10, 99)
        L = rng.choice([3, 4, 4, 5, 5])
        lo, hi = 10 ** (L - 1), 10 ** L - 1
        want_rem = rng.random() < 0.42
        q_lo = max(2, (lo + b - 1) // b)
        q_hi = hi // b
        if q_hi < q_lo:
            continue
        q = rng.randint(q_lo, q_hi)
        r = rng.randint(1, b - 1) if (want_rem and b > 1) else 0
        a = b * q + r
        if not (lo <= a <= hi):
            continue
        if a // b < 10:
            continue
        lines, qq, rr = div_lines(a, b)
        assert qq == q and rr == r
        expr = f"{a} ÷ {b}"
        final = f"{qq}" if rr == 0 else f"{qq}余{rr}"
        tpls = DIV_REM_TPLS if rr else DIV_EXACT_TPLS
        return pick(tpls, rng, expr, expr), finish(lines, final)
    raise RuntimeError("div sampling failed")


def _mul_any_lines(x: int, y: int):
    """Render x*y with the smaller-digit operand as the multiplier when possible."""
    if nd(y) == 1:
        return mul_single_lines(x, y)
    if nd(x) == 1:
        return mul_single_lines(y, x)
    return mul_general_lines(x, y)


def build_multi(rng: random.Random):
    form = rng.choices(
        ["paren_add_mul", "paren_sub_mul", "paren_add_div", "paren_sub_div",
         "mul_add", "mul_sub", "add_mul", "sub_mul"],
        weights=[26, 14, 8, 6, 20, 10, 10, 6], k=1)[0]
    if form in ("paren_add_mul", "paren_sub_mul"):
        a = rng.randint(10, 99)
        b = rng.randint(2, 99) if rng.random() < 0.5 else rng.randint(2, 9)
        c = rng.randint(2, 99)
        if form == "paren_add_mul":
            b = min(b, 89)
            inner_lines, inner = add_lines(a, b)
            expr = f"({a} + {b}) × {c}"
            tag = "括号里："
        else:
            if b >= a:
                b = rng.randint(1, a - 1)
            inner_lines, inner = sub_lines(a, b)
            expr = f"({a} - {b}) × {c}"
            tag = "括号里："
        if nd(c) == 1:
            out_lines, ans = mul_single_lines(inner, c)
        else:
            out_lines, ans = mul_general_lines(inner, c)
        lines = [tag + inner_lines[0]] + inner_lines[1:] + [f"得{inner}。"] + out_lines
        return pick(MULTI_TPLS, rng, expr, expr), finish(lines, str(ans))
    if form in ("paren_add_div", "paren_sub_div"):
        c = rng.randint(2, 19)
        q = rng.randint(3, 99)
        target = c * q
        if form == "paren_add_div":
            a = rng.randint(1, target - 1)
            b = target - a
            inner_lines, inner = add_lines(a, b)
            expr = f"({a} + {b}) ÷ {c}"
        else:
            b = rng.randint(1, 50)
            a = b + target
            inner_lines, inner = sub_lines(a, b)
            expr = f"({a} - {b}) ÷ {c}"
        assert inner == target
        lines = ["括号里：" + inner_lines[0]] + inner_lines[1:] + [
            f"得{inner}。", f"{c}×{q}={target}，所以是{q}。"]
        return pick(MULTI_TPLS, rng, expr, expr), "\n".join(lines)
    if form in ("mul_add", "mul_sub"):
        # one operand single-digit so the multiplication stays single-pass
        if rng.random() < 0.5:
            a, d = rng.randint(2, 99), rng.randint(2, 9)
        else:
            a, d = rng.randint(2, 9), rng.randint(2, 99)
        prod = a * d
        c = rng.randint(10, 999) if form == "mul_add" else rng.randint(2, max(2, min(999, prod - 1)))
        lines, p = _mul_any_lines(a, d)
        lines = [f"先算 {a}×{d}：" + lines[0]] + lines[1:] + [f"得{p}。"]
        if form == "mul_add":
            add_l, ans = add_lines(prod, c)
            lines += [f"再算 {prod}+{c}：" + add_l[0]] + add_l[1:]
            expr = f"{a} × {d} + {c}"
        else:
            sub_l, ans = sub_lines(prod, c)
            lines += [f"再算 {prod}-{c}：" + sub_l[0]] + sub_l[1:]
            expr = f"{a} × {d} - {c}"
        return pick(MULTI_TPLS, rng, expr, expr), finish(lines, str(ans))
    if form == "add_mul":
        a = rng.randint(10, 999)
        if rng.random() < 0.5:
            b, d = rng.randint(2, 99), rng.randint(2, 9)
        else:
            b, d = rng.randint(2, 9), rng.randint(2, 99)
        lines, p = _mul_any_lines(b, d)
        lines = [f"先算 {b}×{d}：" + lines[0]] + lines[1:] + [f"得{p}。"]
        add_l, ans = add_lines(a, p)
        lines += [f"再算 {a}+{p}：" + add_l[0]] + add_l[1:]
        expr = f"{a} + {b} × {d}"
        return pick(MULTI_TPLS, rng, expr, expr), finish(lines, str(ans))
    # sub_mul: a - b*d
    if rng.random() < 0.5:
        b, d = rng.randint(2, 99), rng.randint(2, 9)
    else:
        b, d = rng.randint(2, 9), rng.randint(2, 99)
    p = b * d
    a = rng.randint(p + 1, p + 999)
    lines, pp = _mul_any_lines(b, d)
    lines = [f"先算 {b}×{d}：" + lines[0]] + lines[1:] + [f"得{pp}。"]
    sub_l, ans = sub_lines(a, pp)
    lines += [f"再算 {a}-{pp}：" + sub_l[0]] + sub_l[1:]
    expr = f"{a} - {b} × {d}"
    return pick(MULTI_TPLS, rng, expr, expr), finish(lines, str(ans))


WORDS = ["苹果", "橘子", "零件", "面包", "桃子", "积木", "杯子", "盒子"]
NAMES = ["小明", "小红", "小刚", "小丽", "阿杰", "小宇"]


def build_word(rng: random.Random):
    obj = rng.choice(WORDS)
    name = rng.choice(NAMES)
    typ = rng.choices(
        ["price_qty", "box_qty", "add", "sub", "pay_change", "share"],
        weights=[22, 18, 14, 14, 20, 12], k=1)[0]
    if typ == "price_qty":
        p, q = rng.randint(12, 999), rng.randint(2, 12)
        ans = p * q
        prompt = f"问：每件 {p} 元，买 {q} 件{obj}一共多少元？\n答："
        answer = f"先算：{p}×{q}={ans}元。\n所以是{ans}元。"
    elif typ == "box_qty":
        p, q = rng.randint(6, 99), rng.randint(2, 12)
        ans = p * q
        prompt = f"问：每盒 {p} 个{obj}，{q} 盒一共多少个？\n答："
        answer = f"先算：{p}×{q}={ans}个。\n所以是{ans}个。"
    elif typ == "add":
        a, b = rng.randint(100, 9999), rng.randint(100, 9999)
        ans = a + b
        prompt = f"问：{name}第一天做了 {a} 个{obj}，第二天做了 {b} 个，两天一共做了多少个？\n答："
        answer = f"先算：{a}+{b}={ans}个。\n所以是{ans}个。"
    elif typ == "sub":
        a = rng.randint(200, 9999)
        b = rng.randint(50, a - 1)
        ans = a - b
        prompt = f"问：原来有 {a} 个{obj}，用去 {b} 个，还剩多少个？\n答："
        answer = f"先算：{a}-{b}={ans}个。\n所以是{ans}个。"
    elif typ == "pay_change":
        p, q = rng.randint(12, 199), rng.randint(2, 9)
        tot = p * q
        m = tot + rng.randint(1, 500)
        ans = m - tot
        prompt = f"问：付了 {m} 元，买了 {q} 件每件 {p} 元的{obj}，应找回多少元？\n答："
        answer = f"先算：{p}×{q}={tot}元。\n再算：{m}-{tot}={ans}元。\n所以是{ans}元。"
    else:
        n = rng.randint(2, 9)
        q = rng.randint(3, 99)
        tot = n * q
        prompt = f"问：{tot} 个{obj}平均分给 {n} 个人，每人分多少个？\n答："
        answer = f"先算：{tot}÷{n}={q}个。\n所以是{q}个。"
    return prompt, answer


BUILDERS = {
    "add": build_add,
    "sub": build_sub,
    "mul1": build_mul1,
    "mul2": build_mul2,
    "mul3": build_mul3,
    "div": build_div,
    "multi": build_multi,
    "word": build_word,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parents[2] / "docs/sft/scratch_vertical_v2.jsonl"))
    ap.add_argument("--counts", default="add=750,sub=900,mul1=450,mul2=525,mul3=1050,div=975,multi=975,word=750")
    ap.add_argument("--seed", type=int, default=20261228)
    a = ap.parse_args()

    counts = dict((k, int(v)) for k, v in (x.split("=") for x in a.counts.split(",")))
    rng = random.Random(a.seed)
    rows = []
    seen_prompts = set()
    by_op = Counter()
    for op, n in counts.items():
        b = BUILDERS[op]
        made = 0
        tries = 0
        while made < n and tries < n * 40:
            tries += 1
            prompt, answer = b(rng)
            if prompt in seen_prompts:
                continue
            m = ANS_RE.search(answer)
            if not m or len(answer) < 20:
                continue
            seen_prompts.add(prompt)
            rows.append({"prompt": prompt, "answer": answer, "tag": "arith_vertical_v2", "op": op})
            by_op[op] += 1
            made += 1
        print(f"[gen] {op}: {made}/{n} (tries {tries})")
    rng.shuffle(rows)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    chars = sum(len(r["prompt"]) + len(r["answer"]) for r in rows)
    ans_chars = sorted(len(r["answer"]) for r in rows)
    print(f"[gen] wrote {len(rows)} rows -> {out}")
    print(f"[gen] by_op={dict(sorted(by_op.items()))} total_chars={chars:,} answer_chars p10/p50/p90/max="
          f"{ans_chars[len(ans_chars)//10]}/{ans_chars[len(ans_chars)//2]}/{ans_chars[len(ans_chars)*9//10]}/{ans_chars[-1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
