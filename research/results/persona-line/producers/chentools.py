"""陈深的外挂工具层：**算术** 与 **日期/时间**。

## 为什么要有这层

250M 那条线在算术上被两件事卡住，都不是"智商"问题：
  · **容量**：已否掉（336M 在拟合更好的前提下，算术反而低 14 分）；
  · **分词器**：竖式的**列对齐是按字符立的**，而 BPE 一个 token 吃 1.16 个字，
    多列对齐时 token 边界和列边界不再重合 ⇒ 长竖式（三位加减、两位×两位）掉得最狠。
而 250M 在「人格 10/10、换皮 8/11」上反而全是满分/新高。

⇒ 结论很直接：**让模型干它擅长的（像个人），算术和日期这种有唯一正确答案的，
   外挂一个确定性工具。** 成本 0，正确率 100%。

## 设计要点：**输出格式逐字模仿模型自己的竖式**

这是这层唯一的难点。如果工具直接答 `282`，用户一眼就看出来"这不像陈深写的"。
所以格式是从 `exam-xl-v2.json` 里 r24b 的**真实输出**里量出来的，逐字对齐：

```
加法  47+6=?      → 个位 7+6+0=13，写3进1；十位 4+0+1=5，写5进0。所以是53。
减法  54-7=?      → 个位 4+10-7-0=7，借1；十位 5+0-0-1=4，借0。所以是47。
乘(2×1) 47×6=?    → 个位 6×7+0=42，写2进4；十位 6×4+4=28，写8进2；百位 6×0+2=2，写2进0。所以是282。
乘(1×1) 6×7=?     → 42。
乘(2×2) 13×14=?   → 先算 4×13：…得52。再算 1×13：…得13，往前错一位是130。最后相加：…。所以是182。
除法  144÷12=?    → 第1步 12×1=12，14-12=2；第2步 12×2=24，24-24=0。所以是12。
括号  (2+3)×4=?   → 括号里：个位 2+3+0=5，写5进0。得5。个位 4×5+0=20，写0进2；十位 4×0+2=2，写2进0。所以是20。
```

**注意加法里被加数不足的位写 `+0`**（`47+6` 的十位是 `4+0+1`）——
这不是省事，是位置上必须有个数才对齐。整段格式的每一处都是照着真输出抄的。

## 自检

`_selftest()` 会对 13 级梯子的典型题逐条比对答案。跑法：
    python chentools.py
"""
from __future__ import annotations

import datetime
import re
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

#: 位名。最高支持到亿，够用了。
_POS = "个十百千万亿"


def _posname(i: int) -> str:
    return _POS[i] if i < len(_POS) else f"10^{i}"


# ────────────────────────── 竖式模仿器 ──────────────────────────
def _add_scratch(a: int, b: int) -> str:
    """加法：`个位 3+4+0=7，写7进0；十位 2+0+0=2，写2进0。所以是27。`"""
    sa, sb = str(a), str(b)
    n = max(len(sa), len(sb))
    da, db = sa.zfill(n), sb.zfill(n)
    segs, carry = [], 0
    for i in range(n - 1, -1, -1):
        col = n - 1 - i
        x, y = int(da[i]), int(db[i])
        s = x + y + carry
        segs.append(f"{_posname(col)}位 {x}+{y}+{carry}={s}，写{s % 10}进{s // 10}")
        carry = s // 10
    if carry:
        segs.append(f"{_posname(n)}位 0+0+{carry}={carry}，写{carry}进0")
    return "；".join(segs) + f"。所以是{a + b}。"


def _sub_scratch(a: int, b: int) -> str:
    """减法：`个位 4+10-7-0=7，借1；十位 5+0-0-1=4，借0。所以是47。`

    逐列：不够减就 `+10` 并借 1，够减就 `+0` 且借 0 —— **借位标记也写出来**，
    这正是模型的写法（不是只算结果）。
    """
    sa, sb = str(a), str(b)
    n = max(len(sa), len(sb))
    da, db = sa.zfill(n), sb.zfill(n)
    segs, borrow = [], 0
    for i in range(n - 1, -1, -1):
        col = n - 1 - i
        x, y = int(da[i]), int(db[i])
        if x < y + borrow:
            s = x + 10 - y - borrow
            segs.append(f"{_posname(col)}位 {x}+10-{y}-{borrow}={s}，借1")
            borrow = 1
        else:
            s = x - y - borrow
            segs.append(f"{_posname(col)}位 {x}+0-{y}-{borrow}={s}，借0")
            borrow = 0
    return "；".join(segs) + f"。所以是{a - b}。"


def _mul_cols(a: int, b: int) -> tuple[list[str], int]:
    """一位数 b 乘多位数 a 的逐列过程。返回（段列表, 部分积）。"""
    sa = str(a)
    n = len(sa)
    segs, carry = [], 0
    i = 0
    while i < n or carry:
        col = i
        x = int(sa[n - 1 - i]) if i < n else 0
        s = b * x + carry
        segs.append(f"{_posname(col)}位 {b}×{x}+{carry}={s}，写{s % 10}进{s // 10}")
        carry = s // 10
        i += 1
        if i > 12:
            break
    return segs, a * b


def _mul_scratch(a: int, b: int) -> str:
    """乘法分三种：1×1 只给结果；2×1 单段竖式；2×2 先算/再算/最后相加。"""
    if a < 10 and b < 10:
        return f"{a * b}。"          # 表内乘法：模型只回一个数（实测 6×7=? → 「42。」）
    sa, sb = str(a), str(b)
    if len(sa) == 1:                 # 规范成「多位数 × 一位数」
        a, b, sa, sb = b, a, sb, sa
    if len(sb) == 1:
        segs, tot = _mul_cols(a, b)
        return "；".join(segs) + f"。所以是{tot}。"
    # 两位×两位：逐位求部分积，再错位相加
    parts = []
    for j, ch in enumerate(reversed(sb)):
        bj = int(ch)
        if bj == 0:
            continue
        segs, tot = _mul_cols(a, bj)
        shift = tot * (10 ** j)
        tail = f"，得{tot}" + (f"，往前错一位是{shift}" if j else "")
        parts.append((segs, tot, shift, tail))
    out = []
    for k, (segs, tot, shift, tail) in enumerate(parts):
        out.append(("先算 " if k == 0 else "再算 ") + f"{sb[len(sb) - 1 - k]}×{a}："
                   + "；".join(segs) + tail)
    total = a * b
    # 最后相加：把各错位部分积按列相加
    maxlen = max(len(str(p[2])) for p in parts)
    cols = [0] * maxlen
    for _, _, shift, _ in parts:
        ss = str(shift).zfill(maxlen)
        for i, ch in enumerate(ss):
            cols[i] += int(ch)
    segs2, carry = [], 0
    for i in range(maxlen - 1, -1, -1):
        col = maxlen - 1 - i
        s = cols[i] + carry
        segs2.append(f"{_posname(col)}位 {cols[i]}+{carry}={s}，写{s % 10}进{s // 10}"
                     if carry else
                     f"{_posname(col)}位 {cols[i]}+0={s}，写{s % 10}进{s // 10}")
        carry = s // 10
    if carry:
        segs2.append(f"{_posname(maxlen)}位 0+0+{carry}={carry}，写{carry}进0")
    out.append("最后相加：" + "；".join(segs2))
    return "。".join(out) + f"。所以是{total}。"


def _div_scratch(a: int, b: int) -> str:
    """除法（整除）：`第1步 12×1=12，14-12=2；第2步 12×2=24，24-24=0。所以是12。`

    ⚠️ **前导零要吞掉**：`144÷12` 从 `1` 开始算时 `1 < 12`，那一格不产生商位，
    模型是从 **`14`** 起算的（实测）。所以第一个商位出现之前，`cur < b` 就跳过；
    一旦开始，`cur < b` 必须老老实实写 `×0`（`1204÷4` 中间那格就是 0）。
    第一版没吞前导零，输出成了 `第1步 12×0=0，1-0=1；…` —— 结果对、过程不像模型写的。
    """
    if b == 0 or a % b:
        return f"{a} ÷ {b} 除不尽。" if b else "除数不能是 0。"
    s = str(a)
    segs, rem, k, started = [], 0, 0, False
    for ch in s:
        cur = rem * 10 + int(ch)
        if not started and cur < b:
            rem = cur
            continue
        started = True
        q = cur // b
        k += 1
        segs.append(f"第{k}步 {b}×{q}={b * q}，{cur}-{b * q}={cur - b * q}")
        rem = cur - b * q
    return "；".join(segs) + f"。所以是{a // b}。"


def _paren_scratch(a: int, b: int, c: int, op_in: str, op_out: str) -> str:
    """括号题：先算括号里，再算外面。

    ⚠️ 外层乘法**一律走 `_mul_cols`**，不要给 `inner < 10` 开小灶。
    第一版就是给小数字单独写了一句，结果 `(2+3)×4` 少了 `十位 4×0+2=2，写2进0`
    那一格 —— 而模型真输出里是有的（进位那一列照样写出来）。
    """
    inner = a + b if op_in == "+" else a - b
    inner_seg = (_add_scratch(a, b) if op_in == "+" else _sub_scratch(a, b))
    inner_seg = inner_seg.rstrip("。").split("。所以是")[0]
    if op_out != "×":
        return _div_scratch(inner, c)
    segs, _ = _mul_cols(inner, c)
    return f"括号里：{inner_seg}。得{inner}。" + "；".join(segs) + f"。所以是{inner * c}。"


# ────────────────────────── 题目解析 ──────────────────────────
_NUM = r"\d+"
_OPS = {"+": "+", "-": "-", "−": "-", "×": "×", "x": "×", "X": "×", "*": "×",
        "÷": "÷", "/": "÷"}


def _clean(q: str) -> str:
    q = q.strip()
    q = re.sub(r"^问[:：]\s*", "", q)
    q = re.sub(r"\n\s*答[:：]\s*$", "", q)
    return q.strip().rstrip("？?。").strip()


def _arith(q: str) -> str | None:
    #: 尾缀统一：`=?` / `=？` / `等于几` / `是多少` / 什么都没有
    TAIL = r"(?:\s*=\s*[?？]?|\s*等于\s*几\s*[?？]?|\s*是多少\s*[?？]?|\s*[?？])?\s*$"
    # 括号题：(2+3)×4 / (7+5)×3 / (12+8)÷5
    m = re.fullmatch(rf"[（(]\s*(\d+)\s*([+\-−])\s*(\d+)\s*[）)]\s*([×xX*÷/])\s*(\d+)" + TAIL, q)
    if m:
        a, opi, b, opo, c = int(m.group(1)), m.group(2), int(m.group(3)), \
            _OPS[m.group(4)], int(m.group(5))
        if opi == "-" and a < b:
            return None
        inner = a + b if opi == "+" else a - b
        if opo == "÷" and (c == 0 or inner % c):
            return None
        return _paren_scratch(a, b, c, opi, opo)
    # 中文动词：100加5 / 500乘以15 / 48除以6（含尾缀）
    m = re.fullmatch(rf"(\d+)\s*([加减乘除])\s*(?:以)?\s*(\d+)" + TAIL, q)
    if m:
        op = {"加": "+", "减": "-", "乘": "×", "除": "÷"}[m.group(2)]
        q = f"{m.group(1)}{op}{m.group(3)}"
    # 标准式：47+6 / 54-7 / 47×6 / 144÷12
    m = re.fullmatch(rf"(\d+)\s*([+\-−×xX*÷/])\s*(\d+)" + TAIL, q)
    if not m:
        return None
    a, op, b = int(m.group(1)), _OPS[m.group(2)], int(m.group(3))
    if op == "+":
        return _add_scratch(a, b)
    if op == "-":
        return None if a < b else _sub_scratch(a, b)
    if op == "×":
        return _mul_scratch(a, b)
    if op == "÷":
        return _div_scratch(a, b)
    return None


# ────────────────────────── 日期 / 时间 ──────────────────────────
_WK = "一二三四五六日"
_CN = "零一二三四五六七八九"


def _cn_date(d: datetime.date) -> str:
    def y(n):
        return "".join(_CN[int(c)] for c in str(n)) + "年"
    def md(n):
        if n < 10:
            return _CN[n]
        if n == 10:
            return "十"
        return ("十" + _CN[n % 10]) if n < 20 else (_CN[n // 10] + "十" + (_CN[n % 10] if n % 10 else ""))
    return f"{y(d.year)}{md(d.month)}月{md(d.day)}日"


def _time(q: str, now: datetime.datetime) -> str | None:
    if re.search(r"(今天|今日).*(几号|几月几号|什么日子|日期|多少号)", q) or q in ("今天几号", "今天几月几号"):
        return f"今天是{_cn_date(now.date())}，星期{_WK[now.weekday()]}。"
    if re.search(r"(今天|今日).*(星期几|周几|礼拜几)", q):
        return f"今天星期{_WK[now.weekday()]}。"
    if re.search(r"(现在|此刻|当前).*(几点|时间|时辰)", q) or q in ("现在几点", "几点了"):
        return f"现在是{now.hour}点{now.minute:02d}分。"
    if re.search(r"今年.*(哪一年|什么年|是几几年)", q):
        return f"今年是{now.year}年。"
    if re.search(r"(今天|今日).*(是哪年|是几几年)", q):
        return f"今天是{_cn_date(now.date())}。"
    return None


# ────────────────────────── 对外入口 ──────────────────────────
def try_answer(prompt: str, now: datetime.datetime | None = None) -> dict | None:
    """给一句题面，能外挂就返回 {'text','tool'}；不能就返回 None（交回模型）。"""
    q = _clean(prompt)
    if not q or len(q) > 60:
        return None
    now = now or datetime.datetime.now()
    t = _time(q, now)
    if t is not None:
        return {"text": t, "tool": "time"}
    a = _arith(q)
    if a is not None:
        return {"text": a, "tool": "arith"}
    return None


def _selftest() -> int:
    """13 级梯子的典型题逐条比对 —— **期望值抄自 r24b 的真实输出**。"""
    CASES = [
        ("23+4=?",        "27",  "个位 3+4+0=7，写7进0；十位 2+0+0=2，写2进0。所以是27。"),
        ("47+6=?",        "53",  "个位 7+6+0=13，写3进1；十位 4+0+1=5，写5进0。所以是53。"),
        ("256+178=?",     "434", None),
        ("54-7=?",        "47",  "个位 4+10-7-0=7，借1；十位 5+0-0-1=4，借0。所以是47。"),
        ("703-256=?",     "447", None),
        ("6×7=?",         "42",  "42。"),
        ("47×6=?",        "282", "个位 6×7+0=42，写2进4；十位 6×4+4=28，写8进2；百位 6×0+2=2，写2进0。所以是282。"),
        ("23×4=?",        "92",  "个位 4×3+0=12，写2进1；十位 4×2+1=9，写9进0。所以是92。"),
        ("13×14=?",       "182", None),
        ("144÷12=?",      "12",  "第1步 12×1=12，14-12=2；第2步 12×2=24，24-24=0。所以是12。"),
        ("96÷8=?",        "12",  "第1步 8×1=8，9-8=1；第2步 8×2=16，16-16=0。所以是12。"),
        ("(2+3)×4=?",     "20",  "括号里：个位 2+3+0=5，写5进0。得5。个位 4×5+0=20，写0进2；十位 4×0+2=2，写2进0。所以是20。"),
        ("(7+5)×3=?",     "36",  "括号里：个位 7+5+0=12，写2进1；十位 0+0+1=1，写1进0。得12。个位 3×2+0=6，写6进0；十位 3×1+0=3，写3进0。所以是36。"),
        ("100加5等于几",   "105", None),
        ("48除以6=?",      "8",   None),
    ]
    bad = 0
    for q, want, exact in CASES:
        r = try_answer(q + "\n答：") or {}
        got = r.get("text", "")
        ok = got.rstrip("。").endswith(want) or f"所以是{want}。" in got or got == f"{want}。"
        note = ""
        if exact is not None:
            if got != exact:
                ok = False
                note = f"  ← 格式不逐字一致\n        实际: {got}\n        期望: {exact}"
        print(f"  {'✅' if ok else '❌'} {q:<16} → {got[:70]}{note}")
        bad += 0 if ok else 1
    print()
    for q in ("今天几号？", "现在几点？", "今天星期几？"):
        print(f"  ·  {q:<10} → {(try_answer(q) or {}).get('text')}")
    print()
    print(f"  {'✅ 全部通过' if not bad else f'❌ {bad} 条不通过'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(_selftest())
