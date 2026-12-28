#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Synthetic logic training data for the V27 "arith + logic = 80% of tokens" arm.

Skills mirror the logic probe subjects but with fresh instances (different
numbers / names / option orders):
  sequence, numerical, ordering, truth_teller, conditional, syllogism.
Each row is written as a gated-style JSONL row: prompt / answer / tag=logic_train.
The generator skips any prompt that exactly matches a local eval item.
"""
from __future__ import annotations

import itertools
import json
import os
import pathlib
import random
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(os.environ.get("LOGIC_OUT", str(ROOT / ".cache/new_expert_work/logic_train_v27.jsonl")))
R = random.Random(20261228)


def norm(s: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", (s or "").lower())


NUM_SUFFIX = "请简要写出推理，最后以“答案：数字”结尾。"
MCQ_SUFFIX = "请简要写出推理，最后以“答案：字母”结尾。"
_SUFFIX_NORMS = (
    "只输出数字", "只输出选项字母",
    norm(NUM_SUFFIX), norm(MCQ_SUFFIX),
)


def strip_out_suffix(n: str) -> str:
    changed = True
    while changed:
        changed = False
        for s in _SUFFIX_NORMS:
            if s and n.endswith(s):
                n = n[:-len(s)]
                changed = True
    return n


def _load_eval_prompts() -> set[str]:
    out: set[str] = set()
    paths = list((ROOT / "docs/bench").glob("expert_probes_v*/*.jsonl"))
    paths += [ROOT / "docs/bench/expert_suite_v23.jsonl", ROOT / "docs/bench/general140_v24.jsonl"]
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            q = r.get("q") or r.get("prompt") or ""
            if q:
                out.add(norm(q))
    return out


EVAL = _load_eval_prompts()
EVAL_STEMS = {strip_out_suffix(x) for x in EVAL}
EVAL_SH: list[set[str]] = []
EVAL_SH_INDEX: dict[str, list[int]] = {}
for _stem in EVAL_STEMS:
    if len(_stem) >= 8:
        _sh = {_stem[i:i + 8] for i in range(len(_stem) - 7)}
        _idx = len(EVAL_SH)
        EVAL_SH.append(_sh)
        for _g in _sh:
            EVAL_SH_INDEX.setdefault(_g, []).append(_idx)
ROWS: list[dict] = []
SEEN: set[str] = set()


def emit(prompt: str, answer: str) -> bool:
    prompt = prompt.replace("只输出数字。", NUM_SUFFIX).replace("只输出选项字母。", MCQ_SUFFIX)
    n = norm(prompt)
    stem = strip_out_suffix(n)
    if n in EVAL or stem in EVAL_STEMS or stem in SEEN:
        return False
    sh = {stem[i:i + 8] for i in range(max(0, len(stem) - 7))}
    if len(sh) >= 4:
        cand: set[int] = set()
        for g in sh:
            if g in EVAL_SH_INDEX:
                cand.update(EVAL_SH_INDEX[g])
        for i in cand:
            es = EVAL_SH[i]
            inter = len(sh & es)
            if inter and (inter / len(sh) >= 0.7 or inter / len(es) >= 0.7):
                return False
    SEEN.add(stem)
    ROWS.append({"prompt": prompt, "answer": answer, "tag": "logic_train"})
    return True


# ---------------------------------------------------------------------------
# sequence (numeric)
# ---------------------------------------------------------------------------
def gen_sequence(n: int):
    got = 0
    tries = 0
    while got < n:
        tries += 1
        if tries > 2000000:
            raise RuntimeError(f"sequence exhausted at {got}")
        kind = R.choice(["add5", "add4", "sub5", "geom", "fib", "diff", "alt", "square", "dbl", "cube", "muladd"])
        if kind == "add5":
            a = R.randint(1, 100); d = R.randint(2, 25)
            seq = [a + i * d for i in range(5)]
            nxt = a + 5 * d
            why = f"相邻两项都相差 {d}"
        elif kind == "add4":
            a = R.randint(1, 100); d = R.randint(2, 25)
            seq = [a + i * d for i in range(4)]
            nxt = a + 4 * d
            why = f"相邻两项都相差 {d}"
        elif kind == "sub5":
            d = R.randint(2, 15); a = R.randint(20 + 5 * d, 150)
            seq = [a - i * d for i in range(5)]
            nxt = a - 5 * d
            why = f"相邻两项都相差 {d}"
        elif kind == "geom":
            a = R.randint(2, 15); r = R.randint(2, 6)
            seq = [a * r ** i for i in range(4)]
            nxt = a * r ** 4
            why = f"后一项是前一项的 {r} 倍"
        elif kind == "fib":
            x = R.randint(1, 25); y = R.randint(1, 25)
            seq = [x, y]
            for _ in range(3):
                seq.append(seq[-1] + seq[-2])
            nxt = seq[-1] + seq[-2]
            why = "从第三项起每项等于前两项之和"
        elif kind == "diff":
            a = R.randint(1, 50); step = R.randint(1, 5)
            seq = [a]; d = step
            for _ in range(4):
                seq.append(seq[-1] + d); d += 1
            nxt = seq[-1] + d
            why = "相邻两项的差依次递增 1"
        elif kind == "alt":
            a = R.randint(1, 60); p = R.randint(2, 12); m = R.randint(1, 10)
            seq = [a]
            for i in range(4):
                seq.append(seq[-1] + (p if i % 2 == 0 else -m))
            nxt = seq[-1] + (p if 4 % 2 == 0 else -m)
            why = f"依次加 {p}、减 {m}"
        elif kind == "square":
            k = R.randint(1, 40)
            seq = [(k + i) ** 2 for i in range(5)]
            nxt = (k + 5) ** 2
            why = "依次是连续整数的平方"
        elif kind == "dbl":
            a = R.randint(1, 30)
            seq = [a]
            for _ in range(4):
                seq.append(seq[-1] * 2 + 1)
            nxt = seq[-1] * 2 + 1
            why = "后一项等于前一项的 2 倍再加 1"
        elif kind == "cube":
            k = R.randint(1, 20)
            seq = [(k + i) ** 3 for i in range(4)]
            nxt = (k + 4) ** 3
            why = "依次是连续整数的立方"
        else:
            a = R.randint(1, 30); r = R.randint(2, 5); c = R.randint(1, 12)
            seq = [a]
            for _ in range(4):
                seq.append(seq[-1] * r + c)
            nxt = seq[-1] * r + c
            why = f"后一项等于前一项的 {r} 倍再加 {c}"
        if seq == [1, 2, 3, 5, 8]:
            continue
        q = f"数列 {', '.join(map(str, seq))}, ? 的下一项是多少？" + NUM_SUFFIX
        a = f"{why}，所以下一项是 {nxt}。答案：{nxt}。"
        if emit(q, a):
            got += 1


# ---------------------------------------------------------------------------
# numerical (numeric)
# ---------------------------------------------------------------------------
def gen_numerical(n: int):
    got = 0
    tries = 0
    while got < n:
        tries += 1
        if tries > 2000000:
            raise RuntimeError(f"numerical exhausted at {got}")
        kind = R.choice(["shake", "round", "legs", "age", "sum", "tree", "clock", "perm", "coin",
                         "book", "digits", "avg", "rect", "speed", "linear", "evensum", "pens", "left"])
        if kind == "shake":
            m = R.randint(4, 50)
            q = f"{m} 位同学聚会，每两人都握手一次，一共握手多少次？只输出数字。"
            a = f"每人都和其余 {m - 1} 人握手，共 {m}×{m - 1}÷2 次。答案：{m * (m - 1) // 2}。"
        elif kind == "round":
            m = R.randint(4, 30)
            q = f"{m} 支球队进行单循环赛（每两队赛一场），一共要赛多少场？只输出数字。"
            a = f"每两队一场，共 {m}×{m - 1}÷2 场。答案：{m * (m - 1) // 2}。"
        elif kind == "legs":
            h = R.randint(6, 60); r = R.randint(1, h - 1)
            q = f"笼子里有鸡和兔共 {h} 只，腿共 {2 * h + 2 * r} 条。兔有多少只？只输出数字。"
            a = f"若全是鸡有 {2 * h} 条腿，多出 {2 * r} 条；每只兔比鸡多 2 条腿，所以兔有 {r} 只。答案：{r}。"
        elif kind == "age":
            a0 = R.randint(6, 14); k = R.randint(25, 60)
            q = f"小明今年 {a0} 岁，爸爸比他大 {k} 岁，爸爸今年几岁？只输出数字。"
            a = f"{a0} + {k} = {a0 + k}。答案：{a0 + k}。"
        elif kind == "sum":
            m = R.randint(5, 150)
            q = f"1+2+3+…+{m} 等于多少？只输出数字。"
            a = f"首项加末项乘项数除以 2：({m}+1)×{m}÷2 = {m * (m + 1) // 2}。答案：{m * (m + 1) // 2}。"
        elif kind == "tree":
            d = R.randint(2, 12); m = R.randint(4, 30)
            q = f"一条长 {d * m} 米的小路，每隔 {d} 米种一棵树（两端都种），一共要种多少棵？只输出数字。"
            a = f"间隔有 {m} 段，两端都种要加 1：{m}+1={m + 1}。答案：{m + 1}。"
        elif kind == "clock":
            h = R.randint(1, 12); x = R.randint(3, 12)
            q = f"现在上午 {h} 点，再过 {x} 小时是几点？（用 1–12 表示）只输出数字。"
            a = f"{h} + {x} = {h + x}，超过 12 就减 12，得 {(h + x - 1) % 12 + 1}。答案：{(h + x - 1) % 12 + 1}。"
        elif kind == "perm":
            m = R.randint(3, 8)
            fac = 1
            for i in range(2, m + 1):
                fac *= i
            q = f"{m} 个人站成一排拍照，一共有多少种不同的排法？只输出数字。"
            a = f"排法为 {m} 的阶乘 = {fac}。答案：{fac}。"
        elif kind == "coin":
            m = R.randint(5, 40); c1 = R.randint(1, m - 1); c5 = m - c1
            tot_jiao = c1 * 10 + c5 * 5
            yt = tot_jiao / 10
            yts = str(int(yt)) if float(yt).is_integer() else str(yt)
            q = f"1 元和 5 角的硬币共 {m} 枚，共 {yts} 元。1 元硬币有多少枚？只输出数字。"
            a = f"假设全是 5 角，共 {m * 5} 角；实际 {tot_jiao} 角，多出 {5 * c1} 角，每换一枚 1 元多 5 角，所以 1 元有 {c1} 枚。答案：{c1}。"
        elif kind == "book":
            y = R.randint(8, 35); d = R.randint(3, 15)
            q = f"一本书有 {y * d} 页，小明每天读 {y} 页，多少天可以读完？只输出数字。"
            a = f"{y * d} ÷ {y} = {d}。答案：{d}。"
        elif kind == "digits":
            t = R.randint(2, 7); delta = R.randint(1, 9 - t)
            q = f"一个两位数，十位是 {t}，个位比十位大 {delta}，这个数是多少？只输出数字。"
            a = f"个位是 {t} + {delta} = {t + delta}，两位数为 {t * 10 + t + delta}。答案：{t * 10 + t + delta}。"
        elif kind == "avg":
            m = R.randint(4, 12); avg = R.randint(10, 80)
            q = f"{m} 个数的平均数是 {avg}，它们的总和是多少？只输出数字。"
            a = f"总和 = 平均数 × 个数 = {avg}×{m} = {avg * m}。答案：{avg * m}。"
        elif kind == "rect":
            a0 = R.randint(3, 40); b0 = R.randint(3, 40)
            q = f"一个长方形的长是 {a0} 厘米，宽是 {b0} 厘米，面积是多少平方厘米？只输出数字。"
            a = f"面积 = 长 × 宽 = {a0}×{b0} = {a0 * b0}。答案：{a0 * b0}。"
        elif kind == "speed":
            v = R.randint(30, 100); t = R.randint(2, 12)
            q = f"一辆汽车每小时行驶 {v} 千米，{t} 小时行驶多少千米？只输出数字。"
            a = f"路程 = 速度 × 时间 = {v}×{t} = {v * t}。答案：{v * t}。"
        elif kind == "linear":
            n0 = R.randint(2, 60)
            q = f"一个数的 3 倍加 5 等于 {3 * n0 + 5}，这个数是多少？只输出数字。"
            a = f"({3 * n0 + 5} - 5) ÷ 3 = {n0}。答案：{n0}。"
        elif kind == "evensum":
            m = R.randint(3, 30)
            q = f"2+4+6+…+{2 * m} 等于多少？只输出数字。"
            a = f"共 {m} 项，首项 2、末项 {2 * m}，和为 (2+{2 * m})×{m}÷2 = {m * (m + 1)}。答案：{m * (m + 1)}。"
        elif kind == "pens":
            m = R.randint(5, 30); nb = R.randint(3, 20)
            q = f"每盒有 {m} 支笔，{nb} 盒一共有多少支笔？只输出数字。"
            a = f"{m}×{nb} = {m * nb}。答案：{m * nb}。"
        else:
            x = R.randint(30, 200); y = R.randint(5, 49)
            q = f"一本书有 {x} 页，小明已经读了 {y} 页，还剩多少页没读？只输出数字。"
            a = f"{x} - {y} = {x - y}。答案：{x - y}。"
        if emit(q, a):
            got += 1


# ---------------------------------------------------------------------------
# ordering (mcq) — 4 people in a chain, 3 comparisons, mixed direction
# ---------------------------------------------------------------------------
NAME_POOL = ["张伟", "王芳", "李娜", "赵强", "小明", "小红", "小刚", "小丽", "陈晨", "刘洋",
             "周磊", "吴静", "林林", "孙悦", "高远", "何雨", "小华", "小芳", "小军", "小梅",
             "阿明", "阿强", "阿珍", "阿丽", "大宝", "二丫", "三顺", "四喜", "小北", "小南"]


def gen_ordering(n: int):
    got = 0
    tries = 0
    while got < n:
        tries += 1
        if tries > 3000000:
            raise RuntimeError(f"ordering exhausted at {got}")
        names = R.sample(NAME_POOL, 4)
        attr = R.choice([("高", "矮", "最高", "最矮"), ("重", "轻", "最重", "最轻"), ("大", "小", "年龄最大", "年龄最小")])
        comps = []
        for i in range(3):
            a, b = names[i], names[i + 1]
            if R.random() < 0.5:
                comps.append(f"{a}比{b}{attr[0]}")
            else:
                comps.append(f"{b}比{a}{attr[1]}")
        R.shuffle(comps)
        ask_hi = R.random() < 0.5
        ask = attr[2] if ask_hi else attr[3]
        target = names[0] if ask_hi else names[3]
        opts = names[:]; R.shuffle(opts)
        letter = "ABCD"[opts.index(target)]
        q = "，".join(comps) + f"。谁{ask}？选项：" + " ".join(f"{'ABCD'[i]}. {nm}" for i, nm in enumerate(opts)) + "。只输出选项字母。"
        a = f"按条件排出：{' > '.join(names)}（{attr[0]}到{attr[1]}），所以{target}{ask}。答案：{letter}。"
        if emit(q, a):
            got += 1


# ---------------------------------------------------------------------------
# truth_teller (mcq) — 3 people, unique single truthful solution
# ---------------------------------------------------------------------------
TT_POOL = ["甲", "乙", "丙", "丁", "张三", "李四", "王五", "赵六", "小赵", "小钱", "小孙",
           "阿美", "阿杰", "阿伟", "小花", "小树", "小草", "小北", "小南", "小东", "小西",
           "大宝", "二丫", "三顺", "四喜", "阿明", "阿强", "阿珍", "阿丽", "老周",
           "老王", "小李", "阿花", "阿草", "小月", "小星", "阿东", "阿西", "大壮", "小美"]


def tt_text(kind: int, speaker: str, j: str, k: str) -> str:
    return {
        0: f"{j}在说谎", 1: f"{j}说真话", 2: f"{j}和{k}都在说谎",
        3: f"{j}和{k}都说真话", 4: f"{j}和{k}中只有一个人在说真话",
        5: f"{j}没有说真话",
    }[kind]


def eval_tt(forms: list[tuple[int, tuple]], truth: tuple[int, int, int]) -> bool:
    for who, (kind, (_, j, k)) in enumerate(forms):
        if kind == 0:
            val = truth[j] == 0
        elif kind == 1:
            val = truth[j] == 1
        elif kind == 2:
            val = truth[j] == 0 and truth[k] == 0
        elif kind == 3:
            val = truth[j] == 1 and truth[k] == 1
        elif kind == 4:
            val = truth[j] + truth[k] == 1
        else:
            val = truth[j] == 0
        if val != (truth[who] == 1):
            return False
    return True


def gen_truth(n: int):
    got = 0
    tries = 0
    kinds = [0, 1, 2, 3, 4]
    while got < n:
        tries += 1
        if tries > 4000000:
            raise RuntimeError(f"truth exhausted at {got}")
        names = R.sample(TT_POOL, 3)
        forms = []
        for who in range(3):
            others = [x for x in range(3) if x != who]
            R.shuffle(others)
            kind = R.choice(kinds)
            forms.append((kind, (who, others[0], others[1])))
        sols = []
        for truth in itertools.product([0, 1], repeat=3):
            if eval_tt(forms, truth):
                sols.append(truth)
        if len(sols) != 1 or sum(sols[0]) != 1:
            continue
        truth = sols[0]
        ti = truth.index(1)
        sents = []
        for who in range(3):
            kind, (_, j, k) = forms[who]
            sents.append(f"{names[who]}说：“{tt_text(kind, names[who], names[j], names[k])}。”")
        q = "".join(sents) + "已知三人中只有一个人说真话。三人中谁说了真话？选项：A. " + names[0] + " B. " + names[1] + " C. " + names[2] + " D. 没人说真话。只输出选项字母。"
        letter = "ABC"[ti]
        a = f"逐一假设检验，只有{names[ti]}说真话。答案：{letter}。"
        if emit(q, a):
            got += 1


# ---------------------------------------------------------------------------
# conditional (mcq)
# ---------------------------------------------------------------------------
COND_PAIRS = [
    ("下雨", "地湿"), ("努力复习", "通过考试"), ("有电", "灯亮"), ("温度降到零度以下", "水结冰"),
    ("吃了不干净的食物", "肚子疼"), ("是医生", "懂医学常识"), ("是中国人", "会写汉字"),
    ("每天坚持锻炼", "身体更健康"), ("太阳出来", "影子出现"), ("是正方形", "四个角都是直角"),
    ("下雨", "带伞"), ("考试及格", "做对大部分题"), ("是哺乳动物", "会用肺呼吸"), ("是金属", "能导电"),
    ("下雪", "路面湿滑"), ("多浇水", "花生长得好"),
    ("长期不运动", "容易发胖"), ("是植物", "需要阳光"), ("努力学习", "取得好成绩"), ("及时复习", "记得更牢"),
    ("车没油了", "车无法启动"), ("熬夜", "第二天没精神"), ("认真听讲", "理解更透彻"), ("经常阅读", "词汇量增加"),
    ("认真学习", "掌握知识"), ("坚持练习", "越写越好"), ("早睡", "精神好"), ("按时吃饭", "不容易胃疼"),
    ("多喝水", "皮肤更好"), ("认真听讲", "成绩提高"),
]


def _mcq(options: list[str], correct: str):
    opts = options[:]; R.shuffle(opts)
    letter = "ABCD"[opts.index(correct)]
    text = " ".join(f"{'ABCD'[i]}. {o}" for i, o in enumerate(opts))
    return text, letter


def gen_conditional(n: int):
    got = 0
    tries = 0
    while got < n:
        tries += 1
        if tries > 3000000:
            raise RuntimeError(f"conditional exhausted at {got}")
        p, q = R.choice(COND_PAIRS)
        phrase = R.choice(["如果", "只要"])
        obs = R.choice(["现在", "已知", "目前确定"])
        kind = R.choice(["affirm_conseq", "deny_ante", "deny_conseq"])
        conn = "那么" if phrase == "如果" else "就"
        if kind == "affirm_conseq":
            qq = f"{phrase}{p}，{conn}{q}。{obs}{q}成立，可以推出什么？"
            opts = [f"一定{p}", f"一定不{p}", f"不能确定{p}是否成立", "以上说法都不对"]
            correct = f"不能确定{p}是否成立"
            expl = f"肯定后件不能推出前件（{q}成立不代表一定{p}）"
        elif kind == "deny_ante":
            qq = f"{phrase}{p}，{conn}{q}。{obs}{p}不成立，可以推出什么？"
            opts = [f"一定{q}", f"一定不{q}", f"不能确定{q}是否成立", "以上说法都不对"]
            correct = f"不能确定{q}是否成立"
            expl = f"否定前件不能推出后件（{p}不成立不代表{q}不成立）"
        else:
            qq = f"{phrase}{p}，{conn}{q}。{obs}{q}不成立，可以推出什么？"
            opts = [f"一定{p}", f"一定不{p}", f"不能确定{p}是否成立", "以上说法都不对"]
            correct = f"一定不{p}"
            expl = f"否定后件可以推出否定前件（{q}不成立，所以{p}不成立）"
        qtext, letter = _mcq(opts, correct)
        q = qq + "选项：" + qtext + "。只输出选项字母。"
        a = f"{expl}。答案：{letter}。"
        if emit(q, a):
            got += 1


# ---------------------------------------------------------------------------
# syllogism (mcq)
# ---------------------------------------------------------------------------
SYL_PAIRS = [
    ("这种动物", "猫", "怕水"), ("这种动物", "鱼", "用鳃呼吸"),
    ("这种物质", "金属", "能导电"), ("这种动物", "哺乳动物", "用肺呼吸"), ("这种水果", "柑橘", "富含维生素C"),
    ("这种植物", "仙人掌", "耐旱"), ("这位同学", "三好学生", "遵守纪律"),
    ("这种鸟", "鸽子", "会飞"), ("这种动物", "兔子", "爱吃草"),
    ("这种花", "荷花", "长在水里"), ("这种树", "松树", "四季常青"), ("这位同学", "班长", "负责任"),
    ("这种水果", "苹果", "长在树上"), ("这种昆虫", "蜜蜂", "采蜜"),
    ("这种液体", "水", "无色透明"), ("这种鸟", "企鹅", "会游泳"),
    ("这种植物", "向日葵", "会跟着太阳转"), ("这种运动", "游泳", "需要水"), ("这种颜色", "红色", "很鲜艳"),
    ("这种动物", "老虎", "吃肉"), ("这种动物", "牛", "吃草"), ("这种鸟", "鹰", "会飞"),
    ("这种水果", "香蕉", "长在树上"), ("这种植物", "玫瑰", "有刺"), ("这种动物", "青蛙", "会游泳"),
    ("这种花", "梅花", "在冬天开放"), ("这种树", "竹子", "长得很快"), ("这种动物", "骆驼", "生活在沙漠"),
    ("这种车", "自行车", "有两个轮子"), ("这位同学", "少先队员", "戴红领巾"),
]


def gen_syllogism(n: int):
    got = 0
    tries = 0
    while got < n:
        tries += 1
        if tries > 3000000:
            raise RuntimeError(f"syllogism exhausted at {got}")
        ent, a, b = R.choice(SYL_PAIRS)
        phrase_pos = R.choice([f"所有{a}都{b}", f"凡是{a}都{b}", f"每一个{a}都{b}"])
        phrase_neg = R.choice([f"所有{a}都不{b}", f"凡是{a}都不{b}", f"每一个{a}都不{b}"])
        kind = R.choice(["all_is_given_a", "all_is_given_b", "all_is_given_notb", "all_not_given_a", "all_not_given_b"])
        if kind == "all_is_given_a":
            qq = f"{phrase_pos}。{ent}是{a}。可以推出？"
            opts = [f"它一定{b}", f"它一定不{b}", f"不能确定它是否{b}", f"它不是{a}"]
            correct = f"它一定{b}"
            expl = f"{a}都属于{b}，所以它一定{b}"
        elif kind == "all_is_given_b":
            qq = f"{phrase_pos}。{ent}{b}。可以推出？"
            opts = [f"它一定是{a}", f"它一定不是{a}", f"不能确定它是不是{a}", f"它一定不{b}"]
            correct = f"不能确定它是不是{a}"
            expl = f"{b}里包含{a}，也包含不是{a}的，所以不能确定"
        elif kind == "all_is_given_notb":
            qq = f"{phrase_pos}。{ent}不{b}。可以推出？"
            opts = [f"它一定是{a}", f"它一定不是{a}", f"不能确定它是不是{a}", f"它可能是{a}"]
            correct = f"它一定不是{a}"
            expl = f"{a}都{b}，它不{b}，所以它一定不是{a}"
        elif kind == "all_not_given_a":
            qq = f"{phrase_neg}。{ent}是{a}。可以推出？"
            opts = [f"它一定不{b}", f"它一定{b}", f"不能确定它是否{b}", f"它可能是{b}"]
            correct = f"它一定不{b}"
            expl = f"{a}都不{b}，它是{a}，所以它一定不{b}"
        else:
            qq = f"{phrase_neg}。{ent}{b}。可以推出？"
            opts = [f"它一定是{a}", f"它一定不是{a}", f"不能确定它是不是{a}", f"它可能是{a}"]
            correct = f"它一定不是{a}"
            expl = f"{a}都不{b}，它{b}，所以它一定不是{a}"
        qtext, letter = _mcq(opts, correct)
        q = qq + "选项：" + qtext + "。只输出选项字母。"
        a = f"{expl}。答案：{letter}。"
        if emit(q, a):
            got += 1


def main() -> int:
    plan = {
        "sequence": 10000, "numerical": 10000, "ordering": 28000,
        "truth_teller": 16000, "conditional": 8000, "syllogism": 8000,
    }
    for fn, k in [(gen_sequence, "sequence"), (gen_numerical, "numerical"), (gen_ordering, "ordering"),
                  (gen_truth, "truth_teller"), (gen_conditional, "conditional"), (gen_syllogism, "syllogism")]:
        fn(plan[k])
        print(f"[logic] {k:12s} cumulative rows {len(ROWS)}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in ROWS:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    chars = sum(len(r["prompt"]) + len(r["answer"]) for r in ROWS)
    print(f"[logic] wrote {OUT} rows={len(ROWS)} chars={chars / 1e6:.2f}M est_tokens~{chars / 1.5 / 1e6:.2f}M")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
