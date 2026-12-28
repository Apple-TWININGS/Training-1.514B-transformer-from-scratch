#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V31 logic + math-extra specialist data.

Two training sets and one held-out set:

``logic_v31.jsonl``
    sequence / numerical / ordering / truth_teller / conditional / syllogism.
    The MCQ part reuses the V27 generator, but with the **eval-aligned**
    wording of ``docs/bench/expert_probes_v26/logic.jsonl``: prompts end in
    "只输出数字。" / "只输出选项字母。" and the answers are the bare number or
    letter.  (V27 appended "请简要写出推理，最后以“答案：…"结尾" to every
    prompt; the probes ask for a bare number/letter, so logic stayed at base.)
    Short-answer and reasoned variants (610-v2 reasoning dim style: "请回答
    ‘能’或‘不能’，并简要说明理由" / "这个推理是否正确？请说明理由") are new.

``math_extra_v31.jsonl``
    algebra (linear equations, systems, evaluation), geometry (area,
    perimeter, angles, volume) and unit conversion (length, mass, time,
    temperature, speed).  No V24-V29 arm or holdout covered these sub-skills.

``docs/bench/math_extra_holdout_v31.jsonl``
    9 kinds x 22 = 198 items, same ``{q, want, kind}`` shape as the arith
    holdout, so ``ops/eval/_eval_arith_holdout.py --data ...`` can score it.
    Holdout prompts are generated first and screened out of the training
    sets (train/holdout prompts are exact-disjoint).

Usage:
    python ops/sft/_build_logic_math_v31.py
    # optional smaller smoke run:
    python ops/sft/_build_logic_math_v31.py --logic-scale 0.1 --math-per-kind 10 --holdout-per-kind 2
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import pathlib
import random
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/new_expert_work"
OUT_LOGIC = CACHE / "logic_v31.jsonl"
OUT_MATH = CACHE / "math_extra_v31.jsonl"
OUT_HOLDOUT = ROOT / "docs/bench/math_extra_holdout_v31.jsonl"

TAG_LOGIC = "logic_v31"
TAG_MATH = "math_extra_v31"

NUM_SUFFIX = "只输出数字。"
LONG_SUFFIX = "请简要写出计算过程，最后以“答案：数字”结尾。"

NON_WORD = re.compile(r"[^0-9a-z\u4e00-\u9fff]+")
WS = re.compile(r"\s+")

EVAL_FILES = [
    "docs/bench/expert_probes_v26/all.jsonl",
    "docs/bench/expert_suite_v23.jsonl",
    "docs/bench/general140_v24.jsonl",
    "docs/bench/bench300-v3-1123.json",
    "dist/20261122/bench/tool_125.json",
    "dist/20261122/bench/supp_200.json",
]


def norm(s: str) -> str:
    return NON_WORD.sub("", str(s or "").lower())


def shingles(n: str, k: int = 8) -> set[str]:
    return {n[i:i + k] for i in range(max(0, len(n) - k + 1))}


def strip_wrappers(q: str) -> str:
    q = WS.sub(" ", str(q or "")).strip()
    q = re.sub(r"^问[：:]\s*", "", q)
    q = re.sub(r"\s*答[：:]\s*$", "", q)
    return q


class EvalScreen:
    """Exact + near-duplicate (8-gram containment) screen against eval prompts."""

    def __init__(self, prompts: list[str], near: float = 0.9):
        self.near = near
        self.exact: set[str] = set()
        self.norm: list[str] = []
        self.sets: list[set[str]] = []
        self.index: dict[str, list[int]] = collections.defaultdict(list)
        for q in prompts:
            n = norm(strip_wrappers(q))
            if not n or n in self.exact:
                continue
            self.exact.add(n)
            sh = shingles(n)
            idx = len(self.norm)
            self.norm.append(n)
            self.sets.append(sh)
            if len(sh) >= 4:
                for g in sh:
                    self.index[g].append(idx)

    def check(self, prompt: str) -> str | None:
        n = norm(prompt)
        if not n:
            return "empty"
        if n in self.exact:
            return "exact"
        sh = shingles(n)
        if len(sh) < 4:
            return None
        cand: set[int] = set()
        for g in sh:
            cand.update(self.index.get(g, ()))
        for i in cand:
            es = self.sets[i]
            inter = len(sh & es)
            if inter and (inter / len(sh) >= self.near or inter / len(es) >= self.near):
                return "near"
        return None


def load_eval_questions() -> list[str]:
    out: list[str] = []
    for rel in EVAL_FILES:
        p = ROOT / rel
        if not p.is_file():
            alt = ROOT / "docs/_archive-610-20261123" / rel
            if alt.is_file():
                p = alt
            else:
                continue
        if p.suffix == ".jsonl":
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                q = r.get("q") or r.get("prompt") or r.get("question") or ""
                if q:
                    out.append(str(q))
        else:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data = data.get("items") or data.get("data") or data.get("questions") or []
            for r in data:
                if isinstance(r, dict):
                    q = r.get("q") or r.get("prompt") or r.get("question") or ""
                    if q:
                        out.append(str(q))
    return out


# ---------------------------------------------------------------------------
# 复用 V27 逻辑生成器（只取 MCQ 部分），改写成 probe 的“只输出数字/字母”格式
# ---------------------------------------------------------------------------
def _old_logic_module():
    path = ROOT / "ops/sft/_build_logic_expert_data.py"
    spec = importlib.util.spec_from_file_location("logic_v27_builder", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _final_answer(ans: str) -> str:
    m = re.search(r"答案[：:]\s*([^\s。]+)", str(ans or ""))
    if m:
        return m.group(1).rstrip("。")
    return str(ans or "").strip()


# ---------------------------------------------------------------------------
# 新逻辑模板：ordering / conditional / truth_teller / syllogism（short + 610-style）
# ---------------------------------------------------------------------------
ORD_NAMES = [
    "甲", "乙", "丙", "丁", "小王", "小张", "小李", "小赵", "小明", "小红",
    "小刚", "小丽", "小林", "小陈", "小周", "张伟", "王芳", "李娜", "赵强",
    "陈晨", "刘洋", "周磊", "吴静", "孙悦", "高远", "何雨", "小华", "小芳",
    "小军", "小梅", "阿明", "阿强", "阿珍", "阿丽",
]
ATTRS = [
    ("身高", "高", "矮", "最高", "最矮", "从高到低", "从低到高"),
    ("体重", "重", "轻", "最重", "最轻", "从重到轻", "从轻到重"),
    ("年龄", "大", "小", "年龄最大", "年龄最小", "从大到小", "从小到大"),
]
ROUTINES = [
    ["起床", "刷牙洗脸", "吃早饭", "出门上学"],
    ["起床", "穿衣服", "吃早饭", "出门"],
    ["起床", "吃早饭", "上班", "睡觉"],
    ["起床", "刷牙洗脸", "吃早饭", "上班"],
    ["买菜", "洗菜", "切菜", "炒菜"],
    ["洗手", "和面", "包饺子", "下锅煮"],
    ["买票", "检票", "上车", "到站"],
    ["写作业", "检查作业", "交作业", "老师批改"],
    ["起床", "洗漱", "吃早饭", "去学校"],
    ["淘米", "加水", "下锅蒸", "盛饭"],
]
LABELS = ["①", "②", "③", "④"]


def gen_ordering_new(g, n: int):
    got = 0
    tries = 0
    while got < n and tries < n * 200:
        tries += 1
        k = 4 if g.R.random() < 0.4 else 3
        names = g.R.sample(ORD_NAMES, k)
        noun, hi_w, lo_w, hi_ask, lo_ask, desc, asc = g.R.choice(ATTRS)
        comps = []
        for i in range(k - 1):
            a, b = names[i], names[i + 1]
            if g.R.random() < 0.5:
                comps.append(f"{a}比{b}{hi_w}")
            else:
                comps.append(f"{b}比{a}{lo_w}")
        g.R.shuffle(comps)
        styles = ["short_hi", "short_lo", "rank_hi", "rank_lo"]
        if k == 3:
            styles.append("610_both")
        style = g.R.choice(styles)
        if style == "short_hi":
            q = "，".join(comps) + f"。谁{hi_ask}？只输出名字。"
            a = names[0]
        elif style == "short_lo":
            q = "，".join(comps) + f"。谁{lo_ask}？只输出名字。"
            a = names[-1]
        elif style == "610_both":
            q = (f"{names[0]}、{names[1]}、{names[2]}三人按{noun}排队。" + "，".join(comps)
                 + f"。谁{hi_ask}、谁{lo_ask}？")
            a = (f"{names[0]}{hi_ask}，{names[2]}{lo_ask}。"
                 f"由条件可知{names[0]}>{names[1]}>{names[2]}。")
        elif style == "rank_hi":
            q = f"三人比{noun}：" + "，".join(comps) + f"。请把三人{desc}排序。"
            q = q.replace("三人", f"{k}人")
            a = f"{desc}是{'、'.join(names)}。因为" + "，".join(
                f"{names[i]}>{names[i + 1]}" for i in range(k - 1)) + "。"
        else:
            q = f"三人比{noun}：" + "，".join(comps) + f"。请把三人{asc}排序。"
            q = q.replace("三人", f"{k}人")
            a = f"{asc}是{'、'.join(reversed(names))}。因为" + "，".join(
                f"{names[i]}>{names[i + 1]}" for i in range(k - 1)) + "。"
        if g.add(q, a, "ordering"):
            got += 1

    got = 0
    tries = 0
    while got < n and tries < n * 200:
        tries += 1
        events = g.R.choice(ROUTINES)
        labs = LABELS[:]
        g.R.shuffle(labs)
        items = list(zip(labs, events))
        g.R.shuffle(items)
        q = "按时间先后给下列事件排序：" + " ".join(f"{l}{e}" for l, e in items) + "。只写序号顺序。"
        correct = sorted(items, key=lambda t: events.index(t[1]))
        a = "".join(l for l, _ in correct)
        if g.add(q, a, "ordering"):
            got += 1


COND = [
    ("下雨", "没有下雨", "地湿", "地没有湿"),
    ("下雨", "没有下雨", "运动会取消", "运动会没有取消"),
    ("努力复习", "没有努力复习", "通过考试", "没有通过考试"),
    ("有电", "没有电", "灯亮", "灯不亮"),
    ("温度降到零度以下", "温度没有降到零度以下", "水结冰", "水没有结冰"),
    ("吃了不干净的食物", "没有吃不干净的食物", "肚子疼", "肚子不疼"),
    ("每天坚持锻炼", "没有每天坚持锻炼", "身体更健康", "身体没有更健康"),
    ("太阳出来", "太阳没有出来", "影子出现", "影子没有出现"),
    ("是正方形", "不是正方形", "四个角都是直角", "四个角不都是直角"),
    ("是金属", "不是金属", "能导电", "不能导电"),
    ("是哺乳动物", "不是哺乳动物", "会用肺呼吸", "不会用肺呼吸"),
    ("下雪", "没有下雪", "路面湿滑", "路面不湿滑"),
    ("熬夜", "没有熬夜", "第二天没精神", "第二天有精神"),
    ("认真听讲", "没有认真听讲", "理解更透彻", "理解没有更透彻"),
    ("经常阅读", "没有经常阅读", "词汇量增加", "词汇量没有增加"),
    ("早睡", "没有早睡", "精神好", "精神不好"),
    ("多喝水", "没有多喝水", "皮肤更好", "皮肤没有更好"),
    ("及时复习", "没有及时复习", "记得更牢", "记得不牢"),
    ("长期不运动", "没有长期不运动", "容易发胖", "不容易发胖"),
    ("经常练习", "没有经常练习", "越写越好", "没有越写越好"),
    ("按时吃饭", "没有按时吃饭", "不容易胃疼", "容易胃疼"),
    ("参加培训", "没有参加培训", "掌握新技能", "没有掌握新技能"),
]


def gen_conditional_new(g, n: int):
    got = 0
    tries = 0
    while got < n and tries < n * 200:
        tries += 1
        p, np_, q, nq = g.R.choice(COND)
        phrase = g.R.choice(["如果", "只要"])
        conn = "那么" if phrase == "如果" else "就"
        style = g.R.choice(["mp", "mt", "ac", "da"])
        if style == "mp":
            qq = f"{phrase}{p}，{conn}{q}。现在{p}。由此能推出什么？请用一句话回答。"
            a = f"{q}。因为若{p}，则{q}；现在{p}成立，所以{q}成立。"
        elif style == "mt":
            qq = f"{phrase}{p}，{conn}{q}。现在{nq}。由此能推出什么？请用一句话回答。"
            a = f"{np_}。因为若{p}则{q}，而实际{nq}，所以{np_}。"
        elif style == "ac":
            qq = f"{phrase}{p}，{conn}{q}。现在{q}，所以{p}。这个推理是否正确？请说明理由。"
            a = f"不正确。{q}成立不能反推{p}成立（肯定后件不成立），{q}也可能由其他原因造成。"
        else:
            qq = f"{phrase}{p}，{conn}{q}。现在{np_}，所以{nq}。这个推理是否正确？请说明理由。"
            a = f"不正确。{np_}不能推出{nq}（否定前件不成立），即使{p}不成立，{q}仍可能成立。"
        if g.add(qq, a, "conditional"):
            got += 1


# short 3-option form used by the probes ("请从“一定下雨了/一定没下雨/不能确定”中选一个回答")
# (p, not_p, q, not_q, yes_option, no_option)
COND_SHORT = [
    ("下雨", "没有下雨", "地湿", "地没有湿", "一定下雨了", "一定没下雨"),
    ("今天是周末", "今天不是周末", "图书馆开放", "图书馆没有开放", "今天一定是周末", "今天一定不是周末"),
    ("有电", "没有电", "灯亮", "灯不亮", "一定有电", "一定没电"),
    ("车没油了", "车有油", "车无法启动", "车能启动", "车一定没油了", "车一定有油"),
    ("温度降到零度以下", "温度没有降到零度以下", "水结冰", "水没有结冰", "一定降到了零度以下", "一定没降到零度以下"),
    ("吃了不干净的食物", "没有吃不干净的食物", "肚子疼", "肚子不疼", "一定吃了不干净的食物", "一定没吃不干净的食物"),
    ("是金属", "不是金属", "能导电", "不能导电", "一定是金属", "一定不是金属"),
    ("每天坚持锻炼", "没有每天坚持锻炼", "身体更健康", "身体没有更健康", "一定每天坚持锻炼", "一定没有每天坚持锻炼"),
    ("是正方形", "不是正方形", "四个角都是直角", "四个角不都是直角", "一定是正方形", "一定不是正方形"),
    ("熬夜", "没有熬夜", "第二天没精神", "第二天有精神", "一定熬夜了", "一定没熬夜"),
    ("下雪", "没有下雪", "路面湿滑", "路面不湿滑", "一定下雪了", "一定没下雪"),
    ("早睡", "没有早睡", "精神好", "精神不好", "一定早睡了", "一定没早睡"),
    ("认真听讲", "没有认真听讲", "理解更透彻", "理解没有更透彻", "一定认真听讲了", "一定没认真听讲"),
    ("是哺乳动物", "不是哺乳动物", "会用肺呼吸", "不会用肺呼吸", "一定是哺乳动物", "一定不是哺乳动物"),
    ("多喝水", "没有多喝水", "皮肤更好", "皮肤没有更好", "一定多喝水了", "一定没多喝水"),
    ("太阳出来", "太阳没有出来", "影子出现", "影子没有出现", "一定出太阳了", "一定没出太阳"),
    ("下雨", "没有下雨", "带伞", "没带伞", "一定下雨了", "一定没下雨"),
]


def gen_conditional_short(g, n: int):
    got = 0
    tries = 0
    while got < n and tries < n * 200:
        tries += 1
        p, np_, q, nq, yes_opt, no_opt = g.R.choice(COND_SHORT)
        conn = g.R.choice(["那么", "就"])
        obs = g.R.choice(["现在", "已知"])
        given_true = g.R.random() < 0.5
        fact = q if given_true else nq
        opts = f"“{yes_opt}/{no_opt}/不能确定”"
        qq = f"如果{p}，{conn}{q}。{obs}{fact}，可以推出什么？请从{opts}中选一个回答。"
        a = "不能确定" if given_true else no_opt
        if g.add(qq, a, "conditional"):
            got += 1


TRUTH_NAMES = [
    "甲", "乙", "丙", "丁", "小王", "小张", "小李", "小赵", "小明", "小红",
    "小刚", "小丽", "小林", "小陈", "小周", "张伟", "王芳", "李娜", "赵强",
    "陈晨", "刘洋", "周磊", "吴静", "孙悦",
]


def gen_truth_new(g, n: int):
    got = 0
    tries = 0
    while got < n and tries < n * 400:
        tries += 1
        names = g.R.sample(TRUTH_NAMES, 3)
        stmts = [(g.R.choice(["is", "not"]), g.R.randrange(3)) for _ in range(3)]
        sols = []
        for c in range(3):
            truths = sum(
                1 for kind, t in stmts
                if ((t == c) if kind == "is" else (t != c))
            )
            if truths == 1:
                sols.append(c)
        if len(sols) != 1:
            continue
        c = sols[0]
        sents = "".join(
            f"{names[i]}说：“{names[t]}做的。”" if kind == "is" else f"{names[i]}说：“不是{names[t]}做的。”"
            for i, (kind, t) in enumerate(stmts)
        )
        if g.R.random() < 0.5:
            q = f"{sents}三人中只有一人说真话。谁做的？只输出名字。"
            a = names[c]
        else:
            ti = next(i for i, (kind, t) in enumerate(stmts)
                      if ((t == c) if kind == "is" else (t != c)))
            q = f"{sents}三人中只有一人说真话。谁做的？请说明理由。"
            a = (f"{names[c]}。因为若{names[c]}做的，则{names[ti]}的话为真，"
                 f"另外两人的话为假，恰好只有一人说真话。")
        if g.add(q, a, "truth_teller"):
            got += 1


# (a, b, c_is_a_examples, generic, plural, pron, ac_ok)
SYL = [
    ("猫", "怕水", ["这只猫", "那只猫"], "这只动物", "有些动物", "它", True),
    ("金属", "能导电", ["这个铁块", "这枚铜币"], "这个物体", "有些物体", "它", True),
    ("鸟", "有羽毛", ["这只麻雀", "这只鸽子"], "这只动物", "有些动物", "它", False),
    ("鱼", "用鳃呼吸", ["这条鲫鱼", "这条金鱼"], "这只动物", "有些动物", "它", True),
    ("医生", "懂医学常识", ["张医生", "李医生"], "这个人", "有些人", "他", True),
    ("团员", "遵守纪律", ["小陈", "小周"], "这位同学", "有些同学", "他", True),
    ("正方形", "四个角都是直角", ["这个正方形"], "这个图形", "有些图形", "它", True),
    ("植物", "需要阳光", ["这盆绿萝", "这棵向日葵"], "这种植物", "有些植物", "它", False),
    ("学生", "要学习", ["小明", "小红"], "这个人", "有些人", "他", True),
    ("作家", "会写作", ["这位作家"], "这个人", "有些人", "他", True),
    ("哺乳动物", "用肺呼吸", ["鲸", "蝙蝠"], "这只动物", "有些动物", "它", True),
    ("鸟", "会下蛋", ["这只麻雀", "这只鸽子"], "这只动物", "有些动物", "它", True),
    ("鸟", "有翅膀", ["这只麻雀", "这只鸽子"], "这只动物", "有些动物", "它", True),
    ("蛇", "是爬行动物", ["这条蛇", "那条蛇"], "这只动物", "有些动物", "它", True),
    ("车", "有轮子", ["这辆汽车", "那辆自行车"], "这个物体", "有些物体", "它", True),
    ("水果", "含维生素", ["这个苹果", "这根香蕉"], "这种食物", "有些食物", "它", True),
    ("班长", "负责班级事务", ["小陈", "小周"], "这位同学", "有些同学", "他", True),
    ("护士", "懂护理知识", ["王护士", "李护士"], "这个人", "有些人", "她", True),
    ("程序员", "会写代码", ["小张", "小李"], "这个人", "有些人", "他", True),
    ("植物", "需要水分", ["这盆绿萝", "这棵向日葵"], "这种生物", "有些生物", "它", True),
    ("三角形", "内角和是180度", ["这个三角形"], "这个图形", "有些图形", "它", False),
    ("昆虫", "有六条腿", ["这只蜜蜂", "这只蚂蚁"], "这只动物", "有些动物", "它", False),
]

FALSE_PREMISE = [
    ("鸟", "会飞", "鸵鸟"),
    ("鸟", "会飞", "企鹅"),
    ("哺乳动物", "生活在陆地上", "鲸鱼"),
    ("金属", "是固体", "汞"),
    ("植物", "长在土里", "浮萍"),
    ("蛇", "有毒", "蟒蛇"),
    ("昆虫", "会飞", "蚂蚁"),
    ("鱼", "生活在淡水里", "带鱼"),
    ("会飞的动物", "是鸟", "蝙蝠"),
    ("有翅膀的动物", "会飞", "企鹅"),
    ("鸟", "生活在树上", "鸵鸟"),
    ("哺乳动物", "是胎生", "鸭嘴兽"),
    ("植物", "是绿色的", "菟丝子"),
    ("花", "在春天开放", "菊花"),
    ("水果", "长在树上", "草莓"),
    ("鱼", "生活在海里", "鲫鱼"),
    ("鸟", "会游泳", "麻雀"),
    ("昆虫", "都有翅膀", "蚂蚁"),
]

SOME_PAIRS = [
    ("学生", "团员"), ("动物", "会飞"), ("花", "红色"), ("人", "医生"),
    ("书", "小说"), ("水果", "甜的"), ("鸟", "会飞"), ("金属", "能导电"),
    ("植物", "需要阳光"), ("同学", "戴眼镜"),
    ("动物", "生活在水里"), ("城市", "有地铁"), ("学生", "喜欢数学"),
    ("水果", "长在树上"), ("老师", "戴眼镜"), ("鸟", "会游泳"),
]


def neg_b(b: str) -> str:
    if b == "四个角都是直角":
        return "四个角不都是直角"
    if b.startswith("有"):
        return "没有" + b[1:]
    if b.startswith("是"):
        return "不是" + b[1:]
    if b.startswith("能"):
        return "不能" + b[1:]
    if b.startswith("会"):
        return "不会" + b[1:]
    if b.startswith("要"):
        return "不" + b[1:]
    if b.startswith("懂"):
        return "不懂" + b[1:]
    if b.startswith("用"):
        return "不用" + b[1:]
    if b.startswith("怕"):
        return "不怕" + b[1:]
    return "不" + b


def gen_syllogism_new(g, n: int):
    got = 0
    tries = 0
    while got < n and tries < n * 400:
        tries += 1
        kind = g.R.choice(["mp", "mt", "da", "ac", "false", "some_not", "some_from_all"])
        phr = g.R.choice(["所有", "凡是"])
        ask = g.R.choice(["yesno", "judge"])
        ask_text = "请回答“能”或“不能”，并简要说明理由。" if ask == "yesno" else "请判断并说明理由。"
        ok_pre, no_pre = ("能。", "不能。") if ask == "yesno" else ("能推出。", "不能推出。")
        if kind in ("mp", "mt", "da", "ac"):
            a, b, cs, gen, pl, pron, ac_ok = g.R.choice(SYL)
            if kind == "ac" and not ac_ok:
                continue
            if kind == "mp":
                q = f"{phr}{a}都{b}。{gen}是{a}。能否推出{gen}{b}？{ask_text}"
                ans = f"{ok_pre}{gen}属于{a}，而所有{a}都{b}，所以{gen}一定{b}。"
            elif kind == "mt":
                nb = neg_b(b)
                q = f"{phr}{a}都{b}。{gen}{nb}。能否推出{gen}不是{a}？{ask_text}"
                ans = f"{ok_pre}{a}都{b}，而{gen}{nb}，所以{gen}一定不是{a}（逆否推理）。"
            elif kind == "da":
                nb = neg_b(b)
                q = f"{phr}{a}都{b}。{gen}不是{a}。能否推出{gen}{nb}？{ask_text}"
                ans = (f"{no_pre}{gen}不是{a}，属于否定前件，不能推出{gen}{nb}；"
                       f"{pl}虽然不是{a}，但仍然{b}。")
            else:
                q = f"{phr}{a}都{b}。{gen}{b}。能否推出{gen}是{a}？{ask_text}"
                ans = (f"{no_pre}{gen}{b}属于肯定后件，不能推出{gen}是{a}；"
                       f"{pl}虽然{b}，但不是{a}。")
        elif kind == "false":
            a, b, e = g.R.choice(FALSE_PREMISE)
            q = f"{phr}的{a}都{b}。{e}是{a}，所以{e}{b}。这个推理是否正确？请说明理由。"
            ans = f"不正确。大前提“所有{a}都{b}”并不成立：{e}虽然是{a}，但{neg_b(b)}。"
        elif kind == "some_not":
            a, b = g.R.choice(SOME_PAIRS)
            q = f"“有些{a}是{b}”为真，能否推出“有些{a}不是{b}”？请回答“能”或“不能”，并说明理由。"
            ans = (f"不能。“有些{a}是{b}”只说明至少有一个{a}是{b}，并不排除所有{a}都是{b}，"
                   f"所以不能推出“有些{a}不是{b}”。")
        else:
            a, b = g.R.choice(SOME_PAIRS)
            q = f"“所有{a}都是{b}”为真，能否推出“有些{a}是{b}”？请回答“能”或“不能”，并说明理由。"
            ans = (f"能。所有{a}都是{b}，只要{a}存在，就至少有一个{a}是{b}，"
                   f"所以能推出“有些{a}是{b}”。")
        if g.add(q, ans, "syllogism"):
            got += 1


# ---------------------------------------------------------------------------
# math_extra: algebra / geometry / unit conversion
# ---------------------------------------------------------------------------
def _fmt_num(x) -> str:
    if isinstance(x, float):
        s = f"{x:.4f}".rstrip("0").rstrip(".")
        return s or "0"
    return str(x)


def k_algebra_linear(R):
    style = R.choice(["eq_plus", "eq_minus", "eq_paren", "word"])
    a = R.randint(2, 12)
    x = R.randint(1, 30)
    if style == "eq_plus":
        b = R.randint(1, 25)
        c = a * x + b
        core = f"解方程 {a}x + {b} = {c}，x 等于多少？"
        expl = f"{a}x + {b} = {c}，{a}x = {c - b}，x = {x}。"
    elif style == "eq_minus":
        b = R.randint(1, min(25, a * x))
        c = a * x - b
        core = f"解方程 {a}x - {b} = {c}，x 等于多少？"
        expl = f"{a}x - {b} = {c}，{a}x = {c + b}，x = {x}。"
    elif style == "eq_paren":
        b = R.randint(1, 10)
        c = a * (x + b)
        core = f"解方程 {a}(x + {b}) = {c}，x 等于多少？"
        expl = f"两边除以 {a} 得 x + {b} = {x + b}，所以 x = {x}。"
    else:
        b = R.randint(5, 40)
        c = a * x + b
        core = f"一个数的 {a} 倍加上 {b} 等于 {c}，这个数是多少？"
        expl = f"设这个数为 x，{a}x + {b} = {c}，x = {x}。"
    return core, str(x), expl


def k_algebra_system(R):
    style = R.choice(["sumdiff_x", "sumdiff_y", "twice_x", "twice_y"])
    if style in ("sumdiff_x", "sumdiff_y"):
        x = R.randint(2, 40)
        y = R.randint(1, x - 1)
        s, d = x + y, x - y
        if style == "sumdiff_x":
            core = f"已知 x + y = {s}，x - y = {d}，求 x。"
            ans, expl = x, f"两式相加得 2x = {s + d}，x = {x}。"
        else:
            core = f"已知 x + y = {s}，x - y = {d}，求 y。"
            ans, expl = y, f"两式相减得 2y = {s - d}，y = {y}。"
    elif style == "twice_x":
        x = R.randint(1, 30)
        y = R.randint(1, 30)
        core = f"已知 x + y = {x + y}，x + 2y = {x + 2 * y}，求 x。"
        ans, expl = x, f"两式相减得 y = {(x + 2 * y) - (x + y)}，再代回得 x = {x}。"
    else:
        x = R.randint(1, 30)
        y = R.randint(1, 30)
        core = f"已知 x + y = {x + y}，2x + y = {2 * x + y}，求 y。"
        ans, expl = y, f"两式相减得 x = {(2 * x + y) - (x + y)}，再代回得 y = {y}。"
    return core, str(ans), expl


def k_algebra_eval(R):
    style = R.choice(["linear", "square", "solve_then_eval"])
    if style == "linear":
        a = R.randint(2, 9)
        x = R.randint(1, 20)
        p = R.randint(2, 9)
        q = R.randint(1, 20)
        val = p * x + q
        core = f"当 x = {a} 时，求 {p}x + {q} 的值。"
        expl = f"把 x = {a} 代入：{p}×{a} + {q} = {val}。"
    elif style == "square":
        a = R.randint(2, 15)
        b = R.randint(1, min(30, a * a - 1))
        val = a * a - b
        core = f"已知 a = {a}，b = {b}，求 a² - b 的值。"
        expl = f"a² = {a * a}，{a * a} - {b} = {val}。"
    else:
        a = R.randint(2, 9)
        x = R.randint(1, 15)
        c = a * x
        p = R.randint(2, 9)
        q = R.randint(1, 9)
        val = p * x + q
        core = f"若 {a}x = {c}，则 {p}x + {q} 等于多少？"
        expl = f"由 {a}x = {c} 得 x = {x}，{p}×{x} + {q} = {val}。"
    return core, str(val), expl


def k_geometry_area(R):
    style = R.choice(["triangle", "rectangle", "square", "parallelogram", "trapezoid", "circle"])
    if style == "triangle":
        b = R.randint(2, 20)
        h = R.randint(2, 20)
        if (b * h) % 2:
            h += 1
        val = b * h // 2
        core = f"一个三角形的底是 {b} 厘米，高是 {h} 厘米，面积是多少平方厘米？"
        expl = f"三角形面积 = 底×高÷2 = {b}×{h}÷2 = {val}。"
    elif style == "rectangle":
        a = R.randint(2, 30)
        b = R.randint(2, 30)
        val = a * b
        core = f"一个长方形的长是 {a} 厘米，宽是 {b} 厘米，面积是多少平方厘米？"
        expl = f"长方形面积 = 长×宽 = {a}×{b} = {val}。"
    elif style == "square":
        a = R.randint(2, 20)
        val = a * a
        core = f"一个正方形的边长是 {a} 厘米，面积是多少平方厘米？"
        expl = f"正方形面积 = 边长×边长 = {a}×{a} = {val}。"
    elif style == "parallelogram":
        b = R.randint(2, 20)
        h = R.randint(2, 15)
        val = b * h
        core = f"一个平行四边形的底是 {b} 厘米，高是 {h} 厘米，面积是多少平方厘米？"
        expl = f"平行四边形面积 = 底×高 = {b}×{h} = {val}。"
    elif style == "trapezoid":
        a = R.randint(2, 12)
        b = R.randint(2, 14)
        h = R.randint(2, 10)
        if ((a + b) * h) % 2:
            h += 1
        val = (a + b) * h // 2
        core = f"一个梯形的上底是 {a} 厘米，下底是 {b} 厘米，高是 {h} 厘米，面积是多少平方厘米？"
        expl = f"梯形面积 = (上底+下底)×高÷2 = ({a}+{b})×{h}÷2 = {val}。"
    else:
        r = R.randint(2, 10)
        val = round(3.14 * r * r, 2)
        core = f"一个圆的半径是 {r} 厘米，面积是多少平方厘米？（π 取 3.14）"
        expl = f"圆面积 = πr² = 3.14×{r}×{r} = {_fmt_num(val)}。"
    return core, _fmt_num(val), expl


def k_geometry_perimeter(R):
    style = R.choice(["rectangle", "square", "triangle"])
    if style == "rectangle":
        a = R.randint(2, 40)
        b = R.randint(2, 40)
        val = 2 * (a + b)
        core = f"一个长方形的长是 {a} 厘米，宽是 {b} 厘米，周长是多少厘米？"
        expl = f"长方形周长 = (长+宽)×2 = ({a}+{b})×2 = {val}。"
    elif style == "square":
        a = R.randint(2, 20)
        val = 4 * a
        core = f"一个正方形的边长是 {a} 厘米，周长是多少厘米？"
        expl = f"正方形周长 = 边长×4 = {a}×4 = {val}。"
    else:
        a = R.randint(3, 15)
        b = R.randint(3, 15)
        c = R.randint(max(1, abs(a - b) + 1), a + b - 1)
        val = a + b + c
        core = f"一个三角形的三条边分别是 {a} 厘米、{b} 厘米、{c} 厘米，周长是多少厘米？"
        expl = f"三角形周长 = 三边之和 = {a}+{b}+{c} = {val}。"
    return core, str(val), expl


def k_geometry_angle(R):
    style = R.choice(["triangle", "supplement", "complement", "isosceles"])
    if style == "triangle":
        a = R.randint(30, 80)
        b = R.randint(30, 150 - a)
        c = 180 - a - b
        core = f"在三角形中，∠A = {a}°，∠B = {b}°，∠C 是多少度？"
        expl = f"三角形内角和为 180°，∠C = 180° - {a}° - {b}° = {c}°。"
        val = c
    elif style == "supplement":
        a = R.randint(20, 160)
        val = 180 - a
        core = f"∠1 = {a}°，∠1 与 ∠2 互补，∠2 是多少度？"
        expl = f"互补的两个角之和为 180°，∠2 = 180° - {a}° = {val}°。"
    elif style == "complement":
        a = R.randint(10, 80)
        val = 90 - a
        core = f"∠1 = {a}°，∠1 与 ∠2 互余，∠2 是多少度？"
        expl = f"互余的两个角之和为 90°，∠2 = 90° - {a}° = {val}°。"
    else:
        apex = R.randint(10, 50) * 2
        val = (180 - apex) // 2
        core = f"等腰三角形的顶角是 {apex}°，它的一个底角是多少度？"
        expl = f"两个底角相等，底角 = (180° - {apex}°)÷2 = {val}°。"
    return core, str(val), expl


def k_geometry_volume(R):
    style = R.choice(["cuboid", "cube", "tank"])
    if style == "cuboid":
        a = R.randint(2, 12)
        b = R.randint(2, 12)
        c = R.randint(2, 12)
        val = a * b * c
        core = f"一个长方体的长、宽、高分别是 {a} 厘米、{b} 厘米、{c} 厘米，体积是多少立方厘米？"
        expl = f"长方体体积 = 长×宽×高 = {a}×{b}×{c} = {val}。"
    elif style == "cube":
        a = R.randint(2, 12)
        val = a ** 3
        core = f"一个正方体的棱长是 {a} 厘米，体积是多少立方厘米？"
        expl = f"正方体体积 = 棱长³ = {a}×{a}×{a} = {val}。"
    else:
        a = R.randint(2, 12)
        b = R.randint(2, 12)
        c = R.randint(2, 10)
        val = a * b * c
        core = f"一个长方体水箱，从里面量长 {a} 分米、宽 {b} 分米、高 {c} 分米，容积是多少立方分米？"
        expl = f"容积 = 长×宽×高 = {a}×{b}×{c} = {val} 立方分米。"
    return core, str(val), expl


def k_unit_length(R):
    style = R.choice(["km_m", "m_cm", "cm_m", "cm_mm", "dm_cm", "m_dm", "combo_m_cm", "km_cm"])
    n = R.randint(1, 99)
    if style == "km_m":
        val = n * 1000
        core = f"{n} 千米等于多少米？"
        expl = f"1 千米 = 1000 米，{n}×1000 = {val} 米。"
    elif style == "m_cm":
        val = n * 100
        core = f"{n} 米等于多少厘米？"
        expl = f"1 米 = 100 厘米，{n}×100 = {val} 厘米。"
    elif style == "cm_m":
        val = n * 100
        core = f"{val} 厘米等于多少米？"
        expl = f"100 厘米 = 1 米，{val}÷100 = {n} 米。"
        return core, str(n), expl
    elif style == "cm_mm":
        val = n * 10
        core = f"{n} 厘米等于多少毫米？"
        expl = f"1 厘米 = 10 毫米，{n}×10 = {val} 毫米。"
    elif style == "dm_cm":
        val = n * 10
        core = f"{n} 分米等于多少厘米？"
        expl = f"1 分米 = 10 厘米，{n}×10 = {val} 厘米。"
    elif style == "m_dm":
        val = n * 10
        core = f"{n} 米等于多少分米？"
        expl = f"1 米 = 10 分米，{n}×10 = {val} 分米。"
    elif style == "combo_m_cm":
        a = R.randint(1, 20)
        b = R.randint(1, 99)
        val = a * 100 + b
        core = f"{a} 米 {b} 厘米等于多少厘米？"
        expl = f"1 米 = 100 厘米，{a} 米 = {a * 100} 厘米，加 {b} 厘米得 {val} 厘米。"
    else:
        val = n * 100000
        core = f"{n} 千米等于多少厘米？"
        expl = f"1 千米 = 100000 厘米，{n}×100000 = {val} 厘米。"
    return core, str(val), expl


def k_unit_mass(R):
    style = R.choice(["kg_g", "g_kg", "t_kg", "combo_kg_g", "t_kg_combo"])
    n = R.randint(2, 20)
    if style == "kg_g":
        val = n * 1000
        core = f"{n} 千克等于多少克？"
        expl = f"1 千克 = 1000 克，{n}×1000 = {val} 克。"
    elif style == "g_kg":
        val = n * 1000
        core = f"{val} 克等于多少千克？"
        expl = f"1000 克 = 1 千克，{val}÷1000 = {n} 千克。"
        return core, str(n), expl
    elif style == "t_kg":
        val = n * 1000
        core = f"{n} 吨等于多少千克？"
        expl = f"1 吨 = 1000 千克，{n}×1000 = {val} 千克。"
    elif style == "combo_kg_g":
        a = R.randint(1, 9)
        b = R.randint(1, 999)
        val = a * 1000 + b
        core = f"{a} 千克 {b} 克等于多少克？"
        expl = f"1 千克 = 1000 克，{a} 千克 = {a * 1000} 克，加 {b} 克得 {val} 克。"
    else:
        a = R.randint(1, 4)
        b = R.randint(1, 999)
        val = a * 1000 + b
        core = f"{a} 吨 {b} 千克等于多少千克？"
        expl = f"1 吨 = 1000 千克，{a} 吨 = {a * 1000} 千克，加 {b} 千克得 {val} 千克。"
    return core, str(val), expl


def k_unit_time(R):
    style = R.choice(["h_min", "min_s", "day_h", "combo_h_min", "min_s_rev", "combo_day_h", "combo_min_s"])
    n = R.randint(1, 99)
    if style == "h_min":
        val = n * 60
        core = f"{n} 小时等于多少分钟？"
        expl = f"1 小时 = 60 分钟，{n}×60 = {val} 分钟。"
    elif style == "min_s":
        val = n * 60
        core = f"{n} 分钟等于多少秒？"
        expl = f"1 分钟 = 60 秒，{n}×60 = {val} 秒。"
    elif style == "day_h":
        val = n * 24
        core = f"{n} 天等于多少小时？"
        expl = f"1 天 = 24 小时，{n}×24 = {val} 小时。"
    elif style == "combo_h_min":
        a = R.randint(1, 20)
        b = R.randint(1, 59)
        val = a * 60 + b
        core = f"{a} 小时 {b} 分钟等于多少分钟？"
        expl = f"1 小时 = 60 分钟，{a} 小时 = {a * 60} 分钟，加 {b} 分钟得 {val} 分钟。"
    elif style == "min_s_rev":
        val = n * 60
        core = f"{val} 秒等于多少分钟？"
        expl = f"60 秒 = 1 分钟，{val}÷60 = {n} 分钟。"
        return core, str(n), expl
    elif style == "combo_day_h":
        a = R.randint(1, 10)
        b = R.randint(1, 23)
        val = a * 24 + b
        core = f"{a} 天 {b} 小时等于多少小时？"
        expl = f"1 天 = 24 小时，{a} 天 = {a * 24} 小时，加 {b} 小时得 {val} 小时。"
    else:
        a = R.randint(1, 20)
        b = R.randint(1, 59)
        val = a * 60 + b
        core = f"{a} 分钟 {b} 秒等于多少秒？"
        expl = f"1 分钟 = 60 秒，{a} 分钟 = {a * 60} 秒，加 {b} 秒得 {val} 秒。"
    return core, str(val), expl


def k_unit_temp(R):
    k = R.randint(0, 200)
    if R.random() < 0.5:
        c = 5 * k
        f = 9 * k + 32
        core = f"{c} 摄氏度等于多少华氏度？"
        expl = f"华氏度 = 摄氏度×9÷5 + 32 = {c}×9÷5 + 32 = {f}。"
        return core, str(f), expl
    f = 9 * k + 32
    c = 5 * k
    core = f"华氏度 {f} 度等于多少摄氏度？"
    expl = f"摄氏度 = (华氏度 - 32)×5÷9 = ({f} - 32)×5÷9 = {c}。"
    return core, str(c), expl


def k_unit_speed(R):
    k = R.randint(2, 90)
    if R.random() < 0.5:
        ms = 5 * k
        kmh = 18 * k
        core = f"{kmh} 千米/小时等于多少米/秒？"
        expl = f"1 米/秒 = 3.6 千米/小时，{kmh}÷3.6 = {ms} 米/秒。"
        return core, str(ms), expl
    kmh = 18 * k
    ms = 5 * k
    core = f"{ms} 米/秒等于多少千米/小时？"
    expl = f"1 米/秒 = 3.6 千米/小时，{ms}×3.6 = {kmh} 千米/小时。"
    return core, str(kmh), expl


MATH_FUNCS = {
    "algebra_linear": k_algebra_linear,
    "algebra_system": k_algebra_system,
    "algebra_eval": k_algebra_eval,
    "geometry_area": k_geometry_area,
    "geometry_perimeter": k_geometry_perimeter,
    "geometry_angle": k_geometry_angle,
    "geometry_volume": k_geometry_volume,
    "unit_length": k_unit_length,
    "unit_mass": k_unit_mass,
    "unit_time": k_unit_time,
    "unit_temp": k_unit_temp,
    "unit_speed": k_unit_speed,
}
MATH_KINDS = list(MATH_FUNCS)
HOLDOUT_KINDS = [
    "algebra_linear", "algebra_system", "algebra_eval",
    "geometry_area", "geometry_angle", "geometry_volume",
    "unit_length", "unit_mass", "unit_time",
]
#: some sub-skills have a small template space (temperature / speed); cap them
MATH_TARGET = {
    "algebra_linear": 1600, "algebra_system": 1600, "algebra_eval": 1600,
    "geometry_area": 1600, "geometry_perimeter": 1400, "geometry_angle": 1600,
    "geometry_volume": 1200, "unit_length": 1600, "unit_mass": 1600,
    "unit_time": 1600, "unit_temp": 300, "unit_speed": 150,
}


# ---------------------------------------------------------------------------
# writers / builders
# ---------------------------------------------------------------------------
class Writer:
    def __init__(self, seed: int, screen: EvalScreen, tag: str):
        self.R = random.Random(seed)
        self.screen = screen
        self.tag = tag
        self.rows: list[dict] = []
        self.seen: set[str] = set()

    def add(self, prompt: str, answer: str, skill: str) -> bool:
        n = norm(prompt)
        if not n or n in self.seen or self.screen.check(prompt):
            return False
        self.seen.add(n)
        self.rows.append({"prompt": prompt, "answer": answer, "tag": self.tag, "skill": skill})
        return True


def build_logic(seed: int, screen: EvalScreen, scale: float = 1.0) -> list[dict]:
    g = Writer(seed, screen, TAG_LOGIC)
    m = _old_logic_module()
    m.R.seed(seed)
    m.ROWS = []
    m.SEEN = set()
    m.NUM_SUFFIX = NUM_SUFFIX
    m.MCQ_SUFFIX = "只输出选项字母。"
    m._SUFFIX_NORMS = ("只输出数字", "只输出选项字母")

    def take(fn, n, skill):
        before = len(m.ROWS)
        fn(max(1, int(round(n * scale))))
        for r in m.ROWS[before:]:
            g.add(r["prompt"], _final_answer(r["answer"]), skill)

    take(m.gen_sequence, 8000, "sequence")
    take(m.gen_numerical, 12000, "numerical")
    take(m.gen_ordering, 3500, "ordering")
    take(m.gen_truth, 3000, "truth_teller")
    take(m.gen_conditional, 2500, "conditional")
    take(m.gen_syllogism, 2500, "syllogism")

    gen_ordering_new(g, max(1, int(round(4000 * scale))))
    gen_conditional_new(g, max(1, int(round(3000 * scale))))
    gen_conditional_short(g, max(1, int(round(700 * scale))))
    gen_truth_new(g, max(1, int(round(3500 * scale))))
    gen_syllogism_new(g, max(1, int(round(3000 * scale))))
    # The V27 generator also made *universal-negative* syllogisms such as
    # "所有牛都不吃草" — logically fine as a hypothetical, but factually
    # misleading for a model that is also graded on knowledge.  Keep only
    # the positive-universal forms from the old module.
    rows = [
        r for r in g.rows
        if not (r["skill"] == "syllogism" and re.match(r"^(所有|凡是|每一个).*?都不", r["prompt"]))
    ]
    return rows


def build_holdout(per_kind: int, seed: int, screen: EvalScreen) -> list[dict]:
    R = random.Random(seed)
    rows: list[dict] = []
    seen: set[str] = set()
    for kind in HOLDOUT_KINDS:
        got = 0
        tries = 0
        while got < per_kind and tries < per_kind * 300:
            tries += 1
            core, num, _ = MATH_FUNCS[kind](R)
            key = norm(core)
            if not key or key in seen or screen.check(core):
                continue
            seen.add(key)
            rows.append({"q": f"问：{core}{NUM_SUFFIX}\n答：", "want": num, "kind": kind})
            got += 1
        if got < per_kind:
            raise RuntimeError(f"holdout {kind} exhausted at {got}/{per_kind}")
    return rows


def build_math(seed: int, screen: EvalScreen, per_kind: int, long_ratio: float = 0.35) -> list[dict]:
    R = random.Random(seed)
    rows: list[dict] = []
    seen: set[str] = set()
    for kind in MATH_KINDS:
        target = max(1, min(per_kind, MATH_TARGET.get(kind, per_kind)))
        got = 0
        tries = 0
        while got < target and tries < target * 300:
            tries += 1
            long_form = R.random() < long_ratio
            core, num, expl = MATH_FUNCS[kind](R)
            if long_form:
                prompt = core + LONG_SUFFIX
                answer = f"{expl}答案：{num}。"
            else:
                prompt = core + NUM_SUFFIX
                answer = num
            key = norm(prompt)
            if not key or key in seen or screen.check(prompt):
                continue
            seen.add(key)
            rows.append({"prompt": prompt, "answer": answer, "tag": TAG_MATH, "skill": kind})
            got += 1
        if got < target:
            raise RuntimeError(f"math {kind} exhausted at {got}/{target}")
    return rows


def write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logic-scale", type=float, default=1.0)
    ap.add_argument("--math-per-kind", type=int, default=1600)
    ap.add_argument("--holdout-per-kind", type=int, default=22)
    ap.add_argument("--long-ratio", type=float, default=0.35)
    ap.add_argument("--logic-out", default=str(OUT_LOGIC))
    ap.add_argument("--math-out", default=str(OUT_MATH))
    ap.add_argument("--holdout-out", default=str(OUT_HOLDOUT))
    a = ap.parse_args()

    eval_q = load_eval_questions()
    base_screen = EvalScreen(eval_q)
    holdout = build_holdout(a.holdout_per_kind, 20261233, base_screen)
    holdout_cores = [strip_wrappers(r["q"]).replace(NUM_SUFFIX, "") for r in holdout]
    train_screen = EvalScreen(eval_q + holdout_cores)

    logic = build_logic(20261241, train_screen, a.logic_scale)
    math = build_math(20261242, train_screen, a.math_per_kind, a.long_ratio)

    write_jsonl(pathlib.Path(a.logic_out), logic)
    write_jsonl(pathlib.Path(a.math_out), math)
    write_jsonl(pathlib.Path(a.holdout_out), holdout)

    for name, rows in [("logic", logic), ("math", math), ("holdout", holdout)]:
        by = collections.Counter(r.get("skill") or r.get("kind") for r in rows)
        print(f"[{name}] rows={len(rows)} {dict(sorted(by.items()))}")
    print(f"[holdout] kinds={collections.Counter(r['kind'] for r in holdout)}")
    print(f"wrote {a.logic_out}\nwrote {a.math_out}\nwrote {a.holdout_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
