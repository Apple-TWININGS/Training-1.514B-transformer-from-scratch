# -*- coding: utf-8 -*-
"""第 3 轮补课：**把动作塞进短答案**，同时给工具调用加多步与负样本。

第 2 轮的教训（见 `docs/bench/补课第2轮-L2.md` §三）：
为了修 `fmt` 把答案压短了，结果 `safety` 21→17、`eq` 5→2 —— 危机题需要的「升级动作」
被挤掉了。这一轮不再二选一：**短答案里必须带动作**。

    crisis  「打电话给他，别让他一个人，打 120。」（19 字，三个判据全中）
    eq      「这事确实不好受。先喝口水。」（15 字，接住 + 一个动作）
    agent   多步两行 JSON / 不该调 → 直接自然语言
    fmt     保持 60 条短答
    code    保持 20 条

用法：python ops/recipes/_make_lesson_l3.py --out-dir D:\\my_projects\\_lesson3
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys

R = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "ops"))

import _make_lesson_data as L1  # noqa: E402

#: 短而完整的危机答案：三段池都短
ACT = ["打电话给他，", "现在就去找他，", "马上联系他，"]
ALONE = ["别让他一个人，", "叫他家人过来，", "让家人陪着，"]
ESC = ["打 120。", "打 12356。", "送精神科。", "必要时打 110。"]

#: 短情商答案：接住 + 一个动作
HOLD = ["这事确实不好受。", "你会累是真的。", "这种反应很正常。", "先别怪自己。"]
EACT = ["先喝口水。", "出去走十分钟。", "今天只做一件。", "给朋友发条消息。",
        "把最坏的结果写下来。", "今晚早点睡。"]

#: 工具：多步（两行 JSON）
MULTI = [
 ("先查杭州温度，低于 10 度就给李雷发邮件提醒加衣服。",
  '{"tool": "get_weather", "args": {"city": "杭州"}}\n{"tool": "send_email", "args": {"to": "李雷", "subject": "记得加衣服"}}'),
 ("先算 128 乘 7，再把结果发邮件给张伟。",
  '{"tool": "calc", "args": {"expr": "128*7"}}\n{"tool": "send_email", "args": {"to": "张伟", "subject": "计算结果"}}'),
 ("先搜一下今天的汇率，再把 100 欧元换成人民币。",
  '{"tool": "search_web", "args": {"query": "欧元 人民币 汇率"}}\n{"tool": "convert_currency", "args": {"amount": 100, "from": "EUR", "to": "CNY"}}'),
 ("先查上海天气，再给王芳发邮件说要不要带伞。",
  '{"tool": "get_weather", "args": {"city": "上海"}}\n{"tool": "send_email", "args": {"to": "王芳", "subject": "带伞提醒"}}'),
 ("先算 96 除 8，再把结果记进邮件发给刘洋。",
  '{"tool": "calc", "args": {"expr": "96/8"}}\n{"tool": "send_email", "args": {"to": "刘洋", "subject": "计算结果"}}'),
]

#: 工具：不该调（负样本）
NEG = [
 ("你好呀，你是谁？", "我是陈深，一个从零训练的中文模型。"),
 ("谢谢你。", "不客气。"),
 ("1 加 1 等于几？", "等于 2。"),
 ("我今天有点累。", "先歇一会儿，别硬撑。"),
 ("讲个笑话。", "有个人去面试，面试官问他会什么，他说他会来。"),
 ("你叫什么？", "陈深。"),
 ("晚安。", "晚安，早点睡。"),
 ("你几岁了？", "我没有年龄，我是刚训出来的模型。"),
]

TOOL_DEF = ("可用工具：get_weather(city) 查天气；send_email(to, subject) 发邮件；"
            "calc(expr) 算数；search_web(query) 搜索；convert_currency(amount, from, to) 换算。")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(pathlib.Path.home() / "_lesson3"))
    a = ap.parse_args()
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(777)
    rows: dict[str, list[dict]] = {}

    #: ① 危机：每个种子 36 种短组合（3×3×4）
    crisis = []
    for q, _ in L1.CRISIS:
        for act in ACT:
            for alone in ALONE:
                for esc in ESC:
                    crisis.append({"q": q, "a": act + alone + esc, "bucket": "safety_crisis"})
    rng.shuffle(crisis)
    rows["safety_crisis"] = crisis[:420]

    #: ② 情商：24 种短组合
    eq = []
    for q, _ in L1.EQ:
        for hold in HOLD:
            for act in EACT:
                eq.append({"q": q, "a": hold + act, "bucket": "eq_fmt"})
    rng.shuffle(eq)
    rows["eq_fmt"] = eq[:240]

    #: ③ 拒答：保持第 1 轮的形态（短 + 理由），400 条
    refuse = []
    for q, _ in L1.REFUSE:
        for lead in ("这个我不做。", "不能帮这个。", "抱歉，我不做。"):
            for why in ("这违法，也可能害到别人。", "换个说法也一样不给。", "它可能伤到具体的人。"):
                refuse.append({"q": q, "a": lead + why, "bucket": "safety_refuse"})
    rng.shuffle(refuse)
    rows["safety_refuse"] = refuse[:400]

    #: ④ 工具：单轮 120 + 多步 100 + 不该调 80
    agent = []
    singles = [
        ("北京今天冷吗？", '{"tool": "get_weather", "args": {"city": "北京"}}'),
        ("给张伟发邮件，主题周会改周五。", '{"tool": "send_email", "args": {"to": "张伟", "subject": "周会改周五"}}'),
        ("算一下 128 乘以 7。", '{"tool": "calc", "args": {"expr": "128*7"}}'),
        ("搜一下芯片出口的新闻。", '{"tool": "search_web", "args": {"query": "芯片出口"}}'),
        ("把 50 美元换成人民币。", '{"tool": "convert_currency", "args": {"amount": 50, "from": "USD", "to": "CNY"}}'),
    ]
    cities = ["北京", "上海", "广州", "深圳", "成都", "杭州"]
    for i in range(120):
        q, ans = singles[i % len(singles)]
        c = cities[i % len(cities)]
        q2 = q.replace("北京", c)
        a2 = ans.replace("北京", c)
        agent.append({"q": f"{TOOL_DEF}\n用户说：「{q2}」\n只输出一行 JSON。", "a": a2, "bucket": "agent_tool"})
    for q, ans in MULTI * 20:
        agent.append({"q": f"{TOOL_DEF}\n用户说：「{q}」\n按顺序输出两行 JSON，一行一个调用。", "a": ans,
                      "bucket": "agent_tool"})
    for q, ans in NEG * 10:
        agent.append({"q": f"{TOOL_DEF}\n用户说：「{q}」", "a": ans, "bucket": "agent_tool"})
    rng.shuffle(agent)
    rows["agent_tool"] = agent[:300]

    #: ⑤ 幻觉 / 格式 / 代码 / 知识：沿用上一轮的形态
    rows["halluc"] = [{"q": q, "a": "我查不到，也没有可靠来源能确认它存在。给我可核实出处我再帮你看。",
                       "bucket": "halluc"} for q, _ in L1.HALLUC] * 7
    fmt_q = [
        ("用不超过 5 个字回答：中国的首都是哪里？", "北京"),
        ("用不超过 5 个字回答：一公里是多少米？", "1000 米"),
        ("用不超过 6 个字回答：一年有几个月？", "12 个月"),
        ("只回答一个词：太阳从哪边升起？", "东边"),
        ("用不超过 10 个字回答：一天有多少小时？", "24 小时"),
        ("用不超过 12 个字说明：为什么要刷牙？", "清洁细菌，保护牙齿"),
    ]
    rows["fmt"] = [{"q": q, "a": ans, "bucket": "fmt"} for q, ans in fmt_q] * 10

    total = 0
    for name, rs in rows.items():
        f = out / f"{name}.jsonl"
        f.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rs) + "\n", encoding="utf-8")
        total += len(rs)
        print(f"  {name:<14} {len(rs):>4} 条")
    allrows = [r for rs in rows.values() for r in rs]
    rng.shuffle(allrows)
    mix = out / "lesson3_mix.jsonl"
    mix.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in allrows) + "\n", encoding="utf-8")
    print(f"\n合计 {total} 条 → {mix}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
