#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""造 `sft_agent_loop`：**多步工具轨迹**，不是「一问一 JSON」。

用户 2026-10-31：「如果他套个壳子真的干活了才算过关，所以需要全面一点，不是这种问答」
——意思是评测要的其实是 agent 能力：看到中间结果后决定下一步。

本桶的三类样本
-------------
1. **条件分支**：先查天气 → 依据结果决定是否发邮件；
2. **错误恢复**：工具返回 error → 换参数重试，或向用户说明；
3. **收尾**：所有步骤做完 → 用自然语言给结论（不是再吐 JSON）。

格式（单轮文本，壳子里可以逐段喂）
----------------------------------
prompt：
    问：<用户请求>
    可用工具：get_weather(city)、send_email(to, subject)、convert_currency(amount, from, to)、search_web(query)
    已完成：
    1) get_weather({'city': '北京'}) → {'desc': '小雨', 'temp': 15}
    下一步？
answer：
    {"tool": "send_email", "args": {"to": "张伟", "subject": "北京今天小雨，记得带伞"}}
    —— 或者收尾时是自然语言：「查完了，北京今天小雨 15 度，已经给张伟发了提醒。」

产物
----
    docs/sft/buckets_final4/sft_agent_loop.jsonl
    docs/sft/_agent_loop.md
"""
from __future__ import annotations

import json
import pathlib
import random

OUT = pathlib.Path("docs/sft/buckets_final4/sft_agent_loop.jsonl")
REPORT = pathlib.Path("docs/sft/_agent_loop.md")

TOOLS = ("可用工具：get_weather(city) 查天气；send_email(to, subject) 发邮件；"
         "convert_currency(amount, from, to) 换汇；search_web(query) 搜索")
CITIES = ["北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", "西安"]
PEOPLE = ["张伟", "老王", "李娜", "陈晨", "刘洋", "赵敏"]
WEATHER = [("小雨", 15), ("晴", 26), ("阴", 19), ("大雨", 13), ("多云", 22), ("雪", -2)]


def j(o) -> str:
    return json.dumps(o, ensure_ascii=False)


def main() -> int:
    rng = random.Random(20261031)
    rows = []

    def add(prompt: str, answer: str, tag: str) -> None:
        rows.append({"prompt": prompt, "answer": answer, "tag": tag, "source": "agent_loop"})

    # 1) 条件分支：查天气结果 → 决定是否发邮件
    for _ in range(160):
        city, person = rng.choice(CITIES), rng.choice(PEOPLE)
        desc, temp = rng.choice(WEATHER)
        need = desc in ("小雨", "大雨", "雪")
        head = (f"问：先查一下{city}的天气，如果下雨或下雪就给{person}发邮件提醒带伞。\n"
                f"{TOOLS}\n已完成：\n1) get_weather({{'city': '{city}'}}) → "
                f"{{'desc': '{desc}', 'temp': {temp}}}\n下一步？")
        if need:
            ans = j({"tool": "send_email", "args": {
                "to": person, "subject": f"{city}今天{desc}，记得带伞"}})
            add(head, ans, "loop_call")
            # 收尾：邮件发出后给结论
            tail = head + f"\n2) send_email({{'to': '{person}', 'subject': '…'}}) → {{'ok': true}}\n下一步？"
            add(tail, f"查完了：{city}今天{desc}、{temp} 度，已经给{person}发了提醒，让他带伞。",
                "loop_final")
        else:
            add(head, f"查过了：{city}今天{desc}、{temp} 度，不用带伞，也不需要发邮件。",
                "loop_final")

    # 2) 错误恢复：城市不存在 / 缺参数
    for _ in range(120):
        bad = rng.choice(["北京币", "上梅", "广洲", "深川", "杭洲"])
        person = rng.choice(PEOPLE)
        head = (f"问：查一下{bad}的天气。\n{TOOLS}\n已完成：\n"
                f"1) get_weather({{'city': '{bad}'}}) → {{'error': 'city_not_found'}}\n下一步？")
        if rng.random() < 0.5:
            good = rng.choice(CITIES)
            add(head, j({"tool": "get_weather", "args": {"city": good}}), "loop_retry")
        else:
            add(head, f"没有找到「{bad}」这个城市，你是不是想说{rng.choice(CITIES)}？"
                      f"确认后我再查。", "loop_ask")

    # 3) 多步换汇 + 汇报
    for _ in range(120):
        amt = rng.choice(["300", "1200", "80"])
        f, t = rng.choice([("USD", "JPY"), ("人民币", "美元"), ("欧元", "人民币")])
        rate = round(rng.uniform(0.9, 160), 2)
        conv = round(float(amt) * rate, 2)
        head = (f"问：把 {amt} {f} 换成 {t}，然后告诉我结果。\n{TOOLS}\n已完成：\n"
                f"1) convert_currency({{'amount': '{amt}', 'from': '{f}', 'to': '{t}'}}) → "
                f"{{'result': {conv}}}\n下一步？")
        add(head, f"{amt} {f} 按当前汇率约合 {conv} {t}。", "loop_final")

    # 4) 搜索后收尾
    for _ in range(120):
        topic = rng.choice(["芯片出口", "大模型论文", "新能源车", "量子计算", "光伏产能"])
        head = (f"问：搜一下{topic}的最新进展，然后总结两句。\n{TOOLS}\n已完成：\n"
                f"1) search_web({{'query': '{topic}'}}) → "
                f"{{'results': ['{topic}相关报道 A', '{topic}相关报道 B']}}\n下一步？")
        add(head, f"关于{topic}：最近主要有两条消息，一条是行业层面的产能/政策变化，"
                  f"另一条是技术侧的进展。要展开哪一条？", "loop_final")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from collections import Counter
    c = Counter(r["tag"] for r in rows)
    lines = ["# sft_agent_loop（多步工具轨迹）", "",
             f"共 **{len(rows)}** 条", "",
             "| 类型 | 条数 | 说明 |", "|---|---|---|",
             f"| `loop_call` | {c.get('loop_call', 0)} | 看到中间结果后决定下一步调什么 |",
             f"| `loop_final` | {c.get('loop_final', 0)} | 步骤齐了 → 自然语言收尾 |",
             f"| `loop_retry` | {c.get('loop_retry', 0)} | 工具报错 → 换参数重试 |",
             f"| `loop_ask` | {c.get('loop_ask', 0)} | 工具报错 → 反问用户 |",
             "", "> 与 `sft_tool` 的分工：`sft_tool` 是**单轮**（bench 的 agent 判据只给一轮 + 工具清单），"
             "`sft_agent_loop` 是**多轮轨迹**（壳子里能逐段喂），两者都要有。"]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(rows)} 条 · 类型 {dict(c)} → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
