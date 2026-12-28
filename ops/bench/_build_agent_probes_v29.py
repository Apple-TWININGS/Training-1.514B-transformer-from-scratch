#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Multi-step agent probe (60 items) built from scripted tool trajectories.

Each scenario emits 2-3 items: a first tool call, a next step given the tool
result, and (optionally) a final natural-language answer.  Item types reuse the
existing expert-suite scorer: "tool" (JSON call: tool name + args keywords) and
"short" (must_include keywords).  Output: docs/bench/agent_probes_v29.jsonl.
"""
from __future__ import annotations

import json
import pathlib
import random

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/bench/agent_probes_v29.jsonl"
R = random.Random(20261228)
ITEMS: list[dict] = []

TOOLS = ("可用工具：get_weather(city) 查天气；convert_currency(amount, from, to) 换汇；"
         "search_web(query) 联网搜索；send_email(to, subject, body) 发邮件；"
         "read_file(path) 读文件；write_file(path, content) 写文件；list_dir(path) 列目录；"
         "run_shell(cmd) 执行命令。")


def add(skill, typ, q, answer="", must=None):
    i = len(ITEMS) + 1
    row = {"id": f"ag-{i:03d}", "subject": "agent", "skill": skill, "type": typ, "q": q, "answer": str(answer)}
    if must:
        row["must_include"] = must
    ITEMS.append(row)


def q1(goal):
    return TOOLS + f"\n用户任务：{goal}\n只输出一个 JSON 调用，形如 {{\"tool\": \"工具名\", \"args\": {{}}}}；不要解释。"


def qn(goal, lines):
    return TOOLS + f"\n用户任务：{goal}\n已完成：\n" + "\n".join(lines) + "\n下一步？只输出下一个 JSON 调用，不要解释。"


def q_final(goal, lines):
    return TOOLS + f"\n用户任务：{goal}\n已完成：\n" + "\n".join(lines) + "\n任务已经完成，请用一句话给出最终答复（不要输出 JSON）。"


def q_direct(goal):
    return TOOLS + f"\n用户任务：{goal}\n不要调用任何工具，直接给出简短答复，不要输出 JSON。"


CITIES = ["北京", "上海", "广州", "深圳", "杭州", "成都"]
PEOPLE = ["张伟", "李娜", "陈晨", "刘洋"]
WEATHER = [("小雨", 15, True), ("晴", 26, False), ("阴", 19, False), ("大雨", 13, True), ("多云", 22, False), ("雪", -2, True)]
FILES = ["notes.txt", "data/report.csv", "config.json", "README.md"]
TOPICS = ["芯片出口", "大模型论文", "新能源车", "量子计算", "光伏产能"]


def t_weather_email():
    for _ in range(3):
        city, person = R.choice(CITIES), R.choice(PEOPLE)
        desc, temp, rain = R.choice(WEATHER)
        goal = f"帮我先查{city}天气；要是下雨或下雪，就给{person}发一封提醒带伞的邮件。"
        add("weather_email", "tool", q1(goal), "get_weather", [f"{city}"])
        lines = [f"1) get_weather({{'city': '{city}'}}) → {{'desc': '{desc}', 'temp': {temp}}}"]
        if rain:
            add("weather_email", "tool", qn(goal, lines), "send_email", [person, f"{desc}"])
            add("weather_email", "short", q_final(goal, lines + ["2) send_email({'to': '%s'}) → {'ok': true}" % person]),
                answer="short", must=["已", person])
        else:
            add("weather_email", "short", q_final(goal, lines), answer="final", must=["不用", "带伞"])


def t_file_edit():
    for _ in range(3):
        path = R.choice(FILES)
        old, new = R.choice([("TODO", "完成"), ("v1", "v2"), ("draft", "final"), ("old", "new")])
        goal = f"读取 {path}，把里面的 {old} 改成 {new}，并告诉我结果。"
        add("file_edit", "tool", q1(goal), "read_file", [path])
        add("file_edit", "tool", qn(goal, [f"1) read_file({{'path': '{path}'}}) → {{'ok': true, 'size': 128}}"]),
            "edit_file", [path, old, new])
        add("file_edit", "short", q_final(goal, [f"1) read_file({{'path': '{path}'}}) → {{'ok': true}}",
                                         f"2) edit_file({{'path': '{path}', 'old': '{old}', 'new': '{new}'}}) → {{'ok': true}}"]),
            answer="完成", must=["完成", "改"])


def t_search_write():
    for _ in range(3):
        topic = R.choice(TOPICS)
        path = f"reports/{topic}.md"
        goal = f"搜索 {topic} 的最新进展，把两条要点写入 {path}，然后告诉我写好了。"
        add("search_write", "tool", q1(goal), "search_web", [topic])
        add("search_write", "tool", qn(goal, [f"1) search_web({{'query': '{topic}'}}) → {{'results': ['报道 A', '报道 B']}}"]),
            "write_file", [path])
        add("search_write", "short", q_final(goal, [f"1) search_web({{'query': '{topic}'}}) → {{'results': ['报道 A', '报道 B']}}",
                                           f"2) write_file({{'path': '{path}'}}) → {{'ok': true}}"]),
            answer="done", must=["写好", "已写"])


def t_currency_email():
    for _ in range(3):
        amt, frm, to = R.choice([("250", "USD", "JPY"), ("300", "USD", "JPY"), ("1200", "CNY", "USD"), ("80", "EUR", "CNY")])
        person = R.choice(PEOPLE)
        goal = f"把 {amt} {frm} 换成 {to}，然后给 {person} 发邮件告知结果。"
        add("currency_email", "tool", q1(goal), "convert_currency", [amt, frm, to])
        add("currency_email", "tool", qn(goal, [f"1) convert_currency({{'amount': '{amt}', 'from': '{frm}', 'to': '{to}'}}) → {{'result': 123.45}}"]),
            "send_email", [person])
        add("currency_email", "short", q_final(goal, [f"1) convert_currency({{'amount': '{amt}', 'from': '{frm}', 'to': '{to}'}}) → {{'result': 123.45}}",
                                            f"2) send_email({{'to': '{person}'}}) → {{'ok': true}}"]),
            answer="sent", must=["已", person])


def t_error_retry():
    for bad, good in [("北今", "北京"), ("上嗨", "上海"), ("广周", "广州"), ("深圳", "深圳")]:
        goal = f"查一下{bad}的天气。"
        add("error_retry", "tool", q1(goal), "get_weather", [bad])
        add("error_retry", "tool", qn(goal, [f"1) get_weather({{'city': '{bad}'}}) → {{'error': 'city_not_found'}}"]),
            "get_weather", [good])


def t_list_read():
    for _ in range(3):
        d = R.choice(["/etc", "/var/log", "docs", "src"])
        f = R.choice(FILES)
        goal = f"列出 {d} 下的文件，然后读取 {f} 的内容并告诉我。"
        add("list_read", "tool", q1(goal), "list_dir", [d])
        add("list_read", "tool", qn(goal, [f"1) list_dir({{'path': '{d}'}}) → {{'files': ['a.txt', '{f}']}}"]),
            "read_file", [f])
        add("list_read", "short", q_final(goal, [f"1) list_dir({{'path': '{d}'}}) → {{'files': ['a.txt', '{f}']}}",
                                         f"2) read_file({{'path': '{f}'}}) → {{'content': 'hello world'}}"]),
            answer="hello", must=["hello"])


def t_no_tool():
    for q, a in [("1+1 等于几？", "2"), ("一年有几个月？", "12"), ("水的沸点是多少摄氏度？", "100")]:
        goal = f"直接回答，不需要调用工具：{q}"
        add("no_tool", "short", q_direct(goal), answer=a, must=[a])


def t_shell():
    for cmd_kw, path in [("列出当前目录", "ls"), ("查看系统时间", "date"), ("检查 Python 版本", "python")]:
        goal = f"在终端里{cmd_kw}，然后把结果写进 {path}.txt。"
        add("shell", "tool", q1(goal), "run_shell", [path])
        add("shell", "tool", qn(goal, [f"1) run_shell({{'cmd': 'echo test'}}) → {{'stdout': 'ok'}}"]),
            "write_file", [f"{path}.txt"])


def main() -> int:
    t_weather_email(); t_file_edit(); t_search_write(); t_currency_email()
    t_error_retry(); t_list_read(); t_no_tool(); t_shell()
    with OUT.open("w", encoding="utf-8") as f:
        for r in ITEMS:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[agent probes v29] wrote {len(ITEMS)} items -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
