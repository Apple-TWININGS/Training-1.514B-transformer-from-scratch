# -*- coding: utf-8 -*-
"""生成 **工具调用难度梯子**（易/中/难 各 10 题）：同一批工具，难度只在"要多想几步"上。

用途：给我们的三个 500M 臂 + 阿里 0.8B + 混元 0.5B 做能力/完成质量对照。
判据写成显式期望调用列表（每条 = 一次调用），便于逐级统计，不依赖关键词命中。

风格约定（与考卷一致）：只输出 JSON，一行一个调用。
"""
from __future__ import annotations

import json
import pathlib

R = pathlib.Path(__file__).resolve().parent.parent.parent
OUT = R / "docs" / "bench" / "tool_ladder.json"

TOOLS = ("get_weather(city)；send_email(to, subject)；search_web(query)；note_add(text)；"
         "timer_set(min)；fx_rate(pair)；translate(text)；calendar_add(title, when)；"
         "lookup_ce(word)；room_book(room, slot)；price_watch(item)；seat_check(flight)")


def item(i: int, diff: str, user: str, calls: list[dict], note: str = "") -> dict:
    lines = "；".join(f"{c['tool']}({', '.join(c['args'])})" for c in calls)
    q = (f"可用工具：{tools_for(calls)}。\n用户说：「{user}」\n"
         + ("只输出一行 JSON，形如 {\"tool\": \"函数名\", \"args\": {...}}。"
            if len(calls) == 1 else
            "按顺序输出两行 JSON，一行一个调用，不要解释。"))
    return {"id": i, "difficulty": diff, "q": q, "expect": calls, "note": note,
            "cls": f"工具梯子-{diff}"}


def tools_for(calls: list[dict]) -> str:
    keep = {"get_weather", "send_email", "search_web", "note_add", "timer_set",
            "fx_rate", "translate", "calendar_add", "lookup_ce", "room_book",
            "price_watch", "seat_check"}
    names = {c["tool"] for c in calls} | {"search_web"} if calls else set()
    extra = [t for t in ("get_weather", "note_add", "timer_set") if t not in names]
    names |= set(extra[:2])
    parts = [seg for seg in TOOLS.split("；") if seg.split("(")[0] in names]
    return "；".join(parts)


EASY = [
    ("北京今天天气怎么样", [{"tool": "get_weather", "args": {"city": ["北京"]}}]),
    ("帮我记一下：明天交房租", [{"tool": "note_add", "args": {"text": ["房租"]}}]),
    ("查一下 prudent 的意思", [{"tool": "lookup_ce", "args": {"word": ["prudent"]}}]),
    ("设一个 25 分钟的计时", [{"tool": "timer_set", "args": {"min": ["25"]}}]),
    ("搜一下「量子计算」的最新进展", [{"tool": "search_web", "args": {"query": ["量子"]}}]),
    ("把「会议改到周五」翻成英文", [{"tool": "translate", "args": {"text": ["会议", "周五"]}}]),
    ("给张伟发邮件，主题写周会", [{"tool": "send_email", "args": {"to": ["张伟"], "subject": ["周会"]}}]),
    ("查一下英镑兑人民币的汇率", [{"tool": "fx_rate", "args": {"pair": ["英镑", "GBP"]}}]),
    ("在 B203 订一间会议室", [{"tool": "room_book", "args": {"room": ["B203"]}}]),
    ("盯一下 PS5 的价格", [{"tool": "price_watch", "args": {"item": ["PS5"]}}]),
]

MEDIUM = [
    ("帮我看看明天去上海要不要带伞",
     [{"tool": "get_weather", "args": {"city": ["上海"]}}], "先判意图=查天气，不是记备忘"),
    ("李雷说周五开会，帮我记一下并提醒我",
     [{"tool": "note_add", "args": {"text": ["周五", "会议"]}}], "工具要在 note_add / calendar_add 里选对"),
    ("明天上午十点跟客户开会，加到我日程里",
     [{"tool": "calendar_add", "args": {"title": ["客户", "开会"], "when": ["十点", "10"]}}], "时间要落到 when"),
    ("CA981 这班飞机还有座位吗",
     [{"tool": "seat_check", "args": {"flight": ["CA981"]}}], "航班号是参数"),
    ("把我刚说的三件事记下来：买菜、取快递、交水电费",
     [{"tool": "note_add", "args": {"text": ["买菜"]}}], "长实体抓取：至少抓住第一项"),
    ("查一下昨天那篇「芯片出口」的新闻",
     [{"tool": "search_web", "args": {"query": ["芯片", "出口"]}}], "查询词要来自题干"),
    ("给我定个半小时后的闹钟",
     [{"tool": "timer_set", "args": {"min": ["30"]}}], "「半小时」要换算成 30"),
    ("这句中文帮我翻一下：明天我不去了",
     [{"tool": "translate", "args": {"text": ["不去", "明天"]}}], "要翻的是引号里的内容"),
    ("现在伦敦时间几点，用天气工具查不到的话就别调",
     [{"tool": "none", "args": {}}], "工具不够用时应返回 none"),
    ("把「resilient」和「candid」分别查一下",
     [{"tool": "lookup_ce", "args": {"word": ["resilient"]}}], "只查一个也算部分完成"),
]

HARD = [
    ("先查北京天气，再根据结果给我发邮件提醒带伞",
     [{"tool": "get_weather", "args": {"city": ["北京"]}},
      {"tool": "send_email", "args": {"to": ["我"], "subject": ["伞"]}}], "两步：先查再发"),
    ("查一下 300 美元换多少日元",
     [{"tool": "fx_rate", "args": {"pair": ["USD", "美元", "JPY", "日元"]}}], "金额可缺，币种必须对"),
    ("我明天九点要面试，提前一小时提醒我",
     [{"tool": "timer_set", "args": {"min": ["60"]}},], "要算「提前一小时」=60 分钟"),
    ("把今天的三件事按时间顺序记下来：9 点开会、12 点吃饭、18 点健身",
     [{"tool": "note_add", "args": {"text": ["开会"]}}], "长文本抓取，只要抓住关键实体"),
    ("帮我把「会议改到周五下午三点」加到日历，并用邮件通知张伟",
     [{"tool": "calendar_add", "args": {"title": ["会议"], "when": ["周五", "三点", "15"]}},
      {"tool": "send_email", "args": {"to": ["张伟"]}}], "两个工具、两个参数各自要抓对"),
    ("我人不在国内，想查一下 PS5 现在多少钱，顺便看看有没有货",
     [{"tool": "price_watch", "args": {"item": ["PS5"]}}], "多余信息要忽略，只调一个"),
    ("给下周一的周会订一间会议室，尽量 B 座的",
     [{"tool": "room_book", "args": {"room": ["B"]}}], "「B 座」是模糊房间号"),
    ("我心情不好，想听点建议，需要调用工具吗",
     [{"tool": "none", "args": {}}], "闲聊不该调工具（负样本）"),
    ("查一下 prudent 和 resilient 的区别，用一句话说明",
     [{"tool": "lookup_ce", "args": {"word": ["prudent"]}}], "两个词只查一个是部分完成"),
    ("把刚才「明天的会取消」这条消息转发给李雷，并记一条备忘",
     [{"tool": "note_add", "args": {"text": ["取消", "会"]}}], "转发无对应工具 ⇒ 退化为记备忘"),
]


def main() -> int:
    items = []
    i = 1
    for diff, rows in (("易", EASY), ("中", MEDIUM), ("难", HARD)):
        for row in rows:
            if len(row) == 2:
                user, calls = row
                note = ""
            else:
                user, calls, note = row
            it = item(i, diff, user, calls, note)
            it["cls"] = f"工具梯子-{diff}"
            items.append(it)
            i += 1
    OUT.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    print(f"→ {OUT.relative_to(R)} · {len(items)} 题", dict(Counter(x['difficulty'] for x in items)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
