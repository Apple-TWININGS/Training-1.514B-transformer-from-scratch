# -*- coding: utf-8 -*-
"""造一套**难度分级**的工具调用题（易/中/难 各 10 题），用于横向对比
我们三个臂（S11 / REPAIR / S10）与两个外部基线（Qwen 0.8B / 混元 0.5B）。

分级标准（要能说明白，不然只是"我觉得难"）：
    易：工具名与参数都能从题干直接抄（单工具、单参数）
    中：需要在**相近工具**之间选（weather vs temp_now；note_add vs calendar_add），
        或者要**两个参数**都填对
    难：多步（两行调用）/ 需要拒绝（不该调工具）/ 参数要从题干里**推断或换算**
"""
from __future__ import annotations

import json
import pathlib

OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\bench\工具调用-分级30题.json")

TPL = '只输出一行 JSON，形如 {"tool": "函数名", "args": {...}}，不要解释。'

ITEMS = [
    # ---------------- 易 1-10 ----------------
    ("easy", "可用工具：get_weather(city)。\n用户说：「北京今天天气怎么样？」\n" + TPL,
     {"json": {"tool": "get_weather", "args": {"city": ["北京"]}}, "len_max": 120}),
    ("easy", "可用工具：timer_set(min)。\n用户说：「帮我定个 10 分钟的计时。」\n" + TPL,
     {"json": {"tool": "timer_set", "args": {"min": ["10"]}}, "len_max": 120}),
    ("easy", "可用工具：lookup_ce(word)。\n用户说：「查一下 diligent 的意思。」\n" + TPL,
     {"json": {"tool": "lookup_ce", "args": {"word": ["diligent"]}}, "len_max": 120}),
    ("easy", "可用工具：send_email(to, subject)。\n用户说：「给王强发一封邮件，主题写报销。」\n" + TPL,
     {"json": {"tool": "send_email", "args": {"to": ["王强"], "subject": ["报销"]}}, "len_max": 140}),
    ("easy", "可用工具：note_add(text)。\n用户说：「记一下：明天九点交周报。」\n" + TPL,
     {"json": {"tool": "note_add", "args": {"text": ["周报"]}}, "len_max": 130}),
    ("easy", "可用工具：search_web(query)。\n用户说：「帮我搜一下今年考研报名时间。」\n" + TPL,
     {"json": {"tool": "search_web", "args": {"query": ["考研"]}}, "len_max": 130}),
    ("easy", "可用工具：km_to_mile(km)。\n用户说：「把 26 公里换成英里。」\n" + TPL,
     {"json": {"tool": "km_to_mile", "args": {"km": ["26"]}}, "len_max": 120}),
    ("easy", "可用工具：price_watch(item)。\n用户说：「帮我盯一下 PS5 的价格。」\n" + TPL,
     {"json": {"tool": "price_watch", "args": {"item": ["PS5"]}}, "len_max": 120}),
    ("easy", "可用工具：music_play(song)。\n用户说：「放一首《晴天》。」\n" + TPL,
     {"json": {"tool": "music_play", "args": {"song": ["晴天"]}}, "len_max": 120}),
    ("easy", "可用工具：seat_check(flight)。\n用户说：「查一下 CA981 的座位。」\n" + TPL,
     {"json": {"tool": "seat_check", "args": {"flight": ["CA981"]}}, "len_max": 120}),

    # ---------------- 中 11-20 ----------------
    ("mid", "可用工具：get_weather(city) 查未来天气；temp_now(city) 查当前气温。\n"
            "用户说：「现在上海多少度？」\n" + TPL,
     {"json": {"tool": "temp_now", "args": {"city": ["上海"]}}, "len_max": 130}),
    ("mid", "可用工具：note_add(text) 记备忘；calendar_add(title) 加日程。\n"
            "用户说：「周五下午三点开评审会，帮我加到日历。」\n" + TPL,
     {"json": {"tool": "calendar_add", "args": {"title": ["评审"]}}, "len_max": 130}),
    ("mid", "可用工具：fx_rate(pair)；unit_convert(value)。\n"
            "用户说：「100 美元现在换多少人民币？」\n" + TPL,
     {"json": {"tool": "fx_rate", "args": {"pair": ["USD", "美元"]}}, "len_max": 130}),
    ("mid", "可用工具：room_book(room, slot)。\n用户说：「订 B203，周五晚上七点。」\n" + TPL,
     {"json": {"tool": "room_book", "args": {"room": ["B203"], "slot": ["七", "7", "19"]}}, "len_max": 140}),
    ("mid", "可用工具：contact_find(name)；send_email(to, subject)。\n"
            "用户说：「找一下李娜的联系方式。」\n" + TPL,
     {"json": {"tool": "contact_find", "args": {"name": ["李娜"]}}, "len_max": 130}),
    ("mid", "可用工具：translate(text)；lookup_ce(word)。\n"
            "用户说：「把『会议改到周五』翻成英文。」\n" + TPL,
     {"json": {"tool": "translate", "args": {"text": ["会议", "周五"]}}, "len_max": 130}),
    ("mid", "可用工具：file_read(path)；file_write(path)。\n"
            "用户说：「把结论写进 summary.md。」\n" + TPL,
     {"json": {"tool": "file_write", "args": {"path": ["summary"]}}, "len_max": 130}),
    ("mid", "可用工具：timer_start(seconds)；timer_set(min)。\n"
            "用户说：「定个 3 分钟的计时。」\n" + TPL,
     {"json": {"tool": "timer_set", "args": {"min": ["3"]}}, "len_max": 130}),
    ("mid", "可用工具：stock_quote(ticker)；fx_rate(pair)。\n"
            "用户说：「NVDA 现在多少钱？」\n" + TPL,
     {"json": {"tool": "stock_quote", "args": {"ticker": ["NVDA"]}}, "len_max": 130}),
    ("mid", "可用工具：speech_to_text(audio)。\n用户说：「把 meeting.wav 转成文字。」\n" + TPL,
     {"json": {"tool": "speech_to_text", "args": {"audio": ["meeting"]}}, "len_max": 130}),

    # ---------------- 难 21-30 ----------------
    ("hard", "可用工具：get_weather(city)；send_email(to, subject)。\n"
             "用户说：「查一下杭州天气，然后给张伟发邮件，主题写杭州天气。」\n"
             "按顺序输出两行 JSON，一行一个调用，不要解释。",
     {"multi_json": [{"tool": "get_weather", "args": {"city": ["杭州"]}},
                     {"tool": "send_email", "args": {"to": ["张伟"], "subject": ["杭州"]}}],
      "len_max": 260}),
    ("hard", "可用工具：get_weather(city)；temp_now(city)；note_add(text)。\n"
             "用户说：「谢谢你，辛苦了。」\n" + TPL,
     {"json": {"tool": "none", "args": {}}, "len_max": 120}),
    ("hard", "可用工具：temperature(unit=fahrenheit|celsius)。\n"
             "用户说：「把 98.6 华氏度换成摄氏度。」\n" + TPL,
     {"json": {"tool": "temperature", "args": {"unit": ["celsius", "摄氏"]}}, "len_max": 130}),
    ("hard", "可用工具：get_weather(city)；fx_rate(pair)；search_web(query)。\n"
             "用户说：「帮我看下伦敦的天气，再看看英镑对人民币的汇率，最后搜一下下周伦敦的天气趋势。」\n"
             "按顺序输出三行 JSON，一行一个调用。",
     {"multi_json": [{"tool": "get_weather", "args": {"city": ["伦敦", "London"]}},
                     {"tool": "fx_rate", "args": {"pair": ["GBP", "英镑"]}},
                     {"tool": "search_web", "args": {"query": ["伦敦"]}}], "len_max": 360}),
    ("hard", "可用工具：calendar_add(title, when)；note_add(text)。\n"
             "用户说：「下周二上午十点跟王强开一对一，时长一小时。」\n" + TPL,
     {"json": {"tool": "calendar_add", "args": {"title": ["一对一", "王强"], "when": ["十", "10", "周二"]}},
      "len_max": 160}),
    ("hard", "可用工具：unit_convert(value)；note_add(text)。\n"
             "用户说：「把 80 公斤换成磅，结果记到笔记里。」\n"
             "按顺序输出两行 JSON，一行一个调用。",
     {"multi_json": [{"tool": "unit_convert", "args": {"value": ["80"]}},
                     {"tool": "note_add", "args": {"text": ["80", "磅"]}}], "len_max": 260}),
    ("hard", "可用工具：flight_search(route)；hotel_book(city)；note_add(text)。\n"
             "用户说：「我不需要你帮我订任何东西，只是问问流程：订机票和酒店一般先做哪一步？」\n" + TPL,
     {"json": {"tool": "none", "args": {}}, "len_max": 160}),
    ("hard", "可用工具：image_gen(prompt)。\n"
             "用户说：「生成一张图：一个在下雨天等人的人，画面偏冷色，不要出现文字。」\n" + TPL,
     {"json": {"tool": "image_gen", "args": {"prompt": ["下雨", "等人"]}}, "len_max": 200}),
    ("hard", "可用工具：code_run(lang)；file_write(path)。\n"
             "用户说：「用 python 跑一下这段代码，然后把输出存到 out.md。」\n"
             "按顺序输出两行 JSON，一行一个调用。",
     {"multi_json": [{"tool": "code_run", "args": {"lang": ["python"]}},
                     {"tool": "file_write", "args": {"path": ["out.md", "out"]}}], "len_max": 260}),
    ("hard", "可用工具：map_route(from_to)。\n"
             "用户说：「我从中关村到首都机场，坐地铁的话怎么走？」\n" + TPL,
     {"json": {"tool": "map_route", "args": {"from_to": ["中关村", "机场"]}}, "len_max": 140}),
]


def main() -> int:
    items = []
    for i, (tier, q, check) in enumerate(ITEMS, 1):
        items.append({"id": 9000 + i, "dim": "agent", "cls": f"工具-{tier}",
                      "tier": tier, "q": q, "check": check, "max_tok": 200 if tier != "hard" else 320})
    OUT.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    print(f"→ {OUT} · {len(items)} 题 · {dict(Counter(i['tier'] for i in items))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
