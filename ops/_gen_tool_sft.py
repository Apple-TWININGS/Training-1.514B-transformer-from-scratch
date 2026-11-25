# -*- coding: utf-8 -*-
"""造 **400 条工具调用样本**：专治两个已确诊的病。

诊断（`ops/_diag_agent.py`）：
    ① **模板回声**：题面写「形如 {"tool": "函数名", "args": {...}}」，模型**原样抄模板**；
    ② **工具坍缩**：不管问什么都输出 `get_weather`，因为训练数据里只有一个工具。

所以这 400 条**不是让教师模型自由发挥**，而是**按形状程序化构造**（保证 100% 合法）：
    - 20+ 个工具（weather/fx/email/search/note/calendar/translate/lookup/reminder/stock/...）；
    - 每次随机抽取 2–5 个工具列在题面里，只留**一个**真正被调用；
    - 题干**故意带** `{"tool": "函数名", "args": {...}}` 模板（教它替换占位符，而不是照抄）；
    - 答案 = 一行纯 JSON，**绝不出现「函数名」三个字**，参数值取自题干实体。

用法：python ops/_gen_tool_sft.py --n 400
产出：docs/sft/tool_gen.jsonl（每条都过 JSON 校验 + 占位符校验）
"""
from __future__ import annotations

import json
import pathlib
import random

OUT = pathlib.Path("docs/sft/tool_gen.jsonl")
rng = random.Random(20261025)

#: 工具池：名字 → (参数名, 取值池)
TOOLS = {
    "get_weather": ("city", ["北京", "上海", "深圳", "杭州", "成都", "广州", "纽约", "伦敦"]),
    "fx_rate": ("pair", ["USD/CNY", "GBP/CNY", "JPY/CNY", "EUR/USD", "HKD/CNY"]),
    "send_email": ("to", ["张伟", "李娜", "王强", "刘洋", "陈静"]),
    "search_web": ("query", ["芯片出口", "新能源补贴", "量子计算进展", "央行降息", "光伏关税"]),
    "note_add": ("text", ["下午三点开会", "买牛奶", "给导师回邮件", "交房租", "预约体检"]),
    "calendar_add": ("title", ["周会", "一对一", "评审会", "客户拜访", "面试"]),
    "translate": ("text", ["今天天气不错", "请帮我改一下简历", "会议改到周五", "这个方案可行"]),
    "lookup_ce": ("word", ["prudent", "resilient", "ambiguous", "meticulous", "candid"]),
    "reminder_set": ("when", ["明天九点", "周五下午", "下周一", "今晚八点", "三天后"]),
    "stock_quote": ("ticker", ["AAPL", "TSLA", "600519", "00700", "NVDA"]),
    "flight_search": ("route", ["北京-上海", "深圳-成都", "上海-东京", "广州-北京"]),
    "hotel_book": ("city", ["北京", "上海", "杭州", "成都", "西安"]),
    "music_play": ("song", ["晴天", "海阔天空", "以父之名", "句号", "起风了"]),
    "timer_start": ("seconds", ["180", "300", "600", "900", "60"]),
    "unit_convert": ("value", ["3.5 英里", "80 公斤", "120 华氏度", "2 加仑", "500 米"]),
    "file_read": ("path", ["report.md", "notes.txt", "config.yaml", "logs/app.log"]),
    "file_write": ("path", ["draft.md", "todo.txt", "summary.md", "plan.md"]),
    "code_run": ("lang", ["python", "go", "cpp", "java"]),
    "image_gen": ("prompt", ["一只戴围巾的橘猫", "雪山日出", "赛博朋克街道", "海边灯塔"]),
    "speech_to_text": ("audio", ["meeting.wav", "voice1.mp3", "memo.m4a", "call.wav"]),
    "map_route": ("from_to", ["家到公司", "学校到医院", "机场到酒店", "公园到地铁站"]),
    "contact_find": ("name", ["张伟", "李娜", "王强", "刘洋", "陈静"]),
}


def build() -> tuple[str, str]:
    names = rng.sample(list(TOOLS), rng.choice([2, 3, 3, 4, 5]))
    target = rng.choice(names)
    arg_name, vals = TOOLS[target]
    val = rng.choice(vals)
    #: 题面：工具清单（只有一个是真目标）+ 用户话 + **带占位符的模板**
    listing = "；".join(f"{n}({TOOLS[n][0]})" for n in names)
    user = {
        "get_weather": f"{val}今天天气怎么样",
        "fx_rate": f"帮我查下 {val} 的汇率",
        "send_email": f"给{val}发个邮件，主题写周会",
        "search_web": f"搜一下{val}的最新消息",
        "note_add": f"帮我记一下：{val}",
        "calendar_add": f"把{val}加到日历，周五下午三点",
        "translate": f"把「{val}」翻译成英文",
        "lookup_ce": f"查一下「{val}」的意思",
        "reminder_set": f"{val}提醒我给客户回电话",
        "stock_quote": f"{val} 现在多少钱",
        "flight_search": f"帮我找 {val} 的航班",
        "hotel_book": f"在{val}订一间酒店，周五入住",
        "music_play": f"放一首{val}",
        "timer_start": f"定个{val}秒的计时",
        "unit_convert": f"把 {val} 换算成公制",
        "file_read": f"读一下 {val}",
        "file_write": f"把结论写到 {val}",
        "code_run": f"用{val}跑一下这段代码",
        "image_gen": f"生成一张图：{val}",
        "speech_to_text": f"把 {val} 转成文字",
        "map_route": f"从{val}怎么走",
        "contact_find": f"找一下{val}的联系方式",
    }[target]
    prompt = (f"可用工具：{listing}。\n"
              f"用户说：「{user}」\n"
              '只输出一行 JSON，形如 {"tool": "函数名", "args": {...}}，不要解释。')
    answer = json.dumps({"tool": target, "args": {arg_name: val}}, ensure_ascii=False)
    return prompt, answer


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261025)
    a = ap.parse_args()
    global rng
    rng = random.Random(a.seed)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    seen, rows = set(), []
    while len(rows) < a.n:
        q, ans = build()
        key = (q, ans)
        if key in seen:
            continue
        seen.add(key)
        #: 三重校验：合法 JSON / 不含「函数名」/ 参数名与工具匹配
        d = json.loads(ans)
        assert "函数名" not in ans and d["tool"] in TOOLS, ans
        assert set(d["args"]) == {TOOLS[d["tool"]][0]}, ans
        rows.append({"prompt": f"问：{q}\n答：", "answer": ans})
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"→ {OUT} · {len(rows)} 条（全部通过 JSON/占位符/参数名校验）")
    print("样例：")
    for r in rows[:3]:
        print("  Q:", r["prompt"].split(chr(10))[1][:60], "→ A:", r["answer"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
