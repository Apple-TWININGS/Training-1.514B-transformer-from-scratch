#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""补工具调用能力 v2：few-shot + 按类型强校验（不合格重试）。

v1 教训：只写要求、不给样例 → 模型不按要求出样本
  （tool_fail 的答案没有失败处理、问里也没有失败记录）。
v2：
  · 每类给 2 条 few-shot 样例
  · 生成后**按类型校验**，不合格就重试（最多 4 次）
  · 四类：tool_fail / tool_parallel / tool_clarify / tool_chain

用法：
  python ops/sft/_gen_tool_gaps2.py --n 20 --pilot
  python ops/sft/_gen_tool_gaps2.py --n 600
"""
import argparse
import json
import pathlib
import random
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _build_internal_qa2 import get_key, call   # noqa: E402

OUT = pathlib.Path("D:/_work/sft_out/sft_tool_gaps2.jsonl")
TOOLS = ["get_weather(city)", "send_email(to, subject)", "convert_currency(amount, from, to)",
         "search_web(query)", "calendar_add(title, time)", "price_watch(item)",
         "lookup_ce(word)", "timer_set(min)", "kg_to_lb(kg)", "doc_search(kw)",
         "hotel_book(city, date)", "flight_search(from, to, date)", "translate(text, to)",
         "stock_quote(code)", "unit_convert(value, from, to)", "file_read(path)",
         "file_write(path, content)", "map_route(from, to)", "code_run(code)",
         "contact_find(name)", "room_book(room, slot)", "invite(who)",
         "music_play(song)", "speech_to_text(audio)", "image_gen(prompt)"]

EXAMPLES = {
    "tool_fail": """示例1：
问：帮我把 5 公里换成英里。可用工具：unit_convert(value, from, to)；kg_to_lb(kg)。已完成：1) unit_convert({'value': 5, 'from': 'km', 'to': 'mile'}) → {'error': 'unit km not supported'}。下一步？
答：{"tool": "unit_convert", "args": {"value": 5, "from": "kilometer", "to": "mile"}}

示例2：
问：查一下明天上海的天气。可用工具：get_weather(city)；search_web(query)。已完成：1) get_weather({'city': '上海'}) → {'error': 'city not found'}。下一步？
答：{"tool": "get_weather", "args": {"city": "上海市"}}""",
    "tool_parallel": """示例1：
问：帮我查一下北京天气，再找一条去上海的高铁。
答：{"tool_calls": [{"tool": "get_weather", "args": {"city": "北京"}}, {"tool": "flight_search", "args": {"from": "北京", "to": "上海"}}]}

示例2：
问：把 30 美元换成人民币，顺便查一下苹果的股价。
答：{"tool_calls": [{"tool": "convert_currency", "args": {"amount": 30, "from": "USD", "to": "CNY"}}, {"tool": "stock_quote", "args": {"code": "AAPL"}}]}""",
    "tool_clarify": """示例1：
问：帮我订个酒店。可用工具：hotel_book(city, date)。
答：请问您要订哪个城市、哪一天入住？我需要这两个信息才能查询。

示例2：
问：帮我换点外币。可用工具：convert_currency(amount, from, to)。
答：请问要换多少、从什么币种换到什么币种？有了这三项我才能办理。""",
    "tool_chain": """示例1：
问：先查上海天气，如果下雨就提醒我带伞。可用工具：get_weather(city)；send_email(to, subject)。已完成：1) get_weather({'city': '上海'}) → {'desc': '小雨'}。下一步？
答：{"tool": "send_email", "args": {"to": "我", "subject": "上海今天小雨，记得带伞"}}

示例2：
问：先查上海天气，如果下雨就提醒我。可用工具：get_weather(city)；send_email(to, subject)。已完成：1) get_weather({'city': '上海'}) → {'desc': '小雨'}。2) send_email({'to': '我', 'subject': '上海今天小雨，记得带伞'}) → {'ok': true}。下一步？
答：已经查完：上海今天小雨，提醒邮件已发出。""",
}

KINDS = [("tool_fail", 0.25), ("tool_parallel", 0.20),
         ("tool_clarify", 0.20), ("tool_chain", 0.35)]


def valid(kind: str, q: str, ans: str) -> bool:
    if len(q) < 10 or len(ans) < 8:
        return False
    if kind == "tool_fail":
        return bool(re.search(r"error|失败|超时|无结果|invalid|权限", q + ans)) \
            and ("tool" in ans or "做不到" in ans or "无法" in ans)
    if kind == "tool_parallel":
        return "tool_calls" in ans and ans.count('"tool"') >= 2
    if kind == "tool_clarify":
        return (not re.search(r'\{"tool', ans)) and bool(
            re.search(r"请问|需要|请提供|哪一|多少|什么", ans))
    if kind == "tool_chain":
        return ("已完成" in q or "下一步" in q) and (
            "tool" in ans or bool(re.search(r"已经|完成|已查完", ans)))
    return False


def build(kind: str, rng: random.Random) -> str:
    ts = "；".join(rng.sample(TOOLS, rng.randint(2, 4)))
    return (f"为「会用工具的助手」造一条训练样本。类型：{kind}\n\n"
            f"可用工具：{ts}\n\n参考写法（同类样例）：\n{EXAMPLES[kind]}\n\n"
            "要求：只输出**一条新样本**，严格两行「问：」「答：」，不要解释、不要 Markdown。"
            "不要照抄样例里的城市/数字。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    key = get_key()
    rng = random.Random(20261109)

    plan = []
    for kind, share in KINDS:
        plan += [kind] * max(1, int(a.n * share))
    plan = plan[:a.n]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows, skip = [], 0
    for i, kind in enumerate(plan):
        ok = False
        for _ in range(4):
            txt = call(key, build(kind, rng))
            if "答：" not in txt:
                continue
            q, _, ans = txt.partition("答：")
            q = q.replace("问：", "").strip()
            ans = ans.strip().splitlines()[0] if ans.strip() else ""
            if valid(kind, q, ans):
                rows.append({"prompt": f"问：{q}\n答：", "answer": ans, "tag": kind})
                ok = True
                break
        if not ok:
            skip += 1
        if (i + 1) % 25 == 0:
            print("  %d/%d · 产出 %d · 不合格 %d" % (i + 1, len(plan), len(rows), skip),
                  flush=True)
            OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                           encoding="utf-8")
        if a.pilot and len(rows) >= 16:
            break

    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                   encoding="utf-8")
    print("\n产出 %d 条 · 不合格 %d · 输出 %s" % (len(rows), skip, OUT))
    for r in rows[:8]:
        print("-" * 66)
        print("  [%s] %s" % (r["tag"], r["prompt"].replace("\n", " ")[:120]))
        print("   →", r["answer"][:160])


if __name__ == "__main__":
    raise SystemExit(main())
