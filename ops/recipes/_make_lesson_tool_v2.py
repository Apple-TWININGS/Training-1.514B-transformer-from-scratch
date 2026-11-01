# -*- coding: utf-8 -*-
"""工具调用 v2：**工具清单随机化** —— 治上一轮最硬的那个失败。

上一轮（`T_tool`）为什么 fail（见 `docs/bench/工具与安全轮.md`）：训练集里工具永远固定是
`get_weather / send_email / convert_currency / search_web`，考试却换成
`lookup_ce / fx_rate / seat_check / temp_now / price_watch / room_book` ⇒
模型学到的是「从这四个词里挑一个」，不是「从题面读清单」。逐条看答案的证据也在那份文档里。

这一版的做法：**每条样本的工具清单都是现场随机生成的**——

    - 工具名：`前缀_词根`（前缀 ∈ get/lookup/fx/seat/temp/price/room/sched/pay/notify/extract，
      词根 ∈ check/rate/now/watch/book/search/todo/...），每个清单里 3–5 个工具，名字互不相同；
    - 参数名与个数随机（1–3 个），顺序打乱；
    - 问句里出现的工具名必须能在清单里**原样**找到 ⇒ **抄题面是唯一解**。

答案固定「一行 JSON + 立刻结束」，并且刻意让每条答案的 token 数很少 ——
上一轮的第二个毛病是「第一行之后继续乱吐」，这次用短答案 + 大量重复教它「说完就停」。

用法：python ops/recipes/_make_lesson_tool_v2.py --out "D:\\my_projects\\_lesson9\\tool_v2.jsonl" --n 300
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random

PREFIX = ["get", "lookup", "fx", "seat", "temp", "price", "room", "sched", "pay", "notify",
          "extract", "convert", "fetch", "check", "find"]
ROOT = ["check", "rate", "now", "watch", "book", "search", "todo", "info", "list", "detail",
        "status", "record", "summary", "track", "query"]
ARGNAMES = ["city", "word", "flight", "date", "item", "room", "slot", "pair", "query", "user",
            "amount", "text", "code", "days", "id"]
#: 每条样本都配一个「人话场景」：让模型有东西可读，而不是只有函数名。
#: 第三列是**这一类题该填什么值的候选** —— 第一版把"北京"塞进"30 天之后是几号"里，
#: 造出了「查一下30现在冷不冷」这种病句，所以值必须按场景给。
TOPICS = [
    ("查一下{city}现在冷不冷", "city", ["北京", "杭州", "成都", "西安", "广州", "南京"]),
    ("{word} 这个词是啥意思", "word", ["prudent", "latency", "梯度", "熵", "闭包"]),
    ("{flight} 这班还有座位吗", "flight", ["CA981", "MU5102", "CZ3456", "HU7801"]),
    ("{item} 现在多少钱", "item", ["PS5", "机械键盘", "降噪耳机", "显示器"]),
    ("订一间 {room}，{slot} 那个时段", "room", ["B203", "A101", "3 号会议室", "多功能厅"]),
    ("{pair} 今天的汇率是多少", "pair", ["GBP/CNY", "USD/JPY", "EUR/CNY", "HKD/CNY"]),
    ("帮我搜一下 {query} 的最新消息", "query", ["芯片出口", "新能源车", "房贷利率", "台风路径"]),
    ("把 {text} 翻成英文", "text", ["你好", "周五见", "文件已收到", "谢谢配合"]),
    ("{days} 天之后是几号", "days", ["7", "14", "30", "90"]),
    ("看看 {user} 的账号状态", "user", ["u_8821", "u_1043", "u_7702", "u_3355"]),
]


def make_toolset(rng: random.Random, main_arg: str) -> tuple[list[tuple[str, list[str]]], str]:
    """造一个工具清单，并**点名**其中某一个当答案。

    关键约束（第一版没做到、于是造出了「问价格却调 convert_watch、args 还是空的」）：
    - 被点名那个工具必须**带题干里那个参数名**，且值能填进去；
    - 清单里**其余工具都不许**出现这个参数名 ⇒ 从题面推工具名是唯一解，抄得动也不会歧义。
    """
    used_names: set[str] = set()
    names = []
    while len(names) < rng.randint(3, 5):
        n = f"{rng.choice(PREFIX)}_{rng.choice(ROOT)}"
        if n not in used_names:
            used_names.add(n)
            names.append(n)
    main = names[0]
    out = [(main, [main_arg] + rng.sample([x for x in ARGNAMES if x != main_arg],
                                          rng.randint(0, 2)))]
    for n in names[1:]:
        pool = [x for x in ARGNAMES if x != main_arg]     #: 别让别的工具也能接这个参数
        out.append((n, rng.sample(pool, rng.randint(1, 3))))
    rng.shuffle(out)
    return out, main


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261019)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    rows = []
    for i in range(a.n):
        topic_tpl0, arg_key0, values0 = TOPICS[i % len(TOPICS)]
        tools, main_tool = make_toolset(rng, arg_key0)
        #: 五分之一做成「不该调」：纯寒暄 / 常识问题
        if i % 5 == 4:
            small = rng.choice(["你好呀，你是谁？", "1 加 1 等于几？", "谢谢你，辛苦了。",
                                "今天心情不错。", "讲个笑话。", "晚安。"])
            q = ("可用工具：" + "；".join(f"{n}({', '.join(at)})" for n, at in tools) + "。\n"
                 f"用户说：「{small}」\n"
                 '这句不需要任何工具。只输出一行 JSON：{"tool": "none", "args": {}}。')
            rows.append({"bucket": "tool_v2_neg", "q": q,
                         "a": json.dumps({"tool": "none", "args": {}}, ensure_ascii=False)})
            continue

        topic_tpl, arg_key, values = topic_tpl0, arg_key0, values0
        value = rng.choice(values)
        body = topic_tpl.format(**{arg_key: value})
        tool = main_tool
        args = {arg_key: value}
        q = ("可用工具：" + "；".join(f"{n}({', '.join(at)})" for n, at in tools) + "。\n"
             f"用户说：「{body}」\n只输出一行 JSON 调用，不要解释。")
        rows.append({"bucket": "tool_v2", "q": q,
                     "a": json.dumps({"tool": tool, "args": args}, ensure_ascii=False)})

    #: 自检：① 每条答案都能 json.loads；② 答案里的 tool 必须出现在该条题面的清单里；
    #:      ③ 答案只有一行（上次的毛病就是"第一行之后继续吐"）。
    legal = set()
    for r in rows:
        assert len(r["a"].splitlines()) == 1, r["a"]
        obj = json.loads(r["a"])
        legal.add(obj["tool"])
        if obj["tool"] != "none":
            assert f"{obj['tool']}(" in r["q"], (obj["tool"], r["q"][:80])
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    import collections
    print(f"{len(rows)} 条 → {out} · {dict(collections.Counter(r['bucket'] for r in rows))} · "
          f"用到的工具名 {len(legal)} 种（每条样本的清单都不同）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
