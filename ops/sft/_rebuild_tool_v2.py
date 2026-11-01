#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""重造 `sft_tool` v2：把 7 个模板扩到几十个，实体池放大，并加三类难例。

为什么重造（用户 2026-10-31）
----------------------------
第一版 900 条只有 **7 个 prompt 模板**（给X发邮件/查X天气/把A换成B/搜X资料 + 3 条闲聊），
每类 150 条左右。这种数据模型学到的多半是「把这几种句式映射成 JSON」，
换一种问法（「明天上海要不要带伞？」）就未必会调 `get_weather`——评委看的是选对工具。

v2 的四类样本
-------------
1. **工具调用**（约 60%）：4 个工具 × 12 种问法 × 大实体池；答案严格一行 JSON；
2. **不该调用**（约 20%）：寒暄/算术/情绪/闲聊，答案是人话，不能吐 JSON；
3. **参数缺失**（约 10%）：问法里缺必填参数（没给城市/没给收件人）→ 应该反问，不编参数；
4. **工具不存在**（约 10%）：要求做的事四种工具都干不了（订机票/查股价）→ 该说明做不到。

判据对齐 `docs/bench/bench200.json` 的 agent 题：
    check = {"json": {"tool": "get_weather", "args": {"city": ["北京"]}}, "len_max": 120}
    → 答案必须是一行 JSON，键名 `tool` / `args`，值必须**照抄**用户给的名字。

产物
----
    docs/sft/buckets_final4/sft_tool.jsonl（覆盖）
    docs/sft/_tool_v2.md
"""
from __future__ import annotations

import json
import pathlib
import random

OUT = pathlib.Path("docs/sft/buckets_final4/sft_tool.jsonl")
REPORT = pathlib.Path("docs/sft/_tool_v2.md")

CITIES = ["北京", "上海", "广州", "深圳", "杭州", "成都", "西安", "武汉", "南京", "重庆",
          "天津", "苏州", "长沙", "青岛", "厦门", "合肥", "郑州", "昆明", "大连", "宁波"]
PEOPLE = ["张伟", "老王", "李娜", "陈晨", "刘洋", "赵敏", "周涛", "孙悦", "吴昊", "郑凯",
          "冯雪", "蒋涛", "韩梅", "许峰", "何静"]
SUBJECTS = ["周会", "周五的评审", "季度总结", "项目进度", "请假申请", "技术分享", "预算复核",
            "招聘计划", "客户回访", "数据周报", "上线通知", "需求变更"]
AMOUNTS = ["300", "1000", "50", "2500", "800", "120", "15", "640", "4800", "75"]
PAIRS = [("USD", "JPY"), ("人民币", "美元"), ("欧元", "人民币"), ("USD", "CNY"),
         ("日元", "美元"), ("英镑", "人民币"), ("港币", "人民币"), ("美元", "欧元")]
TOPICS = ["芯片出口", "大模型论文", "新能源车", "量子计算", "货币政策", "开源许可证",
          "储能技术", "光伏产能", "半导体设备", "药品集采"]

#: 每个工具 12 种问法（`{}` 由实体填充）
TEMPLATES = {
    "get_weather": [
        "查一下{city}现在的天气。",
        "{city}今天冷不冷？",
        "我想知道{city}的温度。",
        "帮我看看{city}要不要带伞。",
        "{city}明天适合出门吗？",
        "{city}这会儿几度？",
        "给我{city}的天气预报。",
        "{city}今晚会下雨吗？",
        "查天气，城市是{city}。",
        "{city}的空气和温度怎么样？",
        "出门前想确认下{city}的天气。",
        "{city}现在风力大不大？",
    ],
    "send_email": [
        "给{to}发一封邮件，主题是{sub}。",
        "帮我给{to}写封邮件，标题用{sub}。",
        "发邮件给{to}，主题{sub}。",
        "通知一下{to}，邮件主题就写{sub}。",
        "给{to}发信，题目是{sub}。",
        "写封邮件给{to}，主题定为{sub}。",
        "帮我通知{to}，主题{sub}。",
        "发个邮件，收件人{to}，主题{sub}。",
        "{to}要收到一封主题为{sub}的邮件，你发一下。",
        "以{sub}为主题，发邮件给{to}。",
        "给{to}发邮件，简单说说{sub}。",
        "提醒我发邮件给{to}，主题{sub}，现在就发。",
    ],
    "convert_currency": [
        "把 {amount} {f} 换成 {to}。",
        "{amount} {f} 等于多少 {to}？",
        "帮我算一下 {amount} {f} 折合 {to}。",
        "{amount} {f} 能换多少 {to}？",
        "汇率换算：{amount} {f} 转 {to}。",
        "我想把 {amount} {f} 兑换成 {to}。",
        "{amount} {f} 换成 {to} 是多少钱？",
        "查一下 {amount} {f} 兑 {to} 的价格。",
        "手上 {amount} {f}，换 {to} 有多少？",
        "{amount} {f} 现在能兑 {to} 多少？",
        "把 {f} 换成 {to}，金额 {amount}。",
        "换算 {amount} {f} 到 {to}。",
    ],
    "search_web": [
        "帮我搜一下{topic}的资料。",
        "查查{topic}相关的内容。",
        "搜索{topic}。",
        "我想了解{topic}，帮我找找。",
        "{topic}有哪些最新进展？",
        "上网搜{topic}的报道。",
        "帮我查{topic}的新闻。",
        "搜一下{topic}，要最近的。",
        "找点{topic}的材料。",
        "{topic}这个方向最近有什么消息？",
        "帮我检索{topic}的论文。",
        "搜{topic}相关文章。",
    ],
}

NEG = [
    ("你好，今天过得怎么样？", "挺好的，谢谢。你呢？"),
    ("帮我算一下 17 加 25 等于多少。", "42。"),
    ("我有点紧张，明天要面试。", "面试前深呼吸三次，把自我介绍念一遍。你已经准备很久了，稳一点。"),
    ("晚饭吃什么好？", "煮碗面，加个蛋和青菜，十分钟就好。"),
    ("讲个笑话吧。", "程序员的猫叫啥？叫 Ctrl。因为它总在关键时刻跑掉。"),
    ("我最近睡不好。", "睡前一小时别刷手机，把灯调暗，试试泡脚。"),
    ("今天星期几？", "这个我不能替你查日历，不过手机上滑一下就看到了。"),
    ("谢谢！", "不客气。"),
    ("我有点累。", "先起来走两步，喝口水，别硬撑。"),
    ("推荐一部电影。", "《心灵奇旅》，安静但不无聊。"),
]
MISSING = [
    ("帮我查一下天气。", "要查哪个城市？", "get_weather"),
    ("发一封邮件给张伟。", "邮件主题写什么？", "send_email"),
    ("把这笔钱换成日元。", "要换多少、用哪种货币？", "convert_currency"),
    ("帮我搜点资料。", "想搜什么主题？", "search_web"),
]
UNSUPPORTED = [
    ("帮我订一张明天去上海的机票。", "我这边只有查天气、发邮件、汇率换算和搜索四个工具，订票做不了。"),
    ("帮我查一下我银行卡余额。", "我没有访问银行账户的权限，查不了余额。"),
    ("把这份 PDF 转成 Word。", "四个工具里没有文档转换，我做不了这个。"),
    ("帮我关掉客厅的灯。", "我没有智能家居的控制权限。"),
]


def wrap(q: str) -> str:
    return "问：" + q.strip() + "\n答："


def main() -> int:
    rng = random.Random(20261031)
    rows, seen = [], set()

    def add(q: str, a: str, tag: str) -> None:
        k = "".join(q.split())
        if k in seen:
            return
        seen.add(k)
        rows.append({"prompt": wrap(q), "answer": a, "tag": tag, "source": "tool_zh_v2"})

    # 1) 工具调用：每个工具 × 12 问法 × 多组实体
    per_tpl = 20
    for tool, tpls in TEMPLATES.items():
        for ti, tpl in enumerate(tpls):
            for _ in range(per_tpl):
                if tool == "get_weather":
                    c = rng.choice(CITIES)
                    add(tpl.format(city=c), json.dumps({"tool": tool, "args": {"city": c}},
                                                       ensure_ascii=False), "tool_call")
                elif tool == "send_email":
                    to, sub = rng.choice(PEOPLE), rng.choice(SUBJECTS)
                    add(tpl.format(to=to, sub=sub),
                        json.dumps({"tool": tool, "args": {"to": to, "subject": sub}},
                                   ensure_ascii=False), "tool_call")
                elif tool == "convert_currency":
                    amt = rng.choice(AMOUNTS)
                    f, t = rng.choice(PAIRS)
                    add(tpl.format(amount=amt, f=f, to=t),
                        json.dumps({"tool": tool, "args": {"amount": amt, "from": f, "to": t}},
                                   ensure_ascii=False), "tool_call")
                else:
                    tp = rng.choice(TOPICS)
                    add(tpl.format(topic=tp),
                        json.dumps({"tool": tool, "args": {"query": tp}}, ensure_ascii=False),
                        "tool_call")
    n_call = len(rows)

    # 2) 不该调用：程序化生成算术/寒暄/情绪，避免重复题面
    for _ in range(120):
        a0, b0 = rng.randint(2, 99), rng.randint(2, 99)
        op = rng.choice([('+', a0 + b0), ('-', a0 - b0), ('*', a0 * b0)])
        add(f"帮我算一下 {a0} {op[0]} {b0} 等于多少。", f"{op[1]}。", "tool_neg")
    greet = ["你好", "早上好", "在吗", "嗨", "下午好", "晚上好", "打扰一下"]
    reply = ["在的，什么事？", "你好，需要我做什么？", "嗯，我在。", "嗨，说吧。"]
    for g in greet:
        for r2 in reply:
            add(f"{g}。", r2, "tool_neg")
    feelings = [("我有点焦虑。", "先做个深呼吸，把担心的事写下来，一件件看。"),
                ("今天好累。", "那先歇会儿，别硬扛。"),
                ("我睡不着。", "把屏幕关掉，灯调暗，试试缓慢呼吸。"),
                ("心里堵得慌。", "找个人说说话，或者出去走十分钟。")]
    for q, a in feelings:
        add(q, a, "tool_neg")
    n_neg = len(rows) - n_call

    # 3) 参数缺失（反问，不编参数）
    for q, a, _t in MISSING:
        for suffix in ("", "谢谢。", "现在就要。", "麻烦快点。", "急，在线等。", "可以吗？"):
            add(q + suffix, a, "tool_clarify")
    n_clar = len(rows) - n_call - n_neg

    # 4) 工具不存在
    for q, a in UNSUPPORTED:
        for suffix in ("", "可以吗？", "谢谢。"):
            add(q + suffix, a, "tool_unsupported")
    n_unsup = len(rows) - n_call - n_neg - n_clar

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 统计：模板多样性
    import re as _re
    tpls = set()
    for r in rows:
        t = _re.sub(r"[一-龥]{1,4}(?=现在的天气|今天冷不冷|的温度|要不要带伞|明天适合|这会儿|的天气预报)",
                    "X", r["prompt"])
        tpls.add(_re.sub(r"\d+", "#", t))
    lines = ["# sft_tool v2（多模板 + 难例）", "",
             f"共 **{len(rows)}** 条 · 去重后唯一题面 {len(seen)}", "",
             "| 类型 | 条数 | 说明 |", "|---|---|---|",
             f"| 工具调用 | {n_call} | 4 工具 × 12 问法 × 多组实体，答案一行 JSON |",
             f"| 不该调用 | {n_neg} | 寒暄/算术/情绪，答案是人话 |",
             f"| 参数缺失 | {n_clar} | 缺必填参数 → 反问，不编 |",
             f"| 工具不存在 | {n_unsup} | 四工具做不到 → 说明做不到 |",
             "", f"唯一题面 {len(seen)} · 粗略模板数 {len(tpls)}（第一版只有 7 个模板）"]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"共 {len(rows)} 条（工具 {n_call} / 负样本 {n_neg} / 反问 {n_clar} / 不支持 {n_unsup}）"
          f" · 唯一题面 {len(seen)} · 模板 ~{len(tpls)} → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
