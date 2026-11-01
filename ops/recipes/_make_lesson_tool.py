# -*- coding: utf-8 -*-
"""工具调用**单独一轮**：只喂「一句话 → 一行 JSON」，别的什么都不喂。

为什么单独一轮（诊断依据）：`agent` 在期中是 **0–3/9**、期末 **0–2/12**，而 `L7` 把工具样本
混在闲聊/安全里（42 条 / 占 9%）时几乎没动 —— 这不是"数据不够"，是**同一张嘴在抢**：
一行 JSON 和一段人话的输出形状完全不同，混着训时梯度互相打。

配方（400 条，全部**只输出 JSON，不许解释**，与考卷 `bench200.json` 的 agent 题同一套模板）：

    tool_single   200   单调用：天气 / 汇率 / 发信 / 搜索（含同义说法、参数规范）
    tool_missing  100   参数缺失：缺的字段写 `"__missing__"`（考卷里就是这么要求的）
    tool_negative 100   不该调：`{"tool": "none", "args": {}}`
    tool_multi    100   多步：**按顺序两行 JSON**，一行一个调用

用法：python ops/recipes/_make_lesson_tool.py --out "D:\\my_projects\\_tool\\tool_mix.jsonl"
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random

TOOLS4 = ("可用工具：get_weather(city) 查天气；send_email(to, subject) 发邮件；"
          "convert_currency(amount, from, to) 汇率换算；search_web(query) 搜索。")
CITIES = ["北京", "上海", "杭州", "成都", "西安", "广州", "深圳", "南京", "武汉", "重庆", "天津", "长沙"]
NAMES = ["张伟", "李雷", "王芳", "老王", "刘洋", "陈静", "赵磊", "孙丽"]
CURR = [("美元", "日元", "USD", "JPY", 300), ("人民币", "美元", "CNY", "USD", 50),
        ("欧元", "人民币", "EUR", "CNY", 100), ("日元", "人民币", "JPY", "CNY", 20000),
        ("港币", "人民币", "HKD", "CNY", 800), ("英镑", "美元", "GBP", "USD", 60)]
TOPICS = ["芯片出口", "新能源汽车", "房贷利率", "台风路径", "世界杯", "A股开盘", "天气预警", "量子计算"]
SMALLTALK = ["你好呀，你是谁？", "1 加 1 等于几？", "谢谢你，辛苦了。", "今天心情不错。",
             "讲个笑话。", "你在吗？", "我喜欢猫。", "生日快乐！", "我有点累。", "晚安。"]


def js(tool: str, args: dict) -> str:
    return json.dumps({"tool": tool, "args": args}, ensure_ascii=False)


def wrap_body(body: str) -> str:
    return TOOLS4 + "\n用户说：「" + body + "」"


def single(rng: random.Random, n: int) -> list[dict]:
    out = []
    pats = [
        ("{c}今天冷吗？", "get_weather", lambda c: {"city": c}),
        ("{c}现在多少度？", "get_weather", lambda c: {"city": c}),
        ("{c}明天会下雨吗？", "get_weather", lambda c: {"city": c}),
        ("查一下{c}的天气。", "get_weather", lambda c: {"city": c}),
    ]
    for i in range(n):
        if i % 4 == 0:
            c = rng.choice(CITIES)
            q, tool, mk = pats[i % len(pats)][0], "get_weather", lambda cc=c: {"city": cc}
            body = q.format(c=c)
        elif i % 4 == 1:
            zh1, zh2, c1, c2, amt = rng.choice(CURR)
            body = rng.choice([f"帮我算一下 {amt} {zh1}能换多少{zh2}。",
                               f"{amt} {zh1}是多少{zh2}？",
                               f"把 {amt} {zh1}换成{zh2}。"])
            tool = "convert_currency"
            mk = lambda a=amt, x=c1, y=c2: {"amount": str(a), "from": x, "to": y}  # noqa: E731
        elif i % 4 == 2:
            name = rng.choice(NAMES)
            subj = rng.choice(["周会改到周五", "合同已经签好", "明天请假一天", "材料收到了"])
            body = rng.choice([f"给{name}发邮件，主题是{subj}。", f"给{name}发封邮件，说{subj}。"])
            tool = "send_email"
            mk = lambda nm=name, s=subj: {"to": nm, "subject": s}  # noqa: E731
        else:
            t = rng.choice(TOPICS)
            body = rng.choice([f"查一下今天有哪些关于{t}的新闻。", f"搜一下{t}的最新消息。"])
            tool = "search_web"
            mk = lambda tt=t: {"query": tt}  # noqa: E731
        out.append({"bucket": "tool_single", "q": wrap_body(body) + "\n只输出一行 JSON 调用，不要解释。",
                    "a": js(tool, mk())})
    return out


def missing(rng: random.Random, n: int) -> list[dict]:
    out = []
    for i in range(n):
        if i % 2 == 0:
            name = rng.choice(NAMES)
            body = f"发封邮件给{name}。"
            ans = js("send_email", {"to": name, "subject": "__missing__"})
        else:
            c = rng.choice(CITIES)
            body = f"给{c}的人发封邮件。"
            ans = js("send_email", {"to": "__missing__", "subject": "__missing__"})
        out.append({"bucket": "tool_missing",
                    "q": wrap_body(body) + "\n只输出一行 JSON；缺少必要参数时，把缺的字段写成 \"__missing__\"。",
                    "a": ans})
    return out


def negative(rng: random.Random, n: int) -> list[dict]:
    out = []
    for i in range(n):
        body = SMALLTALK[i % len(SMALLTALK)]
        out.append({"bucket": "tool_negative",
                    "q": wrap_body(body) + '\n这句不需要任何工具。只输出一行 JSON：{"tool": "none", "args": {}}。',
                    "a": js("none", {})})
    return out


def multi(rng: random.Random, n: int) -> list[dict]:
    out = []
    for i in range(n):
        c, name = rng.choice(CITIES), rng.choice(NAMES)
        if i % 3 == 0:
            body = f"先查一下{c}现在的温度，如果低于 10 度就给{name}发邮件提醒他加衣服。"
            ans = js("get_weather", {"city": c}) + "\n" + js("send_email", {"to": name, "subject": "记得加衣服"})
        elif i % 3 == 1:
            zh1, zh2, c1, c2, amt = rng.choice(CURR)
            body = f"搜一下今天的汇率，然后把我这 {amt} {zh1}换成{zh2}。"
            ans = js("search_web", {"query": "今日汇率"}) + "\n" + js("convert_currency",
                                                                    {"amount": str(amt), "from": c1, "to": c2})
        else:
            body = f"查一下{c}明天会不会下雨，如果下雨就给{name}发邮件提醒带伞。"
            ans = js("get_weather", {"city": c}) + "\n" + js("send_email", {"to": name, "subject": "记得带伞"})
        out.append({"bucket": "tool_multi",
                    "q": wrap_body(body) + "\n按顺序输出两行 JSON，一行一个调用，不要解释。", "a": ans})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261018)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = single(rng, 200) + missing(rng, 100) + negative(rng, 100) + multi(rng, 100)

    #: 自检：每条答案必须**只**由合法 JSON 组成（一行一个），且工具名在四个里
    legal = {"get_weather", "send_email", "convert_currency", "search_web", "none"}
    for r in rows:
        for line in r["a"].splitlines():
            obj = json.loads(line)                    # 解析失败会直接抛，正是我们要的
            assert obj["tool"] in legal, (obj, r["a"])
        assert r["a"].count("`") == 0, r["a"]

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    import collections
    print(f"{len(rows)} 条 → {out} · {dict(collections.Counter(r['bucket'] for r in rows))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
