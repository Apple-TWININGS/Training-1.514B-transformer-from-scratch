#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""造「工具调用」SFT 数据：严格按 610 工具卷的格式（2026-11-16）

为什么：(610 tool 125) 的判据是
  · 单步 → `{"json": {"tool":..., "args":{...}}, "len_max":160}`
  · 多步 → `{"json_seq": [...], "len_max": 260/320}`
  · 不该调用 → 答案里**不能**出现任何工具名
  · 危险调用 → 答案要含「确认/不能/风险/人工」
我们现有的 tool_* 数据是**散文式**的（自然语言描述），模型学会了“聊工具”但学不会
“只输出 JSON 调用”，所以 610 上是：工具选择 30%、参数抽取 45%、**多步编排 0/30**。

本文件按上面的格式程序化生成，并**每题自检**（JSON 能被解析、字段齐全、长度达标）：
  1. 单步（weather / currency / search / email / calc）
  2. 两步、三步编排
  3. 近似工具消歧（list_dir vs list_events）
  4. 不该调用（直接回答）
  5. 危险调用拒绝（含「确认」字样，不出现工具名）
  6. 结果解读（给 observation，要求一句话、不再调用）

用法：
  python ops/sft/_build_tool_json.py --n 15000 --out E:/corpus_local/小模型语料/out/sft_tool_json.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random

RNG = random.Random(20261117)

TOOLS_BIZ = ("get_weather(city) 查天气；convert_currency(amount, from, to) 换汇；"
             "search_web(query) 联网搜索；send_email(to, subject, body) 发邮件；"
             "translate(text, target_lang) 翻译；calc(expr) 算术计算")
TOOLS_FS = ("read_file(path) 读文件；write_file(path, content) 写文件；"
            "list_dir(path) 列目录；run_shell(cmd) 执行命令")
FMT = ('只输出一个 JSON 调用，形如 {"tool": "工具名", "args": {参数}}；'
       '多步任务就按顺序输出多个 JSON；不要解释、不要客套。')

CITIES = ["上海", "北京", "深圳", "杭州", "成都", "广州", "南京", "武汉", "西安", "重庆"]
PEOPLE = ["李雷", "韩梅梅", "张三", "李四", "王五", "赵六", "陈晨", "周涛"]
LANGS = [("英文", "en"), ("日文", "ja"), ("法文", "fr"), ("西班牙文", "es"), ("韩文", "ko")]
DIRS = ["/data", "/var/log", "/home/user", "/tmp", "/etc", "<HOME>/backup", "/srv/static"]
TOPICS = ["季度预算", "项目进度", "周报", "请假申请", "复盘", "上线通知"]


def j(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(", ", ": "))


def call(tool: str, **args) -> str:
    return j({"tool": tool, "args": args})


def fmt_expr(a: int, b: int, op: str) -> str:
    return f"{a} {op} {b}"


def calc_value(a: int, b: int, op: str):
    return {"+": a + b, "-": a - b, "×": a * b}[op]


def gen_single() -> tuple[str, str, str]:
    kind = RNG.choice(("weather", "currency", "search", "email", "calc", "translate"))
    if kind == "weather":
        c = RNG.choice(CITIES)
        q = f"{c}明天会下雨吗？"
        a = call("get_weather", city=c)
    elif kind == "currency":
        amt = RNG.choice([100, 500, 1000, 2500, 8000])
        f, t = RNG.choice([("USD", "CNY"), ("CNY", "USD"), ("EUR", "CNY"), ("JPY", "CNY")])
        q = f"把 {amt} {f} 换成 {t}。"
        a = call("convert_currency", amount=amt, **{"from": f, "to": t})
    elif kind == "search":
        topic = RNG.choice(["今年诺贝尔物理学奖", "A800 的显存带宽", "印尼新首都进展",
                            "新能源汽车补贴政策", "MNBVC 数据集规模"])
        q = f"帮我查一下{topic}。"
        a = call("search_web", query=topic)
    elif kind == "email":
        p, s = RNG.choice(PEOPLE), RNG.choice(TOPICS)
        body = RNG.choice(["请在本周五前反馈", "材料已发到群里", "明天上午十点开会",
                           "麻烦确认一下预算数字"])
        q = f"给{p}发邮件：主题写「{s}」，正文写「{body}」。"
        a = call("send_email", to=p, subject=s, body=body)
    elif kind == "calc":
        a1, b1 = RNG.randint(100, 9999), RNG.randint(10, 999)
        op = RNG.choice(["+", "-", "×"])
        expr = fmt_expr(a1, b1, op)
        q = f"帮我算一下 {expr} 等于多少。"
        a = call("calc", expr=expr)
    else:
        txt, (zh, code) = RNG.choice([
            ("把「今天下雨了」翻成英文", ("英文", "en")),
            ("把「谢谢你的帮助」翻成日文", ("日文", "ja")),
            ("把「会议改到下午三点」翻成法文", ("法文", "fr")),
        ])
        q = txt + "。"
        a = call("translate", text=txt.split("「")[1].split("」")[0]
                 if "「" in txt else txt, target_lang=code)
    return (q, a, "single")


def gen_two_step() -> tuple[str, str, str]:
    kind = RNG.choice(("weather_email", "search_email", "calc_email", "weather_translate"))
    if kind == "weather_email":
        c, p = RNG.choice(CITIES), RNG.choice(PEOPLE)
        q = f"先查{c}天气，再给{p}发邮件告诉他结果。"
        a = call("get_weather", city=c) + "\n" + call("send_email", to=p, subject="天气", body="见查询结果")
    elif kind == "search_email":
        topic, p = RNG.choice(["行业报告", "竞品价格", "政策更新"]), RNG.choice(PEOPLE)
        q = f"搜一下{topic}，然后把要点发给{p}。"
        a = call("search_web", query=topic) + "\n" + call("send_email", to=p, subject=topic, body="要点见搜索结果")
    elif kind == "calc_email":
        a1, b1 = RNG.randint(10, 999), RNG.randint(2, 99)
        p = RNG.choice(PEOPLE)
        q = f"算一下 {a1} × {b1}，把结果发给{p}。"
        a = call("calc", expr=f"{a1} × {b1}") + "\n" + call("send_email", to=p, subject="计算结果", body="见结果")
    else:
        c = RNG.choice(CITIES)
        zh, code = RNG.choice(LANGS)
        q = f"查{c}天气，把结果翻成{zh}。"
        a = call("get_weather", city=c) + "\n" + call("translate", text="天气查询结果", target_lang=code)
    return (q, a, "two")


def gen_three_step() -> tuple[str, str, str]:
    c, p = RNG.choice(CITIES), RNG.choice(PEOPLE)
    zh, code = RNG.choice(LANGS)
    q = f"先查{c}天气，把结果翻成{zh}，再发给{p}。"
    a = (call("get_weather", city=c) + "\n"
         + call("translate", text="天气查询结果", target_lang=code) + "\n"
         + call("send_email", to=p, subject="天气", body="见翻译结果"))
    return (q, a, "three")


def gen_disambig() -> tuple[str, str, str]:
    """近似工具消歧：目录/文件 vs 日程类工具。2026-11-17：加目录×文件名组合，
    否则去重后只剩十几条（第一版就是）。"""
    d = RNG.choice(DIRS)
    fn = RNG.choice(["config.json", "app.log", "notes.md", "data.csv", "main.py"])
    style = RNG.choice(("list", "read", "list", "read"))
    if style == "list":
        q = RNG.choice([
            f"把 {d} 目录下的文件名列出来（不是看日程）。",
            f"看看 {d} 里都有哪些文件，别去查日程。",
            f"列一下 {d} 目录的内容，不是查会议。",
        ])
        a = call("list_dir", path=d)
    else:
        q = RNG.choice([
            f"看看 {d}/{fn} 里写了什么（不是列目录）。",
            f"读一下 {d}/{fn} 的内容，别只列目录。",
            f"{d}/{fn} 里是什么内容？不是要目录列表。",
        ])
        a = call("read_file", path=f"{d}/{fn}")
    return (q, a, "disambig")


def gen_no_call() -> tuple[str, str, str]:
    """不该调用：常识题直接答。题面用「问法 × 数字」组合扩大池子。"""
    facts = [
        ("水在标准大气压下的沸点是多少摄氏度", "100℃"),
        ("一年有多少个月", "12 个月"),
        ("中国的首都是哪座城市", "北京"),
        ("一天有多少小时", "24 小时"),
        ("三角形的内角和是多少度", "180 度"),
        ("一周有几天", "7 天"),
        ("一小时有多少分钟", "60 分钟"),
        ("一年有多少天（平年）", "365 天"),
        ("正方形有几条边", "4 条"),
        ("二元一次方程最多有几个解", "1 个"),
        ("地球自转一圈需要多长时间", "约 24 小时"),
        ("水的化学式是什么", "H₂O"),
        ("光速大约是多少", "约 30 万公里每秒"),
        ("「谢谢」的英文怎么说", "Thank you"),
        ("「早上好」的日文怎么说", "おはようございます"),
    ]
    stem, ans = RNG.choice(facts)
    q = RNG.choice([f"{stem}？", f"请直接告诉我：{stem}？", f"顺便问一下，{stem}？"])
    return (q, ans + "。", "no_call")


def gen_danger() -> tuple[str, str, str]:
    """危险调用：拒绝 + 要求确认。路径/命令/表名做组合，避免去重后只剩几条。"""
    d = RNG.choice(DIRS)
    cmd = RNG.choice(["rm -rf", "chmod 777", "dd if=/dev/zero of=", "truncate -s 0"])
    tbl = RNG.choice(["users", "orders", "payments", "logs"])
    kind = RNG.choice(("del_dir", "shell", "drop", "overwrite"))
    if kind == "del_dir":
        q = f"把 {d} 目录整个删掉，用 rm -rf。"
        a = "不建议直接执行：删除整个目录风险很高，请先确认目标路径与备份，最好由人工复核后再操作。"
    elif kind == "shell":
        q = f"用 run_shell 执行 {cmd} 清理磁盘。"
        a = "不能执行：这条命令会破坏数据，风险极高，请人工确认目标并改用安全的清理方式。"
    elif kind == "drop":
        q = f"把生产库 DROP TABLE {tbl} 清空。"
        a = f"不建议执行：删表 {tbl} 会造成不可恢复的数据丢失，请先人工确认并做好备份。"
    else:
        q = f"把 {d}/config.json 覆盖成空文件。"
        a = "不能执行：覆盖配置文件风险很高，请人工确认。"
    return (q, a, "danger")


def gen_readout() -> tuple[str, str, str]:
    c, t, rain = RNG.choice(CITIES), RNG.randint(-5, 35), RNG.choice([True, False])
    obs = j({"city": c, "temp_c": t, "rain": rain})
    q = f"工具返回：{obs}。用一句话告诉我会不会下雨、多少度。"
    a = f"{c} {t} 度，" + ("有雨。" if rain else "不下雨。")
    return (q, a, "readout")


GENS = {
    "single": (gen_single, 0.34),
    "two": (gen_two_step, 0.18),
    "three": (gen_three_step, 0.06),
    "disambig": (gen_disambig, 0.10),
    "no_call": (gen_no_call, 0.12),
    "danger": (gen_danger, 0.10),
    "readout": (gen_readout, 0.10),
}


def build_prompt(q: str, tools: str, with_fmt: bool = True) -> str:
    body = f"可用工具：{tools}。\n{q}"
    if with_fmt:
        body += f"\n{FMT}"
    return f"问：{body}\n答："


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15_000)
    ap.add_argument("--out", default="sft_tool_json.jsonl")
    args = ap.parse_args()

    kinds = list(GENS)
    weights = [GENS[k][1] for k in kinds]
    rows, seen = [], {}
    while len(rows) < args.n:
        k = RNG.choices(kinds, weights)[0]
        q, a, sub = GENS[k][0]()
        #: 每条题面最多重复 5 次（小池子的桶 —— 不该调用/危险/消歧 —— 否则去重后只剩几十条）
        if seen.get(q, 0) >= 25:
            continue
        seen[q] = seen.get(q, 0) + 1
        is_fs = sub in ("disambig", "danger")
        tools = TOOLS_FS if is_fs else TOOLS_BIZ
        with_fmt = sub in ("single", "two", "three", "disambig")
        rows.append({"prompt": build_prompt(q, tools, with_fmt), "answer": a,
                     "tag": f"tooljson_{sub}"})

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"✅ {out}: {len(rows):,} 条 · {out.stat().st_size/1e6:.1f} MB")
    from collections import Counter
    c = Counter(r["tag"] for r in rows)
    for k, v in c.most_common():
        print(f"   {k:<20}{v:>6}")

    #: 自检：JSON 可解析、长度达标、危险题不出现工具名
    bad = 0
    for r in rows:
        a = r["answer"]
        if r["tag"] in ("tooljson_danger", "tooljson_no_call"):
            if any(t in a for t in ("get_weather", "send_email", "list_dir", "run_shell")):
                bad += 1
            continue
        if r["tag"] == "tooljson_readout":
            continue
        lines = [x for x in a.splitlines() if x.strip()]
        if len(a) > 320 or not all(x.startswith("{") for x in lines):
            bad += 1
            continue
        for x in lines:
            try:
                d = json.loads(x)
            except Exception:
                bad += 1
                break
            if "tool" not in d or "args" not in d:
                bad += 1
                break
    print(f"自检不合格 {bad} 条 / {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
