#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""合成「生活/地域知识问答」：北京小吃 · 清华 · 地理 · 城市（600 条）。

为什么必须合成
--------------
2026-10-31 把全部 SFT 文件按关键词扫了一遍，结论很干脆：**这类"事实型"问答我们一条都没有**。
现有的命中全是两种情况：
    · 烤鸭/毛肚作为**故事里的道具**出现（续写类，已剔出 SFT）；
    · 「老姚是谁」「夜神月是谁」这种**人设身份问答**。
「豆汁是什么味道」「清华有几个门」「为什么西安是温带季风气候」这种知识点，一条都没有。

所以按 tech_debug 的路子合成：教师模型一次 6 条 JSON，8 线程，产出后做格式与去重校验。
`deepseek-chat`（不用 flash：flash 会把预算烧在 reasoning 上，JSON 经常空）。

产物
----
    docs/sft/buckets/sft_life_kb_gen.jsonl   {"prompt": "问：…\\n答：", "answer": "…"}
    docs/sft/buckets/_life_kb_gen.md         统计 + 抽样
"""
from __future__ import annotations
import os

import argparse
import json
import pathlib
import threading
import time
import urllib.request

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
OUT = pathlib.Path("docs/sft/buckets/sft_life_kb_gen.jsonl")
REPORT = pathlib.Path("docs/sft/buckets/_life_kb_gen.md")

TOPICS = [
    ("北京小吃与吃食", 200, "豆汁、焦圈、卤煮、炒肝、爆肚、驴打滚、豌豆黄、糖葫芦、炸酱面、"
                            "涮肉、麻豆腐、麻酱烧饼、门钉肉饼、老字号（护国寺/锦芳/姚记/四季民福）"),
    ("北京城市与胡同", 100, "城墙与城门、胡同格局、四合院、地铁线路、中轴线、长城/颐和园/"
                            "天坛、南锣鼓巷、什刹海、望京/回龙观/天通苑"),
    ("清华大学", 150, "校门（二校门/西门）、大礼堂、图书馆、紫荆公寓、清华园、院系与学科、"
                     "姚班/智班、校训与传统、食堂（清芬/紫荆/桃李）、周边五道口/中关村"),
    ("中国地理常识", 80, "气候类型、季风、地形三级阶梯、主要河流与山脉、省区与简称、"
                        "南北分界、时区、土地利用"),
    ("世界地理常识", 40, "大洲与大洋、气候带、著名山脉/河流/海峡、时区与日期变更线、"
                        "主要国家的首都与地形特征"),
    ("城市常识", 30, "一线与新一线、城市群、地铁与通勤、人口与产业、城市职能分类、"
                    "城市化与城中村"),
    #: 2026-10-31 用户补：「北京交通 还有很多吧」——交通单列，而且要具体到线路/规则
    ("北京交通", 200, "地铁线路（1/2/4/10/13/机场线等）与换乘、早晚高峰、公交与快速公交、"
                     "共享单车、网约车/出租车、一卡通与亿通行、机动车摇号与尾号限行、"
                     "外地车进京证、北京站/北京西站/北京南站/大兴机场/首都机场、"
                     "二环三环四环五环与环路常识、京牌与新能源指标、通勤半径与租房选择"),
    #: 2026-10-31 用户再补：世界地名/景点/国际航班、英语单词、多语言会话、北京高校
    ("世界地理与地名", 200, "伦敦/巴黎/纽约/波士顿/东京/首尔/新加坡/旧金山/温哥华/悉尼 等城市特征；"
                          "大英博物馆/自由女神/埃菲尔铁塔/东京塔/金门大桥 等地标；"
                          "时区与飞行时间、签证与出入境常识、国际航班与转机、"
                          "行李规定、直飞与中转的差别"),
    ("英语单词翻译", 150, "常见中英词对照：具体名词、动词、形容词、抽象词；"
                       "给中文问英文、给英文问中文；带常见搭配和一句话例句"),
    ("多语言常用会话", 150, "高频短语（你好/谢谢/再见/对不起/请/多少钱/洗手间在哪里/"
                          "我不懂/请慢一点/几点/好吃/帮忙）的中文→英文/日文/法文对照，"
                          "日文给罗马音、法文给读音提示"),
    ("北京高校简介", 100, "清华/北大/人大/北航/北理工/北师大/北邮/中央财经/对外经贸/"
                       "国科大/北工大/首师大/北外/中国政法 的建校背景、优势学科、校训、校区位置"),
]

SYS = ("你是中文常识问答的作者。只输出 JSON 数组，不要解释、不要 markdown 代码块。"
       "每条对象字段：q（一个具体、可回答的中文问题，20–60 字，不要空泛）、"
       "a（答案，40–200 字，具体、准确、口语化，不要分点、不要英文）。"
       "问题要像普通用户随口问的，答案要能直接念出来。")

_lock = threading.Lock()


def say(m: str) -> None:
    with _lock:
        print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def call(messages: list[dict], retries: int = 3) -> str:
    body = json.dumps({"model": MODEL, "messages": messages, "temperature": 1.0,
                       "max_tokens": 4000}).encode()
    for i in range(retries):
        try:
            req = urllib.request.Request(URL, data=body, headers={
                "Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read())
            return d["choices"][0]["message"].get("content") or ""
        except Exception:  # noqa: BLE001
            if i == retries - 1:
                raise
            time.sleep(2 * (i + 1))
    return ""


def worker(idx: int, batch: int, topic: str, detail: str, out: pathlib.Path) -> int:
    user = (f"领域：{topic}。可覆盖：{detail}。\n"
            f"写 {batch} 条**互不重复**的具体问答，覆盖不同地点/吃食/知识点，不要空泛口号。")
    try:
        txt = call([{"role": "system", "content": SYS}, {"role": "user", "content": user}])
    except Exception as e:  # noqa: BLE001
        say(f"batch {idx} 失败 {type(e).__name__}")
        return 0
    fence = "`" * 3
    if fence in txt:
        parts = txt.split(fence)
        if len(parts) >= 3:
            txt = parts[1]
        if txt.lstrip().lower().startswith("json"):
            txt = txt.lstrip()[4:]
    i, j = txt.find("["), txt.rfind("]")
    if i < 0 or j <= i:
        return 0
    try:
        arr = json.loads(txt[i:j + 1])
    except json.JSONDecodeError:
        return 0
    n = 0
    with _lock, open(out, "a", encoding="utf-8") as f:
        for it in arr:
            q = str(it.get("q") or "").strip()
            a = str(it.get("a") or "").strip()
            if len(q) < 8 or len(a) < 30 or len(a) > 400:
                continue
            #: ⚠️ 原来写的是「答案里只要出现英文字母就丢」，结果**英语单词翻译**和
            #: **多语言常用会话**两个主题跑出来是 0 条（2026-10-31 02:21 实测）。
            #: 改成比例判断：只有几乎全是英文字母的答案才丢。
            ascii_letters = sum(1 for ch in a if ch.isascii() and ch.isalpha())
            if ascii_letters / max(len(a), 1) > 0.75:
                continue
            f.write(json.dumps({"prompt": "问：" + q + "\n答：", "answer": a,
                                "tag": "life_kb_gen", "source": topic},
                               ensure_ascii=False) + "\n")
            n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-call", type=int, default=6)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default="", help="只生成某个主题（名字前缀匹配）")
    ap.add_argument("--topic-want", type=int, default=0, help="该主题要多少条")
    args = ap.parse_args()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    have = sum(1 for _ in open(OUT, encoding="utf-8")) if OUT.is_file() else 0
    topics = TOPICS
    if args.only:
        topics = [t for t in TOPICS if t[0].startswith(args.only)]
        if args.topic_want:
            topics = [(t[0], args.topic_want, t[2]) for t in topics]
    total = sum(t[1] for t in topics)
    say(f"已有 {have}，目标 {total}")
    plan = []
    for topic, want, detail in topics:
        n_call = max(1, round(want / args.per_call))
        for _ in range(n_call):
            plan.append((topic, detail))

    import concurrent.futures as cf

    added = 0
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(worker, i, args.per_call, t, d, OUT) for i, (t, d) in enumerate(plan)]
        for k, f in enumerate(cf.as_completed(futs), 1):
            added += f.result() or 0
            if k % 10 == 0:
                say(f"批次 {k}/{len(plan)} · 新增 {added}")
    n = sum(1 for _ in open(OUT, encoding="utf-8"))
    say(f"完成：新增 {added}，文件共 {n} 条 → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
