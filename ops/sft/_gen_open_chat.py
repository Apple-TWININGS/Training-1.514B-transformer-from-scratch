# -*- coding: utf-8 -*-
"""开放对话数据生成（2026-11-21）：目标 4,000 条，用于 SFT（不进预训练）

主题全部避开公司/业务，走生活、情绪、兴趣、常识、幽默、建议。
输出：<HOME>/open_chat.jsonl  字段 {prompt, answer, tag:"open_chat", topic, style}
"""
from __future__ import annotations

import concurrent.futures as cf
import itertools
import json
import os
import random
import time
import urllib.request

KEY = os.environ["API_KEY"]
BASE = os.environ.get("API_BASE", "https://api.deepseek.com/v1")
MODEL = os.environ.get("API_MODEL", "deepseek-chat")
OUT = "<HOME>/open_chat.jsonl"
TARGET = int(os.environ.get("TARGET", "4000"))

TOPICS = [
    "睡不好", "拖延", "焦虑", "朋友吵架", "失恋", "搬家", "养猫", "养狗", "做饭", "健身",
    "跑步", "早起", "通勤", "租房", "攒钱", "换工作", "面试紧张", "学英语", "学编程", "读书",
    "看电影", "听音乐", "旅行", "下雨天", "失眠", "孤独", "被误解", "父母催婚", "同辈压力", "自我怀疑",
    "选择困难", "手机成瘾", "熬夜", "减肥", "长痘", "感冒", "颈椎疼", "眼睛累", "emo", "无聊",
    "开心的事", "小确幸", "仪式感", "断舍离", "养花", "拍照", "打游戏", "追剧", "吃夜宵", "逛超市",
]
STYLES = [
    ("温暖", "语气温和、先共情再给一两条具体可做的建议，不要大道理"),
    ("干脆", "直接给结论和可执行步骤，不寒暄"),
    ("幽默", "轻松一点，可以带一点自嘲，但不油腻"),
    ("理性", "先分析原因，再给方法，条理清楚"),
]


def build_prompt(topic: str, style: str, desc: str, seed: int) -> str:
    return (f"生成一条中文问答对话数据，用于训练聊天助手。\n"
            f"用户话题：{topic}\n"
            f"回答风格：{style}——{desc}\n"
            f"要求：①用户问句要像真人随口问的，1 句，20-40 字；②回答 3-6 句、120-260 字；"
            f"③口语化、具体、不喊口号、不列干条；④不要提到 AI、模型、训练；⑤变化问法（第 {seed} 种说法，别和常见问法重复）。\n"
            f"严格输出 JSON：{{\"q\": \"...\", \"a\": \"...\"}}")


def call(job):
    topic, style, desc, seed = job
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": build_prompt(topic, style, desc, seed)}],
        "max_tokens": 700, "temperature": 1.0,
        "response_format": {"type": "json_object"},
    }).encode()
    for i in range(3):
        try:
            req = urllib.request.Request(BASE + "/chat/completions", data=body,
                                         headers={"Authorization": f"Bearer {KEY}",
                                                  "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read())
            obj = json.loads(d["choices"][0]["message"]["content"])
            q, a = str(obj.get("q") or "").strip(), str(obj.get("a") or "").strip()
            if 10 <= len(q) <= 80 and 80 <= len(a) <= 400:
                return {"prompt": f"问：{q}\n答：", "answer": a,
                        "tag": "open_chat", "topic": topic, "style": style}
            return None
        except Exception:
            if i == 2:
                return None
            time.sleep(1 + i)


def main() -> None:
    jobs = []
    rnd = random.Random(20261121)
    for topic, (style, desc) in itertools.product(TOPICS, STYLES):
        for seed in range(1, TARGET // (len(TOPICS) * len(STYLES)) + 3):
            jobs.append((topic, style, desc, seed))
    rnd.shuffle(jobs)
    print(f"任务 {len(jobs)}，目标 {TARGET}", flush=True)

    ok = 0
    seen = set()
    with open(OUT, "w", encoding="utf-8") as f, cf.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(call, jobs):
            if ok >= TARGET:
                break
            if not res or res["prompt"] in seen:
                continue
            seen.add(res["prompt"])
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
            f.flush()
            ok += 1
            if ok % 200 == 0:
                print(f"  {ok}/{TARGET}", flush=True)
    print(f"完成 {ok} 条 → {OUT}", flush=True)


if __name__ == "__main__":
    main()
