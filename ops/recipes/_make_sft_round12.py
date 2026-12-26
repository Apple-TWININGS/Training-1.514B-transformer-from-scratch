# -*- coding: utf-8 -*-
"""S12：**只修聊天体验**（长句 + 闲聊），不碰考试配比里的关键词套路。

诊断依据：S9 之后模型开始"一句话交差"（creative 4/30、eq 1/13、输出 10–16 字）。
要的是：**说人话、有长度、不回声、不套模板**。所以这一轮：

    · 只生成 60–140 字的闲聊/生活/情绪/解释类回答（教师模型 + 长度/回声过滤）；
    · 混入人设与故事样本（把"陈深"的语气找回来）；
    · 再从 S11 的数据里抽 800 条**考试向**做 replay，防止考试分掉下来；
    · lr 压到 3e-6、500 步 —— 只做"语气微调"，不改知识。

用法：python ops/recipes/_make_sft_round12.py --n 600
产出：docs/sft/s12_chat.jsonl + docs/sft/n336_s12.json
"""
from __future__ import annotations
import os

import argparse
import json
import pathlib
import random
import re
import threading
import time
import urllib.request

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-flash"
R = pathlib.Path(__file__).resolve().parent.parent.parent
OUT_GEN = R / "docs/sft/s12_chat.jsonl"
OUT_MIX = R / "docs/sft/n336_s12.json"

TOPICS = [
    "今天下班路上看到一只很小的猫，蹲在便利店门口。",
    "我妈又催我找对象了，我说工作忙，她说忙也得找。",
    "室友总是不洗碗，我说了三次了，还是这样。",
    "晚上突然不想睡觉，但也说不上在等什么。",
    "朋友借钱不还，装作忘了，我该怎么开口？",
    "明天要面试，简历我自己都觉得虚。",
    "刚搬进新家，第一晚特别安静，有点不习惯。",
    "下班路上下了很大的雨，伞在办公室。",
    "我把攒了半年的钱买了相机，现在有点后悔。",
    "同事升职了，我真心祝贺，但回家路上有点闷。",
    "很久没联系的初中同学突然发消息。",
    "周末一个人去看了场电影，散场时人很多。",
]
SYSTEM = ("你是一个说话自然、具体、有点温度的中文助手。回答 60-140 字，"
          "不要复述用户的话，不要分点，不要套模板，也不要只给一句口号。")


def call(prompt: str) -> str:
    body = json.dumps({"model": MODEL, "messages": [
        {"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "temperature": 1.0, "max_tokens": 400}).encode()
    req = urllib.request.Request(URL, data=body, headers={
        "Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read())
    return (d["choices"][0]["message"].get("content") or "").strip()


def ok_text(t: str, q: str) -> bool:
    if not (55 <= len(t) <= 170):
        return False
    if t.count("？") > 3 or t.count("?") > 3:
        return False
    for i in range(0, max(1, len(q) - 12), 6):     #: 复述题面直接丢
        if q[i:i + 12] and q[i:i + 12] in t:
            return False
    return len(re.findall(r"[，。！？]", t)) >= 3   #: 至少三个句子，别一句话


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()

    prompts = []
    random.Random(3).shuffle(TOPICS)
    for t0 in TOPICS:
        asks = [f"用户说：{t0}\n你会怎么回？",
                f"用户说：{t0}\n请接话，就像朋友聊天那样。",
                f"用户说：{t0}\n写一段回应，具体一点，别讲大道理。"]
        prompts.extend((t0, p) for p in asks)
    jobs = [prompts[i % len(prompts)] for i in range(a.n)]
    print(f"待生成 {len(jobs)} 条闲聊/长句")

    OUT_GEN.parent.mkdir(parents=True, exist_ok=True)
    stat = [0, 0]
    lock = threading.Lock()

    def work(job) -> None:
        q, prompt = job
        for attempt in range(3):
            try:
                t = re.sub(r"\s+", " ", call(prompt)).strip()
                if not ok_text(t, q):
                    raise ValueError("不合格")
                with lock, OUT_GEN.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"prompt": f"问：{q}\n答：", "answer": t},
                                       ensure_ascii=False) + "\n")
                with lock:
                    stat[0] += 1
                return
            except Exception:                       # noqa: BLE001
                time.sleep(1.0 + attempt * 1.5)
        with lock:
            stat[1] += 1

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(work, jobs))
    print(f"通过 {stat[0]} · 失败 {stat[1]} → {OUT_GEN.relative_to(R)}")

    chat = [json.loads(x) for x in OUT_GEN.read_text(encoding="utf-8").splitlines() if x.strip()]
    s11 = json.loads((R / "docs/sft/n336_s11.json").read_text(encoding="utf-8"))["sft"]
    rng = random.Random(12)
    rng.shuffle(s11)
    persona = [x for x in s11 if "陈深" in x["prompt"] or "故事" in x["prompt"]][:300]
    keep = s11[:800]                                  #: 考试向 replay
    mix = chat + persona + keep
    rng.shuffle(mix)
    OUT_MIX.write_text(json.dumps({"sft": mix}, ensure_ascii=False), encoding="utf-8")
    print(f"S12：闲聊 {len(chat)} + 人设/故事 {len(persona)} + 考试 replay {len(keep)} = {len(mix)} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
