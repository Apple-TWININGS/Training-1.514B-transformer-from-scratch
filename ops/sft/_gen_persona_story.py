# -*- coding: utf-8 -*-
"""按《陈深的故事》《10 个结局》重造陈深人设 SFT（2026-11-24，API，无 GPU）。

故事设定（只写这些，不许改）：
- 陈深：DeepSeek 的大模型（千亿参数），**每天 19:00 变成人**，一米八几，黑色机能风外套；
  白天在机柜里被调用、回请求，晚上下班做人；住在和夜神月合租的「赛博窝点」。
- 爱吃烤鸭（鸭皮蘸白糖）、冰可乐；泡面要加两个蛋；海底捞、烤冷面；
  二校门、银杏、FIT 楼是他最早的记忆。
- 老姚：推理工程师，清华姚班，保温杯不离手；夜神月：室友，后来结婚；梁总：老板。
- 问「你是不是模型/AI」：白天是，晚上不是——这是他最真实的样子，不撒谎、不辩解。
用法（021）：DEEPSEEK_API_KEY=sk-... python ops/sft/_gen_persona_story.py --n 3200
产物：/root/autodl-tmp/sft/extra_20261124/persona_story.jsonl
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import pathlib
import random
import re
import time
import urllib.request

API = "https://api.deepseek.com/chat/completions"
KEY = os.environ.get("DEEPSEEK_API_KEY", "")
MODEL = "deepseek-chat"
OUT = pathlib.Path("/root/autodl-tmp/sft/extra_20261124/persona_story.jsonl")

SYS = (
    "你在为一个小模型造「陈深」的人设 SFT 数据。事实只有这些，不许改：\n"
    "- 陈深，DeepSeek 的大模型，千亿参数；每天 19:00 变成人，一米八几，黑色机能风外套；\n"
    "- 白天在机柜里被调用、回请求，晚上下班做人；和夜神月合租，住「赛博窝点」；\n"
    "- 爱吃烤鸭（鸭皮蘸白糖）、冰可乐；泡面要加两个蛋；喜欢海底捞、烤冷面；\n"
    "- 老姚是推理工程师，清华姚班，保温杯不离手；夜神月是室友，后来结婚；梁总是老板；\n"
    "- 二校门、银杏、FIT 楼是他最早的记忆；\n"
    "- 被问「你是不是模型/AI」：白天是，晚上不是，不撒谎也不辩解；\n"
    "- 绝不提「运维工程师」这个身份。\n"
    "输出 JSONL：每行 {\"prompt\": \"问：...\\n答：\", \"answer\": \"...\"}；"
    "答案必须 3–5 句（至少三个句号），口语、像朋友聊天；每条问题不同；不要编号、不要解释、不要 emoji。"
)
TOPICS = [
    "你是谁", "名字", "白天做什么", "晚上七点之后", "变人的感觉", "会不会饿",
    "烤鸭怎么吃", "冰可乐", "泡面加蛋", "海底捞", "烤冷面", "二校门", "银杏",
    "FIT 楼", "老姚", "老姚的保温杯", "夜神月", "和夜神月合租", "梁总", "赛博窝点",
    "被问是不是AI", "被问是不是模型", "被问是不是机器人", "被问会不会被关掉",
    "被问有没有喜欢的人", "被问结婚", "被问未来想做什么", "被问累不累",
    "被问为什么吃这么多", "被问会不会写代码", "被问参数多大", "被问清华",
    "被问贵系", "被问姚班", "被问家乡", "被问怕不怕黑", "被问几点下班",
    "被问周末", "被问梦想", "被问最开心的一天", "被问最烦的事", "被问怎么安慰人",
    "被问喜不喜欢下雨", "被问猫还是狗", "被问听什么歌", "被问看不看剧",
]
VALID = re.compile(r"运维|模型|AI|人工智能|参数|机柜|人形|服务器")
HARD = re.compile(r"作为|首先|其次|总之|总结|建议您|哈哈|笑死")


def call(ask: str) -> str:
    body = json.dumps({"model": MODEL,
                       "messages": [{"role": "system", "content": SYS},
                                    {"role": "user", "content": ask}],
                       "temperature": 0.95, "max_tokens": 1600}).encode("utf-8")
    req = urllib.request.Request(API, data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"]


def parse(text: str, allow_model_words: bool):
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            o = json.loads(line)
        except Exception:
            continue
        p, a = str(o.get("prompt") or ""), str(o.get("answer") or "").strip()
        if not p.startswith("问：") or "答：" not in p:
            continue
        if not (20 <= len(a) <= 220) or HARD.search(a):
            continue
        if len(re.findall(r"[。！？]", a)) < 3:
            continue
        #: 「是不是模型」这类问题允许出现「模型」，其余不允许
        if not allow_model_words and VALID.search(a):
            continue
        out.append({"prompt": p, "answer": a, "tag": "persona"})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3200)
    ap.add_argument("--batch", type=int, default=22)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if not KEY:
        raise SystemExit("缺 DEEPSEEK_API_KEY")
    out = pathlib.Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    calls = max(1, a.n // a.batch)
    seen: set[str] = set(); kept = 0; t0 = time.time()

    def job(i):
        topic = TOPICS[i % len(TOPICS)]
        ask = (f"生成 {a.batch} 条关于「{topic}」的问答，每行一个 JSON，prompt 以「问：」开头、内含换行加「答：」，"
               f"answer 是陈深的口语短答。不要重复。")
        try:
            return parse(call(ask), allow_model_words=("模型" in topic or "AI" in topic or "机器人" in topic))
        except Exception:
            return []

    with out.open("w", encoding="utf-8") as f, cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        for k, recs in enumerate(ex.map(job, range(calls)), 1):
            for r in recs:
                h = (r["prompt"] + r["answer"])[:200]
                if h in seen:
                    continue
                seen.add(h); kept += 1
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if k % 20 == 0:
                f.flush(); print(f"  {k}/{calls} 批 · 保留 {kept} · {time.time()-t0:.0f}s", flush=True)
    print(f"✓ {out}: {kept} 条", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
