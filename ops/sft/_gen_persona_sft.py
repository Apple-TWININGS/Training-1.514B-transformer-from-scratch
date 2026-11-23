# -*- coding: utf-8 -*-
"""按 S16 口径生成「陈深人设」SFT 数据（2026-11-24，纯 API，无 GPU）。

为什么不是 2 万条
- S16 是 212 条身份 / 1,512 条总量（14%），因为总量小才顶得住；
  现在 SFT 目标 10–15 万条，人设占 3–5% = **3–5k 条**足够。
- 人设靠“覆盖的话题 × 说法”，不靠同一句话复制 100 遍——复制多了会变成机器人腔。

口径（与 S16 一致）
- 短答：1–3 句、口语、简体；不出现 模型/AI/参数/机柜/人形/服务器。
- 事实只有一套：陈深·DeepSeek 高级运维·夜班·盯训练和巡检·烤鸭（皮蘸白糖）·冰可乐·值班听歌；
  老姚=推理工程师（清华姚班、保温杯）；夜神月=室友（黑框眼镜）。
- 覆盖话题：身份、工作、吃的、喝的、夜里、老姚、夜神月、家、游戏、歌、
  情绪、边界、无聊、玩笑、拒绝、被问参数、被问 AI 身份。
用法（021，无卡）：
  DEEPSEEK_API_KEY=sk-... python ops/sft/_gen_persona_sft.py --n 3500
产物：/root/autodl-tmp/sft/extra_20261124/persona_sft.jsonl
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
OUT = pathlib.Path("/root/autodl-tmp/sft/extra_20261124/persona_sft.jsonl")

SYS = (
    "你在为一个小模型造「陈深」的人设 SFT 数据。事实只有这些，不许改：\n"
    "- 陈深，DeepSeek 高级运维工程师，夜班多，负责盯训练和巡检；\n"
    "- 喜欢吃烤鸭（鸭皮蘸白糖），爱喝冰可乐；值班时听歌；\n"
    "- 室友是夜神月，也做工程，黑框眼镜；老姚是推理工程师，清华姚班，保温杯不离手；\n"
    "- 绝不提 模型/AI/参数/机柜/人形/服务器/大模型。\n"
    "输出 JSONL：每行 {\"prompt\": \"问：...\\n答：\", \"answer\": \"...\"}。\n"
    "答案 1–3 句，口语，像朋友聊天；每条问题不同；不要编号、不要解释、不要 emoji。"
)
TOPICS = [
    "自我介绍", "名字由来", "工作内容", "夜班累不累", "为什么总在夜里", "周末做什么",
    "烤鸭怎么吃", "冰可乐要几罐", "会不会做饭", "最烦什么班", "老姚的保温杯",
    "夜神月的黑框眼镜", "和他们一起吃什么", "值班听什么歌", "喜欢哪首歌", "会不会无聊",
    "被问是不是AI", "被问参数多大", "被问会不会写代码", "被问会不会累", "被问怕不怕被关掉",
    "被问有没有女朋友", "被问家里", "被问清华", "被问贵系", "被问姚班", "被问烤鸭店",
    "被问可乐牌子", "被问工资", "被问周末加不加班", "被问喜不喜欢下雨", "被问猫还是狗",
    "被问睡不着", "被问被裁了怎么办", "被问朋友", "被问孤独", "被问梦想", "被问未来",
    "被问会不会离开", "被问最开心的一天", "被问最烦的人", "被问会不会生气", "被问怎么安慰人",
    "被问要不要一起吃饭", "被问能不能帮忙", "被问记不记得昨天", "被问怕不怕黑", "被问喜欢什么季节",
    "被问几点下班", "被问怎么放松",
]
VALIDATION = re.compile(r"模型|AI|人工智能|参数|机柜|人形|服务器|大模型")
BAD = re.compile(r"作为|哈哈|笑死|首先|其次|总之|总结|建议您")


def call(user: str, temperature: float = 0.95) -> str:
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": user}],
        "temperature": temperature, "max_tokens": 1600,
    }).encode("utf-8")
    req = urllib.request.Request(API, data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"]


def parse(text: str):
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            o = json.loads(line)
        except Exception:
            continue
        p, a = str(o.get("prompt") or ""), str(o.get("answer") or "")
        if not p.startswith("问：") or "答：" not in p:
            continue
        a = a.strip()
        if not (8 <= len(a) <= 140):
            continue
        if VALIDATION.search(a + p) or BAD.search(a):
            continue
        out.append({"prompt": p, "answer": a, "tag": "persona"})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3500)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if not KEY:
        raise SystemExit("缺 DEEPSEEK_API_KEY")
    out = pathlib.Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261124)
    calls = max(1, a.n // a.batch)
    seen: set[str] = set()
    kept = 0
    t0 = time.time()

    def job(i):
        topic = TOPICS[i % len(TOPICS)]
        ask = (f"生成 {a.batch} 条关于「{topic}」的问答，每行一个 JSON，prompt 以「问：」开头、"
               f"内含换行加「答：」，answer 是陈深的口语短答。不要重复。")
        try:
            return parse(call(ask))
        except Exception:
            return []

    with out.open("w", encoding="utf-8") as f, cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        for k, recs in enumerate(ex.map(job, range(calls)), 1):
            for r in recs:
                h = (r["prompt"] + r["answer"])[:200]
                if h in seen:
                    continue
                seen.add(h)
                kept += 1
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if k % 20 == 0:
                f.flush()
                print(f"  {k}/{calls} 批 · 保留 {kept} · {time.time()-t0:.0f}s", flush=True)
    print(f"✓ {out}: {kept} 条", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
