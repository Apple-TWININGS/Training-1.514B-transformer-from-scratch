# -*- coding: utf-8 -*-
"""造「清华生活 / 北京本地生活 / 高校 / 菜谱」SFT 数据（2026-11-24，API，无 GPU）。

V10 里这几类其实有，但非常薄：beijing_life 20、beijing_food 70、beijing_univ 16、
beijing_culture 64、wiki_高校 102、wiki_城市 104、wiki_日常 554、food* 23 —— 合计约 1,000 条（0.3%）。

做法（防编造）：把事实清单直接写进 system，要求「只依据清单回答，清单没有就说不知道」。
产物：/root/autodl-tmp/sft/extra_20261124/life_sft.jsonl
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import pathlib
import re
import time
import urllib.request

API = "https://api.deepseek.com/chat/completions"
KEY = os.environ.get("DEEPSEEK_API_KEY", "")
MODEL = "deepseek-chat"
OUT = pathlib.Path("/root/autodl-tmp/sft/extra_20261124/life_sft.jsonl")

SYS = (
    "你在为一个小模型造中文生活类 SFT 数据。只依据下面的事实清单回答，清单里没有的就说「这个我不确定」。"
    "答案 1–3 句、口语、简体，不要编号，不要 emoji。输出 JSONL：每行 "
    "{\"prompt\": \"问：...\\n答：\", \"answer\": \"...\"}。\n"
    "【北京】地铁：五道口 13 号线、中关村 4 号线、望京 14/15 号线、天安门东/西 1 号线、清华东路西口 15 号线；烤鸭店可以提全聚德、便宜坊；小吃有豆汁、焦圈、卤煮、"
    "炸酱面、爆肚；公园有颐和园、香山、北海、景山；地标有天安门、故宫、鸟巢、中关村、五道口、望京。\n"
    "【清华】二校门是老校门；大礼堂办典礼；荷塘在近春园；食堂有紫荆、桃李园；西门出去是圆明园，"
    "东南门出去是五道口；1911 年建校，前身清华学堂。\n"
    "【菜谱】番茄炒蛋、红烧肉、宫保鸡丁、蛋炒饭、可乐鸡翅、烤鸭卷饼：只给常见做法，别造剂量。\n"
    "【高校】报志愿看分数位次、专业、城市；宿舍多为四人间；军训在大一开学。"
)
TOPICS = [
    "北京地铁怎么坐", "北京哪家烤鸭好吃", "北京小吃有哪些", "豆汁什么味", "卤煮是什么",
    "炸酱面怎么做", "北京冬天冷不冷", "北京春天有什么", "香山什么时候去", "颐和园怎么逛",
    "故宫要预约吗", "天安门看升旗几点", "中关村在哪儿", "五道口有什么", "望京有什么",
    "清华二校门是什么", "清华大礼堂干嘛的", "清华荷塘在哪儿", "清华食堂哪个好", "清华西门出去是哪",
    "清华东南门出去是哪", "清华怎么进去参观", "清华和北大离得远吗", "清华附近有什么好吃的",
    "番茄炒蛋怎么做", "红烧肉怎么做", "宫保鸡丁怎么做", "蛋炒饭怎么做", "可乐鸡翅怎么做",
    "烤鸭卷饼怎么吃", "报志愿怎么看位次", "选专业看什么", "大学宿舍几人间", "军训什么时候",
    "大学图书馆怎么用", "北京租房贵吗", "北京通勤多久", "北京看病怎么挂号", "北京哪里适合散步",
]


def call(ask: str) -> str:
    body = json.dumps({"model": MODEL,
                       "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": ask}],
                       "temperature": 0.9, "max_tokens": 1600}).encode("utf-8")
    req = urllib.request.Request(API, data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"]


BAN = re.compile(r"作为|首先|其次|总之|希望对你有帮助|建议您")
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
        p, a = str(o.get("prompt") or ""), str(o.get("answer") or "").strip()
        if not p.startswith("问：") or "答：" not in p:
            continue
        if not (6 <= len(a) <= 180) or BAN.search(a):
            continue
        out.append({"prompt": p, "answer": a, "tag": "life"})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if not KEY:
        raise SystemExit("缺 DEEPSEEK_API_KEY")
    out = pathlib.Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(t, i) for i in range(a.rounds) for t in TOPICS]
    seen: set[str] = set(); kept = 0; t0 = time.time()

    def run(job):
        topic, _ = job
        ask = (f"关于「{topic}」，造 {a.batch} 条问答，每行一个 JSON，prompt 以「问：」开头、内含换行加「答：」。"
               f"只依据事实清单，不要编。")
        try:
            return parse(call(ask))
        except Exception:
            return []

    with out.open("w", encoding="utf-8") as f, cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        for k, recs in enumerate(ex.map(run, jobs), 1):
            for r in recs:
                h = (r["prompt"] + r["answer"])[:200]
                if h in seen:
                    continue
                seen.add(h); kept += 1
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if k % 50 == 0:
                f.flush(); print(f"  {k}/{len(jobs)} · 保留 {kept} · {time.time()-t0:.0f}s", flush=True)
    print(f"✓ {out}: {kept} 条", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
