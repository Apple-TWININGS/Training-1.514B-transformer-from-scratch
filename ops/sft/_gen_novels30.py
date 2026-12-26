# -*- coding: utf-8 -*-
"""Generate 30 original suspense/detective/campus/urban novels, 3-5万字 each (chapter-wise)."""
from __future__ import annotations
import os

import concurrent.futures as cf
import json
import pathlib
import random
import re
import urllib.request

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
URL = "https://api.deepseek.com/v1/chat/completions"
OUT = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\.cache\novels30")
RND = random.Random(20261208)

SYS = "你是中文类型小说作者。写人话、有画面、有节奏，对话自然；不水字数、不喊口号、每章留钩子。"

TITLES = [
    ("悬疑", "雾港来信"), ("悬疑", "第七个夜班"), ("悬疑", "失踪的第十二年"), ("悬疑", "雪落无声的站台"),
    ("悬疑", "旧楼里的回声"), ("悬疑", "没有名字的乘客"), ("悬疑", "最后一班渡轮"), ("悬疑", "空房间的灯"),
    ("侦探", "深夜书店杀人事件"), ("侦探", "雨夜出租车"), ("侦探", "消失的证人"), ("侦探", "钟楼密码"),
    ("侦探", "药瓶上的指纹"), ("侦探", "双生不在场证明"), ("侦探", "无声的目击者"),
    ("校园", "高三（七）班的秘密"), ("校园", "晚自习之后"), ("校园", "图书馆的第三层"), ("校园", "室友的日记"),
    ("校园", "操场边的蓝雨伞"), ("校园", "毕业照里少了一个人"), ("校园", "竞赛班的失踪案"),
    ("都市", "白夜写字楼"), ("都市", "外卖骑手的最后一单"), ("都市", "城中村的第七栋"), ("都市", "合租屋的陌生人"),
    ("都市", "凌晨三点的便利店"), ("都市", "被删掉的朋友圈"), ("都市", "老小区的监控盲区"), ("都市", "没人接的电话"),
]


def call(user, temp=0.95, mt=7000, retries=4):
    body = json.dumps({"model": "deepseek-chat", "temperature": temp, "max_tokens": mt,
                       "messages": [{"role": "system", "content": SYS},
                                    {"role": "user", "content": user}]}).encode()
    for i in range(retries):
        try:
            req = urllib.request.Request(URL, data=body, headers={
                "Content-Type": "application/json", "Authorization": "Bearer " + KEY})
            with urllib.request.urlopen(req, timeout=240) as r:
                d = json.loads(r.read().decode("utf-8", "replace"))
            return str(((d.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        except Exception:
            import time
            time.sleep(5 * (i + 1))
    return ""


def gen_outline(genre, title):
    user = (f"为一部中文{genre}小说《{title}》写 12 章大纲。每章一行：章号 + 一句话梗概（含关键悬念/线索）。"
            "要有完整案件或主线、两个以上反转。只输出大纲，不要前言。")
    return call(user, temp=0.8, mt=1500)


def gen_chapter(genre, title, outline, summary, n, total):
    user = (f"这是小说《{title}》的大纲：\n{outline}\n\n前面剧情摘要：{summary}\n\n"
            f"请写第 {n}/{total} 章正文，约 3500–4500 字。要有场景、对话、细节和推进，结尾留钩子；"
            "不要写标题、不要解释、不要重复前文。只输出正文。")
    return call(user)


def gen_novel(genre, title, total_ch=10):
    outline = gen_outline(genre, title)
    chapters, summary = [], ""
    for i in range(1, total_ch + 1):
        body = gen_chapter(genre, title, outline, summary[-600:], i, total_ch)
        if not body.strip():
            break
        body = re.sub(r"^\s*第\s*\d+\s*章.*\n", "", body, count=1).strip()
        chapters.append(body)
        summary += f"第{i}章：{body[-350:]}"
    return {"genre": genre, "title": title, "outline": outline, "chapters": chapters}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(gen_novel, g, t): (g, t) for g, t in TITLES}
        for k, f in enumerate(cf.as_completed(futs), 1):
            g, t = futs[f]
            try:
                r = f.result()
            except Exception as e:
                print("fail", t, e, flush=True)
                continue
            rows.append(r)
            chars = sum(len(c) for c in r["chapters"])
            print(k, "/", len(TITLES), t, "chapters", len(r["chapters"]), "chars", chars, flush=True)
            with open(OUT / "novels30.jsonl", "w", encoding="utf-8") as fh:
                for x in rows:
                    fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("TOTAL", len(rows), "chars", sum(len(c) for r in rows for c in r["chapters"]), flush=True)


if __name__ == "__main__":
    main()
