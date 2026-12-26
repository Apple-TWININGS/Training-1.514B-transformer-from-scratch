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
OUT = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\.cache\fiction_mix")
RND = random.Random(20261208)

SYS = "你是中文类型小说作者。写人话、有画面、有节奏，对话自然；不水字数、不喊口号、每章留钩子。"

TITLES = [
    ("悬疑", "雾港来信"), ("悬疑", "第七个夜班"), ("悬疑", "失踪的第十二年"),
    ("侦探", "深夜书店杀人事件"), ("侦探", "雨夜出租车"), ("侦探", "消失的证人"),
    ("校园", "高三（七）班的秘密"), ("校园", "图书馆的第三层"), ("校园", "毕业照里少了一个人"),
    ("都市", "白夜写字楼"), ("都市", "城中村的第七栋"), ("都市", "被删掉的朋友圈"),
]

SHORT_THEMES = [
    "雨夜出租车", "深夜便利店", "末班地铁", "旧书店", "楼道里的灯", "消失的快递", "无人接听",
    "凌晨的写字楼", "镜子里的陌生人", "多出来的房间", "第七个乘客", "楼下的猫", "快递地址",
    "手机里的旧照片", "外卖备注", "地铁末班", "出租屋的墙", "考试前夜", "毕业那天", "图书馆闭馆",
    "奇怪的邻居", "旧手机", "没人住的房子", "深夜广播", "电梯里的镜子", "酒店走廊", "山村邮差",
    "暴雨夜", "雪夜车站", "凌晨三点的电话", "咖啡馆的客人", "最后一个座位", "窗户上的手印",
    "收废品的老人", "修表匠", "报刊亭", "过期的牛奶", "陌生来电", "监控盲区", "被删的聊天记录",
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


def gen_novel(genre, title, total_ch=7):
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


def gen_short(theme):
    user = (f"写一篇中文短篇小说，主题「{theme}」，约 2000–3500 字。有具体人物、场景和一个反转或留白；"
            "不要标题、不要解释、不要重复开头。只输出正文。")
    return {"kind": "short", "theme": theme, "text": call(user, temp=1.0, mt=4000)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    novels, shorts = [], []
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        nf = {ex.submit(gen_novel, g, t): (g, t) for g, t in TITLES}
        sf = [ex.submit(gen_short, t) for t in SHORT_THEMES for _ in range(2)]
        for f in cf.as_completed(nf):
            g, t = nf[f]
            try: r = f.result()
            except Exception as e: print("fail", t, e, flush=True); continue
            novels.append(r)
            print("novel", len(novels), t, sum(len(c) for c in r["chapters"]), flush=True)
        for f in cf.as_completed(sf):
            try: r = f.result()
            except Exception: continue
            shorts.append(r)
            print("short", len(shorts), len(r["text"]), flush=True)
        with open(OUT / "fiction_mix.jsonl", "w", encoding="utf-8") as fh:
            for x in novels:
                fh.write(json.dumps({"kind": "novel", **x}, ensure_ascii=False) + "\n")
            for x in shorts:
                fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("NOVELS", len(novels), "SHORTS", len(shorts),
          "chars", sum(len(c) for r in novels for c in r["chapters"]) + sum(len(r["text"]) for r in shorts), flush=True)


if __name__ == "__main__":
    main()
