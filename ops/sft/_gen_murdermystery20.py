# -*- coding: utf-8 -*-
"""Generate 20 original 剧本杀 (murder mystery) scripts: 背景+角色本+线索+复盘+DM手册."""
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
OUT = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\.cache\murdermystery20")
RND = random.Random(20261208)
SYS = "你是剧本杀作者。写原创、逻辑自洽、有反转的剧本，人物动机清楚，线索可推理。"

THEMES = [
    "民国上海·百乐门", "现代都市·写字楼", "校园·毕业晚会", "古宅·家族遗产", "孤岛·暴风雪山庄",
    "医院·夜班", "邮轮·海上航行", "剧院·首演之夜", "雪山·民宿", "古镇·茶馆",
    "科幻·月球基地", "民国·火车包厢", "酒店·顶层套房", "学校·图书馆闭馆", "山村·祠堂",
    "密室·密室逃脱店", "酒吧·跨年夜", "画廊·画展", "夏令营·荒岛", "地铁·末班车",
]


def call(user, temp=0.9, mt=8000, retries=4):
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


def gen_one(theme, idx):
    part1 = call(f"写一个原创中文剧本杀人剧本，主题「{theme}」，约 6–7 人。"
                 "先给：剧本名、故事背景（300 字）、死者与死亡现场、6 个角色（姓名/身份/与死者关系/秘密）。"
                 "只输出这些内容，不要复盘。", temp=0.85)
    part2 = call(f"继续上面的剧本「{theme}」：为每个角色写角色本（各 250–400 字，含个人视角与隐藏任务），"
                 "然后写 10 条线索卡（编号+内容+指向），最后写真相复盘（凶手+手法+动机+时间线）和主持人手册要点。"
                 f"前提是：{part1[:1500]}", temp=0.85)
    return {"idx": idx, "theme": theme, "part1": part1, "part2": part2}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(gen_one, t, i) for i, t in enumerate(THEMES, 1)]
        for k, f in enumerate(cf.as_completed(futs), 1):
            try:
                r = f.result()
            except Exception as e:
                print("fail", k, e, flush=True)
                continue
            rows.append(r)
            print(k, "/", len(THEMES), r["theme"], len(r["part1"]) + len(r["part2"]), flush=True)
            with open(OUT / "murdermystery20.jsonl", "w", encoding="utf-8") as fh:
                for x in rows:
                    fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("TOTAL", len(rows), "chars", sum(len(r["part1"]) + len(r["part2"]) for r in rows), flush=True)


if __name__ == "__main__":
    main()
