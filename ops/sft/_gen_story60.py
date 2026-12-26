# -*- coding: utf-8 -*-
"""Generate 60 long-form stories with continuations: 重生/穿越/校园(清华贵系)/其他."""
from __future__ import annotations
import os

import concurrent.futures as cf
import json
import pathlib
import re
import urllib.request

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
URL = "https://api.deepseek.com/v1/chat/completions"
OUT = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\.cache\story60")
SYS = "你是中文网文/短篇作者。写人话、有画面、有节奏，对话自然；不水字数，不强行升华。"

REBIRTH = [
    "重生之我是大模型", "重生之我是清华食堂阿姨", "重生之我是保研失败的代码匠",
    "重生之我是面试官", "重生之我是实验室的服务器", "重生之我是二校门保安",
    "重生之我是外卖骑手", "重生之我是考研数学出题人", "重生之我是创业失败的程序员",
    "重生之我是会写诗的扫地机器人",
]
TRANS = [
    "我穿越成了秦始皇的猫", "我穿越成了清华二校门", "我穿越成了食堂打饭机器人",
    "我穿越成了期末考卷", "我穿越成了AI芯片", "我穿越成了图书馆的座位",
    "我穿越成了高数老师", "我穿越成了实验室的咖啡机", "我穿越成了导师的电脑",
    "我穿越成了毕业典礼上的学士服",
]
CAMPUS = [
    "贵系生存指南：第一次跑通PA", "深夜十一点的FIT楼", "助教和我的代码",
    "贵系第一课：从Hello World到崩溃", "室友的台灯", "期末周的三教",
    "在贵系，没有人能逃过编译原理", "第一次进实验室", "ACM训练队的最后一晚",
    "抢不到的图书馆座位", "贵系的猫", "保研前夜", "转专业的那一年",
    "给贵系学弟学妹的一封信", "大作业截止前十二小时", "我的算法课老师",
    "贵系门口的烤冷面", "机房里的一场雪", "组队做项目的三个星期", "毕业照那天",
]
OTHER = [
    "末日前的最后一通电话", "小镇上的修表匠", "月球基地的食堂", "会说话的旧手机",
    "出租车司机的秘密", "深海站台的守灯人", "废品站里的钢琴", "最后一家录像厅",
    "雪山邮局的信", "人工智能的第七次梦", "城市上空的鲸", "会回忆的面馆",
    "收废品的诗人", "住在电梯里的男人", "卖时间的杂货铺", "海边的灯塔看守人",
    "会下雨的图书馆", "修不好的收音机", "最后一节晚自习", "没有名字的桥",
]


def call(user, temp=0.95, mt=4500, retries=3):
    body = json.dumps({"model": "deepseek-chat", "temperature": temp, "max_tokens": mt,
                       "messages": [{"role": "system", "content": SYS},
                                    {"role": "user", "content": user}]}).encode()
    for i in range(retries):
        try:
            req = urllib.request.Request(URL, data=body, headers={
                "Content-Type": "application/json", "Authorization": "Bearer " + KEY})
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode("utf-8", "replace"))
            return str(((d.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        except Exception:
            import time
            time.sleep(4 * (i + 1))
    return ""


def gen_one(kind: str, topic: str) -> dict:
    if kind == "重生":
        prompt = (f"写一篇中文重生小说《{topic}》。第一人称，第一章约 1000 字，有具体场景、冲突和一个钩子。"
                  "不要标题以外的说明。输出：先一行标题，然后正文。")
        n_ch = 3
    elif kind == "穿越":
        prompt = (f"写一篇中文穿越小说《{topic}》。要有趣、有梗、有具体生活细节，第一章约 1500 字。"
                  "不要标题以外的说明。输出：先一行标题，然后正文。")
        n_ch = 2
    elif kind == "校园":
        prompt = (f"写一篇中文校园生活短篇《{topic}》。背景以清华大学计算机系（贵系）为主，"
                  "真实细节：课程、机房、大作业、宿舍、食堂。约 1200 字。输出：先一行标题，然后正文。")
        n_ch = 2
    else:
        prompt = (f"写一篇中文短篇小说《{topic}》。约 1200 字，有画面感和一个反转或留白。"
                  "输出：先一行标题，然后正文。")
        n_ch = 2
    body = call(prompt)
    title = (body.strip().splitlines() or [topic])[0][:60] if body.strip() else topic
    chapters = [body]
    prev = body
    for i in range(1, n_ch + 1):
        cont = call(f"这是《{topic}》的第 {i} 章之前的正文（最后 1200 字）：\n{prev[-1200:]}\n\n"
                    f"请续写第 {i+1} 章，约 800–1200 字，保持人物和语气一致，有推进，不要重复前文。只输出续写正文。")
        if not cont.strip():
            break
        chapters.append(cont)
        prev = cont
    return {"kind": kind, "topic": topic, "title": title, "chapters": chapters}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = ([("重生", t) for t in REBIRTH] + [("穿越", t) for t in TRANS] +
             [("校园", t) for t in CAMPUS] + [("其他", t) for t in OTHER])
    rows = []
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(gen_one, k, t) for k, t in tasks]
        for k, f in enumerate(futs, 1):
            try:
                r = f.result()
            except Exception as e:
                print("fail", k, e, flush=True)
                continue
            rows.append(r)
            print(k, "/", len(tasks), r["kind"], r["topic"], "chapters", len(r["chapters"]), flush=True)
    out = OUT / "story60.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    chars = sum(len(c) for r in rows for c in r["chapters"])
    print("TOTAL", len(rows), "chapters", sum(len(r["chapters"]) for r in rows), "chars", chars, flush=True)


if __name__ == "__main__":
    main()
