# -*- coding: utf-8 -*-
"""Generate 200 more short stories (悬疑/侦探/校园/都市/怪谈) to enlarge the fiction pool."""
from __future__ import annotations
import os

import concurrent.futures as cf
import json
import pathlib
import random
import urllib.request

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
URL = "https://api.deepseek.com/v1/chat/completions"
OUT = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\.cache\shorts200")
RND = random.Random(20261208 + 1)
SYS = "你是中文短篇小说作者。写人话、有画面、有节奏，结尾一个反转或留白；不水字数、不喊口号。"

THEMES = [
    "雨夜出租车", "深夜便利店", "末班地铁", "旧书店", "楼道里的灯", "消失的快递", "无人接听", "凌晨的写字楼",
    "镜子里的陌生人", "多出来的房间", "第七个乘客", "楼下的猫", "快递地址", "手机里的旧照片", "外卖备注",
    "图书馆闭馆", "奇怪的邻居", "旧手机", "没人住的房子", "深夜广播", "电梯里的镜子", "酒店走廊",
    "暴雨夜", "雪夜车站", "凌晨三点的电话", "咖啡馆的客人", "最后一个座位", "窗户上的手印",
    "收废品的老人", "修表匠", "报刊亭", "过期的牛奶", "陌生来电", "监控盲区", "被删的聊天记录",
    "毕业照", "晚自习之后", "宿舍的床帘", "操场边的伞", "竞赛班", "转学生", "同桌的日记",
    "停电的十分钟", "洗衣房的纸条", "天台的风", "校医室", "运动会那天", "考试前夜",
    "加班到零点", "合租的室友", "城中村的雨", "外卖骑手", "写字楼的电梯", "外卖柜",
    "相亲对象", "小区保安", "便利店店员", "网约车司机", "快递站", "理发店",
    "坟前的花", "旧相册", "父亲的工具箱", "外婆的菜园", "老房子的钥匙", "车站的椅子",
    "山顶的日出", "海边的灯塔", "古镇的桥", "夜市的灯", "最后一班公交", "修不好的收音机",
]
EXTRA = ["一只会说话的猫", "一封信", "一段录音", "一条朋友圈", "一张照片", "一张车票", "一把钥匙", "一个梦"]


def call(user, temp=0.95, mt=4500, retries=4):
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


def gen(theme, extra):
    user = (f"写一篇中文短篇小说，主题「{theme}」，围绕「{extra}」展开。约 2500–4000 字。"
            "有具体人物、场景和一个反转或留白；不要标题、不要解释、不要重复开头。只输出正文。")
    return {"theme": theme, "extra": extra, "text": call(user)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = []
    for i in range(200):
        tasks.append((RND.choice(THEMES), RND.choice(EXTRA)))
    rows = []
    with cf.ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(gen, t, e) for t, e in tasks]
        for k, f in enumerate(cf.as_completed(futs), 1):
            try:
                r = f.result()
            except Exception:
                continue
            if len(r["text"]) < 800:
                continue
            rows.append(r)
            if len(rows) % 20 == 0:
                print(len(rows), "done", flush=True)
                with open(OUT / "shorts200.jsonl", "w", encoding="utf-8") as fh:
                    for x in rows:
                        fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(OUT / "shorts200.jsonl", "w", encoding="utf-8") as fh:
        for x in rows:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("TOTAL", len(rows), "chars", sum(len(r["text"]) for r in rows), flush=True)


if __name__ == "__main__":
    main()
