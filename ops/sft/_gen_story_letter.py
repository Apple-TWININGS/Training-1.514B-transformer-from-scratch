# -*- coding: utf-8 -*-
"""Generate short stories (小故事) and letters (书信) for CPT/SFT creative buckets."""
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
OUT = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\.cache\story_letter")
RND = random.Random(20261208)

SYS_STORY = "你是中文短篇写作者。写人话、有细节、有画面感；不堆砌形容词，不喊口号，结尾别强行升华。"
SYS_LETTER = "你是中文书信写作者。语气真诚、具体，像真人写给真人；不套模板，不油腻，不写空话。"

STORY_TOPICS = [
    "深夜便利店", "末班地铁", "旧书店", "楼下的猫", "父亲的工具箱", "外婆的菜园", "同事的告别",
    "雨天的出租车", "老房子拆迁", "失物招领处", "医院走廊", "高考前夜", "第一次坐飞机",
    "快递员的日记", "面馆老板", "台灯下的信", "山顶的日出", "海边的小镇", "搬家那天",
    "手机里的旧照片", "最后一班公交", "冬天的暖气", "操场上的球", "菜市场的清晨",
    "房东阿姨", "火车上的陌生人", "深夜自习室", "一只流浪狗", "母亲的手机", "沉默的父子",
    "加班的周五", "失恋后的第一顿饭", "老同学聚会", "一张欠条", "理发店", "修表匠",
    "二十年后的同学", "雪夜", "出租屋的窗", "楼下修车摊", "毕业季", "夏夜的蝉",
]
LETTER_TOPICS = [
    "给十年后的自己", "给父母", "给前任", "给去世的亲人", "给最好的朋友", "给未来的孩子",
    "给十八岁的自己", "给老师", "给陌生的好心人", "给曾经的室友", "给辞职的同事",
    "给初恋", "给分手的恋人", "给远方的朋友", "给公司的老板", "给高考前的自己",
    "给生病的朋友", "给搬走的邻居", "给猫", "给爷爷", "给妹妹", "给陌生的自己",
]


def call(sys_msg, user, temp=0.9, mt=4000, retries=3):
    body = json.dumps({"model": "deepseek-chat", "temperature": temp, "max_tokens": mt,
                       "messages": [{"role": "system", "content": sys_msg},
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


def parse_list(text):
    text = re.sub(r"^```(json)?", "", (text or "").strip()).strip()
    text = re.sub(r"```$", "", text).strip()
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        return json.loads(m.group(0))
    except Exception:
        return []


def gen_story(topic, n=6):
    user = (f"围绕「{topic}」写 {n} 个中文小故事。每个 250–600 字，有具体人物、场景和一个反转或留白；"
            "不要标题、不要解说、不要重复开头。只输出 JSON 数组："
            '[{"title":"...","story":"..."}]')
    return [("story", p.get("story", "").strip()) for p in parse_list(call(SYS_STORY, user)) if len(p.get("story", "")) >= 150]


def gen_letter(topic, n=6):
    user = (f"围绕「{topic}」写 {n} 封中文书信。每封 200–500 字，有称呼、正文和落款情绪，"
            "真实自然，不套模板。只输出 JSON 数组："
            '[{"title":"...","letter":"..."}]')
    return [("letter", p.get("letter", "").strip()) for p in parse_list(call(SYS_LETTER, user)) if len(p.get("letter", "")) >= 120]


def norm(s):
    return re.sub(r"\s+", "", s or "")[:400]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    seen = set()
    target = 4000
    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        pending = set()
        while len(rows) < target:
            while len(pending) < 12:
                if RND.random() < 0.6:
                    pending.add(ex.submit(gen_story, RND.choice(STORY_TOPICS), 6))
                else:
                    pending.add(ex.submit(gen_letter, RND.choice(LETTER_TOPICS), 6))
            done, pending = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for f in done:
                try:
                    got = f.result()
                except Exception:
                    got = []
                for kind, text in got:
                    k = norm(text)
                    if not k or k in seen:
                        continue
                    seen.add(k)
                    prompt = "写一段小故事。" if kind == "story" else "写一封信。"
                    rows.append({"prompt": prompt, "answer": text, "tag": kind})
                if len(rows) % 200 == 0:
                    with open(OUT / "story_letter.jsonl", "w", encoding="utf-8") as f:
                        for r in rows:
                            f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    print("rows", len(rows), flush=True)
    out = OUT / "story_letter.jsonl"
    print("TOTAL", len(rows), "->", out, flush=True)


if __name__ == "__main__":
    main()
