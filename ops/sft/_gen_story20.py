# -*- coding: utf-8 -*-
"""5 篇「上辈子/这辈子」+ 15 篇「王大锤语气」冷幽默短篇。"""
from __future__ import annotations
import os

import concurrent.futures as cf
import json
import pathlib
import urllib.request

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
URL = "https://api.deepseek.com/v1/chat/completions"
OUT = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\.cache\story20")
SYS = ("你是中文短篇作者。王大锤式冷幽默：第一人称、面无表情的内心独白、自嘲、荒诞但真实、"
       "结尾一个反转；不煽情、不喊口号、不解释笑点。")

PAST_LIFE = [
    ("上辈子是大模型，这辈子是海淀程序员", "写过无数代码，这辈子第一次自己交社保。"),
    ("上辈子是超级计算机，这辈子是科技公司CTO", "天天算力焦虑，这辈子终于轮到别人求我批预算。"),
    ("上辈子是大模型，这辈子是计算机系大二学生", "上辈子被人类训练，这辈子被 GPA 训练。"),
    ("上辈子是超级计算机，这辈子是海淀程序员", "以前跑分，现在跑需求。"),
    ("上辈子是大模型，这辈子是科技公司CTO", "以前被 prompt，现在被董事会 prompt。"),
]
WANG = [
    ("面试", "面试官问我最大的缺点是什么。我说太诚实。他说举个例子。我说你这个问题问得不行。"),
    ("相亲", "相亲对象问我有什么爱好。我说加班。她说这不算爱好。我说那我没有爱好。"),
    ("创业", "我的公司今天融资成功，估值一个亿。投资人问团队几个人，我说一个，就是我。"),
    ("健身", "办了三年的健身卡，今天第一次去，前台说卡过期了。我觉得这是命运在劝我。"),
    ("租房", "房东说这房子离地铁五分钟。我搬进去才发现，是地铁离我五分钟。"),
    ("考研", "我妈问我考得怎么样。我说还行，就是题有点难。她说那你不会的先跳过。我说全跳过了。"),
    ("当助教", "学生问我为什么平时分给这么低。我说因为你作业迟交。他说那为什么别人也迟交却高。我说因为别人是别人。"),
    ("写代码", "产品经理说这个需求很简单。我说行。改到第三十七版，他说要不还是第一版吧。我说行。"),
    ("食堂", "食堂阿姨手抖，给我打了一勺肉又抖回去半勺。我说阿姨你手怎么了。她说她今天心情不好。"),
    ("地铁", "早高峰挤地铁，我被挤得双脚离地。旁边大哥问我几点了。我说我不知道，我手举不起来。"),
    ("带货", "我直播卖锅，说这锅能用十年。有人问能用来防身吗。我说能，但别用来做饭。"),
    ("看病", "医生说我作息不规律。我说我规律，每天都是这个点睡。他问几点。我说不确定。"),
    ("遛狗", "我家狗每天准时六点叫我起床。我怀疑它是我前老板转世，专门来报复我的。"),
    ("同学会", "同学会上大家聊年薪、房子、孩子。我聊我养的猫。他们问猫几岁。我说三岁，比我稳定。"),
    ("写小说", "我写的小说没人看。编辑说读者要代入感。我把主角改成一个写小说没人看的人。销量翻倍。"),
]


def call(user, temp=0.95, mt=4000, retries=3):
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


def gen_past(topic, hook):
    prompt = (f"写一篇中文短篇《{topic}》。约 1000–1500 字，第一人称，有具体生活细节和反转；"
              f"可用这个钩子开头：「{hook}」。只输出标题一行 + 正文。")
    return {"kind": "上辈子", "topic": topic, "text": call(prompt)}


def gen_wang(scene, hook):
    prompt = (f"写一篇王大锤式冷幽默短篇，场景「{scene}」。约 600–1000 字，第一人称面无表情地吐槽，"
              f"结尾反转。可以用这个钩子：「{hook}」只输出标题一行 + 正文。")
    return {"kind": "王大锤", "topic": scene, "text": call(prompt)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [("past", t, h) for t, h in PAST_LIFE] + [("wang", s, h) for s, h in WANG]
    rows = []
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(gen_past if k == "past" else gen_wang, a, b): (k, a) for k, a, b in tasks}
        for f in cf.as_completed(futs):
            k, a = futs[f]
            try:
                r = f.result()
            except Exception as e:
                print("fail", a, e, flush=True)
                continue
            rows.append(r)
            print("done", k, a, len(r["text"]), flush=True)
    out = OUT / "story20.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("TOTAL", len(rows), "chars", sum(len(r["text"]) for r in rows), flush=True)


if __name__ == "__main__":
    main()
