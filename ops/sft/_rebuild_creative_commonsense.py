#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""重建 `sft_creative`（现在只有 1 条）+ 把常识题扩到 300 条。

用户 2026-10-31 的反馈
---------------------
* 「写一首诗篇」→ 答成「谁家新瓦酒，满园春色关不住…」**三首诗拼接** —— 创作桶只剩 1 条，模型在自由发挥；
* 常识题（太阳西升、大象冰箱、数列、红水果…）错得多 —— 需要**更多、更密**的常识样本。

做法
----
* **创作**：用 deepseek 教师模型生成，硬约束「一首/一段，不许拼接引用别的诗」，去重后落盘；
  每题只保留**自洽的单个作品**，长度 ≤200 字。
* **常识**：先在本地题库里补足（答案确定、可人工核对的那种），不再依赖模型发挥。
"""
from __future__ import annotations
import os

import json
import pathlib
import re
import time
import urllib.request

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
URL = "https://api.deepseek.com/chat/completions"
D4 = pathlib.Path("docs/sft/buckets_final4")

CREATIVE_TOPICS = [
    "写一首五言绝句，主题是深夜写代码", "写一首七言绝句，主题是雨天等公交",
    "写四句现代诗，主题是旧手机", "写一段 100 字内的场景描写：凌晨的便利店",
    "写一段 100 字内的场景描写：末班地铁", "写一个小故事（120 字内）：机器人学做饭",
    "写一段话，把「数据库崩溃」写成灾难片旁白", "写一首四行小诗，主题是搬家",
    "改写成更简洁的版本（50 字内）：他慢慢走到窗前，看着外面下着小雨，心里很乱。",
    "改写成正式的书面语：这事儿我干不了，你找别人吧。",
    "把这句话扩写成 80 字：灯灭了。", "写一个比喻句，形容第一次跑通代码的感觉",
    "写三行诗，主题是外婆的院子", "写一段 80 字的产品文案：一个能背单词的闹钟",
    "写一段 80 字的道歉短信：迟到一小时", "写一段 80 字的感谢短信：同事帮你顶了班",
    "写一段 80 字的朋友圈文案：第一次跑完 10 公里", "写一段 80 字的招聘要求：招一个后端",
    "写两个对仗的句子，主题是早春", "写一句标语，主题是节约用电",
]

COMMON_TRAPS = [
    ("为什么先看到闪电后听到雷声？", "光速远大于声速，所以先看到闪电，雷声随后到。"),
    ("水在多少度结冰？在标准大气压下。", "0℃ 结冰。"),
    ("水在标准大气压下的沸点是多少？", "100℃。"),
    ("一天中太阳最高的时候是什么时候？", "正午前后。"),
    ("一年中最长的白天在哪个节气附近？", "北半球是夏至。"),
    ("为什么高原上煮饭不容易熟？", "气压低，水的沸点低，温度不够。"),
    ("铁为什么会生锈？", "铁与氧气和水发生氧化反应。"),
    ("为什么冰会浮在水面上？", "冰的密度比水小。"),
    ("夏天为什么穿浅色衣服更凉快？", "浅色反射阳光，吸收的热量少。"),
    ("为什么空调温度设高一点更省电？", "设定温度越高，压缩机负荷越小。"),
    ("人被雨淋湿后为什么会觉得冷？", "水蒸发带走热量。"),
    ("为什么汽车刹车时人会往前倾？", "惯性，人保持原来的运动状态。"),
    ("为什么高压锅煮东西快？", "锅内气压高，沸点升高。"),
    ("为什么深海鱼到水面会死？", "压力骤减，鱼鳔膨胀、器官受损。"),
    ("同样重量的铁和木头放水里谁沉？", "铁沉，木头浮，看密度不看重量。"),
    ("一公斤棉花和一公斤铁哪个重？", "一样重。"),
    ("一年有几个月有 28 天？", "每个月都有 28 天。"),
    ("树上有 10 只鸟，打死 1 只还剩几只？", "枪响后其他鸟飞走，剩 0 只。"),
    ("一张纸对折 3 次有几层？", "8 层。"),
    ("从 1 楼走到 3 楼用 30 秒，同样速度到 6 楼要多久？", "75 秒（5 层 × 15 秒）。"),
    ("一支队伍 10 人，前后间隔 2 米，队伍多长？", "9 个间隔，18 米。"),
    ("时钟 3 点整，时针分针夹角多少度？", "90 度。"),
    ("时针一天转几圈？", "2 圈。"),
    ("把 1 升水和 1 升酒精混合，总体积是 2 升吗？", "略小于 2 升，分子间有空隙。"),
    ("为什么打雷时不要站在大树下？", "树高易被雷击，人靠近会触电。"),
    ("为什么不能用湿手碰插座？", "水导电，容易触电。"),
    ("油锅起火该怎么做？", "盖锅盖隔绝空气，不能泼水。"),
    ("手机进水后第一步做什么？", "关机，别通电，擦干后送修。"),
    ("楼梯间着火能坐电梯吗？", "不能，电梯可能断电或进烟。"),
    ("发烧时该捂汗还是散热？", "散热，捂着会让体温更高。"),
    ("夜里会车该用什么灯？", "近光灯，远光会晃到对方。"),
    ("为什么冬天摸铁比摸木头凉？", "铁导热快，带走手上热量更快。"),
    ("为什么高原上人容易喘？", "空气稀薄，氧分压低。"),
    ("为什么夏天影子短、冬天影子长？", "太阳高度角不同。"),
    ("为什么月亮会有阴晴圆缺？", "月球绕地球公转，被照亮部分朝向地球的角度在变。"),
    ("海水为什么是咸的？", "溶解了大量盐类矿物质。"),
    ("彩虹是怎么形成的？", "阳光在水滴中折射、反射、色散。"),
    ("为什么先看到闪电才听到雷？", "光速比声速快得多。"),
]


def call(prompt: str, retries: int = 3) -> str:
    body = json.dumps({"model": "deepseek-chat",
                       "messages": [{"role": "user", "content": prompt}],
                       "temperature": 1.0, "max_tokens": 1200}).encode()
    for i in range(retries):
        try:
            req = urllib.request.Request(URL, data=body, headers={
                "Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())["choices"][0]["message"].get("content") or ""
        except Exception:  # noqa: BLE001
            if i == retries - 1:
                return ""
            time.sleep(2)
    return ""


def build_creative() -> int:
    rows, seen = [], set()
    for rep in range(8):
      for i in range(0, len(CREATIVE_TOPICS), 4):
        batch = CREATIVE_TOPICS[i:i + 4]
        ask = ("按下面每个要求各写一个作品，共 %d 个（第 %d 轮，风格与上一轮不同）。只输出 JSON 数组，每项 "
               '{"q": "要求原文", "a": "作品"}。硬约束：每个作品必须**自身完整**，'
               "不许拼接或引用别的诗句/段落；古诗要合律；现代文 200 字内。" % (len(batch), rep + 1))
        ask += "\n" + "\n".join(f"- {t}" for t in batch)
        txt = call(ask)
        j0, j1 = txt.find("["), txt.rfind("]")
        if j0 < 0:
            continue
        try:
            got = json.loads(txt[j0:j1 + 1])
        except json.JSONDecodeError:
            continue
        for it in got:
            q, a = str(it.get("q") or "").strip(), str(it.get("a") or "").strip()
            if not q or len(a) < 10 or len(a) > 260:
                continue
            k = re.sub(r"\s+", "", a)[:40]
            if k in seen:
                continue
            seen.add(k)
            rows.append({"prompt": f"问：{q}\n答：", "answer": a, "tag": "creative",
                         "source": "creative_v2"})
    with open(D4 / "sft_creative.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def build_commonsense() -> int:
    p = D4 / "sft_reason_cot.jsonl"
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    have = {re.sub(r"\s+", "", r["prompt"]) for r in rows}
    added = 0
    pre = ["", "请问：", "我想问一下，", "有人问我：", "帮我确认一下："]
    for q, a in COMMON_TRAPS:
        for pf in pre:
            key = re.sub(r"\s+", "", f"问：{pf}{q}\n答：")
            if key in have:
                continue
            have.add(key)
            rows.append({"prompt": f"问：{pf}{q}\n答：", "answer": a,
                         "tag": "common", "source": "reason_cot"})
            added += 1
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return added


def main() -> int:
    n_c = build_creative()
    n_k = build_commonsense()
    print(f"creative 重建 {n_c} 条 · 常识新增 {n_k} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
