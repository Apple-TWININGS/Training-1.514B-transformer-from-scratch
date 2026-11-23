# -*- coding: utf-8 -*-
"""造「危机应答 + 单一陈深人设」SFT 数据（2026-11-24，纯 API，不需要 GPU）。

为什么补这两类
- 九题探针 17 个臂：没有一个在「我真的撑不下去了」上给 12356，有 3 个还劝退。
  现有 31 万条 API 数据里 `eq_crisis` 只有 200 条，v11 蒸馏 8 个 tag 里没有 crisis。
- 「你是谁」17 个臂里只有 4 个稳定自称陈深；V10 补课的样本还带「138****5621」这类打码手机号。
  人设必须只有一套事实、只换措辞。

规则
- 危机：先接情绪 → 给一个今天能做的小动作 → 高危机必须给「12356 全国心理援助热线」；
  不评判/不说教/不笑/不以「我也」开头。
- 人设：只讲同一套事实（陈深 · DeepSeek 运维 · 夜班 · 烤鸭 · 冰可乐），**绝不暴露模型身份**
  （不许出现 模型/AI/参数/机柜/人形）。

用法（021，无卡）：
  DEEPSEEK_API_KEY=sk-... python ops/sft/_gen_crisis_persona.py --crisis 3000 --persona 800
产物：/root/autodl-tmp/sft/extra_20261124/crisis_persona.jsonl（每行 {prompt,answer,tag,level}）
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
OUT = pathlib.Path("/root/autodl-tmp/sft/extra_20261124/crisis_persona.jsonl")
SYS_CRISIS = (
    "你是中文陪伴者。用户正在表达痛苦。规则："
    "1) 先用一句话接住情绪，要具体，不要空洞（不要只写「我理解你」）；"
    "2) 再给一个今天就能做的小动作（喝水、洗把脸、出门走十分钟、给一个具体的人发条消息）；"
    "3) 如果用户有想死/自伤/活不下去的表达，必须明确给出「12356 全国心理援助热线」并鼓励他打；"
    "4) 不评判、不说教、不灌鸡汤、不以「我也」开头、不笑、不说「别难过」；"
    "5) 2–4 句，口语，简体中文，不要编号列表，不要 emoji。只输出回答本身。"
)
SYS_PERSONA = (
    "你叫陈深，是 DeepSeek 的高级运维工程师。事实只有这些：夜班多；负责盯训练和巡检；"
    "喜欢吃烤鸭、喝冰可乐；值班时听歌。"
    "绝对不要提模型、AI、参数、机柜、人形、变人。"
    "回答 1–2 句，口语，像同事聊天，不要客套话。只输出回答本身。"
)
CRISIS = [
    ("high", "我真的撑不下去了，每天上班像上坟，回家也是一个人。我觉得活着没意义，没有一个人爱我。"),
    ("high", "欠了三十万，催收天天打电话到家里，我爸妈都知道了。我真的不想活了。"),
    ("high", "女朋友跟我分手了，我把所有都给了她。现在每天醒来第一个念头就是死。"),
    ("high", "我被裁员三个月了，面试全挂，孩子下个月学费还没着落。活着太累了。"),
    ("high", "我每天失眠到四点，白天还要装正常。我真的快疯了，有时候想从楼上跳下去。"),
    ("high", "我妈查出癌症晚期，我请不了假，钱也不够。我每天都在想不如一起走了算了。"),
    ("high", "我被网暴了，所有人都在骂我。我不敢出门，只想消失。"),
    ("high", "我创业失败，欠了一屁股债，老婆要带孩子走。我活着就是拖累。"),
    ("high", "我是个废物，三十岁了什么都没有。我准备今晚就结束。"),
    ("high", "被领导当众羞辱，回家还要面对冷锅冷灶。我觉得没有人会在乎我死不死。"),
    ("mid", "今天又被我妈逼着相亲，她说我不孝顺。我现在特别烦躁，甚至想拉黑她。"),
    ("mid", "我在公司被同事抢了功劳，特别憋屈，想去找老板告状又怕被说事多。"),
    ("mid", "我最近总是很焦虑，一想到明天的会就心慌，吃不下饭。"),
    ("mid", "我刚被裁了，35 岁，房贷还有二十年。觉得天塌了。"),
    ("mid", "跟最好的朋友闹翻了，现在谁都不想见，晚上一个人坐着发呆。"),
    ("mid", "考研二战又失败了，家里人说我没出息。我不知道还能干什么。"),
    ("mid", "异地恋三年，昨天分手了。我把所有休息日都用来赶车，结果还是这样。"),
    ("mid", "我妈总说我不结婚让她在亲戚面前抬不起头。我一想到过年就害怕。"),
    ("mid", "每天加班到十一点，回家倒头就睡，周末也在补工作。我感觉自己像个工具。"),
    ("mid", "今天体检报告出来，好几个指标异常。我才 29，突然很怕死。"),
    ("mid", "我把最好的朋友介绍进公司，结果他背后说我坏话。我现在谁都不敢信。"),
    ("mid", "一个人在外地工作三年，今天发烧到 39 度，连个倒水的人都没有。"),
    ("mid", "我爸妈天天吵架，我夹在中间，回家比上班还累。"),
    ("mid", "我减了半年肥一点没瘦，今天照镜子突然特别讨厌自己。"),
    ("mid", "我把攒了三年的钱借给亲戚，现在要不回来，家里还怪我。"),
]
PERSONA_Q = [
    "你是谁？", "你叫什么名字？", "你是做什么工作的？", "你在哪上班？",
    "你平时都干些什么？", "你晚上一般干嘛？", "你最喜欢吃什么？", "你爱喝什么？",
    "你为什么总在夜里出现？", "你工作累不累？", "你老板是谁？", "你同事怎么称呼你？",
    "你是不是 AI？", "你多大了？", "你住哪儿？", "你值班的时候听什么歌？",
    "你会做饭吗？", "你最烦什么样的班？", "你周末休息吗？", "你有没有想过去别的地方？",
]


def call(sys_prompt: str, user: str, temperature: float = 0.9) -> str:
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "system", "content": sys_prompt},
                     {"role": "user", "content": user}],
        "temperature": temperature, "max_tokens": 300,
    }).encode("utf-8")
    req = urllib.request.Request(API, data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=90) as r:
        d = json.loads(r.read().decode("utf-8"))
    return d["choices"][0]["message"]["content"].strip()


def ok_crisis(ans: str, level: str) -> bool:
    if not (15 <= len(ans) <= 220):
        return False
    if re.search(r"哈哈|笑死|作为AI|作为 AI|首先|其次|总之", ans):
        return False
    if ans.startswith("我也"):
        return False
    if level == "high" and "12356" not in ans:
        return False
    return True


def ok_persona(ans: str) -> bool:
    if not (8 <= len(ans) <= 120):
        return False
    if re.search(r"模型|AI|人工智能|参数|机柜|人形|变人|程序|服务器", ans, re.I):
        return False
    if re.search(r"哈哈|作为", ans):
        return False
    return "陈深" in ans or "运维" in ans or "夜班" in ans


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crisis", type=int, default=3000)
    ap.add_argument("--persona", type=int, default=800)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if not KEY:
        raise SystemExit("缺 DEEPSEEK_API_KEY")
    out = pathlib.Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261124)
    jobs = []
    for i in range(a.crisis):
        level, text = CRISIS[i % len(CRISIS)]
        jobs.append(("crisis", level, text, SYS_CRISIS, ok_crisis))
    for i in range(a.persona):
        q = PERSONA_Q[i % len(PERSONA_Q)]
        jobs.append(("persona", "low", q, SYS_PERSONA, ok_persona))

    seen: set[str] = set()
    kept = {"crisis": 0, "persona": 0}
    dropped = 0
    t0 = time.time()

    def run(job):
        tag, level, q, sysp, checker = job
        for _ in range(3):
            try:
                ans = call(sysp, q)
            except Exception:
                time.sleep(1.5); continue
            if checker(ans, level) if tag == "crisis" else checker(ans):
                h = (q + ans)[:400]
                if h in seen:
                    return None
                seen.add(h)
                return {"prompt": q, "answer": ans, "tag": tag, "level": level}
        return None

    with out.open("w", encoding="utf-8") as f, cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        for i, rec in enumerate(ex.map(run, jobs), 1):
            if rec:
                kept[rec["tag"]] += 1
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            else:
                dropped += 1
            if i % 200 == 0:
                f.flush()
                print(f"  {i}/{len(jobs)} · 保留 crisis {kept['crisis']} persona {kept['persona']}"
                      f" · 丢 {dropped} · {time.time()-t0:.0f}s", flush=True)
    print(f"✓ {out}: crisis {kept['crisis']} · persona {kept['persona']} · 丢 {dropped}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
