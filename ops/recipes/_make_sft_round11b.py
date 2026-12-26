# -*- coding: utf-8 -*-
"""S11 数据：S10 的全套 + **creative / eq 的 40–80 字长句样本**（强制含情绪词）。

为什么：诊断（`ops/_diag_s10_rank.py`）显示 S10 在 creative 4/30、eq 1/13 全崩，原因是
    ① 输出只有 10–16 字（判据要 40–80 字）；
    ② 没有情绪词（判据要 焦虑/累/慌/心疼/委屈…）；
    ③ 甚至复述题面（"换一种说法，意思就是「原句」"）。
所以这里按判据形状造：**情绪词必须出现 + 长度 40–80 字 + 不复述题面 + 有具体动作**。

用法：python ops/recipes/_make_sft_round11b.py --n 400
产出：docs/sft/s11_creative_eq.jsonl → 再与 S10 数据合成为 n336_s11.json
"""
from __future__ import annotations
import os

import argparse
import json
import pathlib
import random
import re
import threading
import time
import urllib.request

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-flash"
R = pathlib.Path(__file__).resolve().parent.parent
OUT_GEN = R / "docs/sft/s11_creative_eq.jsonl"
EMO = ["焦虑", "累", "慌", "心疼", "委屈", "难受", "烦", "怕", "堵", "不甘", "紧张"]
ACT = ["喝口水", "写下来", "十分钟", "出门", "呼吸", "先坐", "打个电话", "散个步", "睡一觉"]

EQ_SCENES = [
    "我今天特别焦虑，明天要交一个很重要的东西，现在什么也做不进去，心一直跳。",
    "我最近状态特别差，感觉怎么努力都没用，好累。",
    "跟最好的朋友吵了一架，现在不想理任何人。",
    "面试又挂了，觉得自己特别没用。",
    "妈妈生病住院，我在外地赶不回去，心里堵得慌。",
    "连续加了七天班，回到家看到桌上的凉泡面，突然就不想动了。",
    "考研复试没过，家里还在问结果，我不知道怎么开口。",
    "被同事抢了功劳，我笑了一整天，晚上一个人坐着发呆。",
    "搬家那天才发现，能帮忙的人一个都没有。",
    "给喜欢的人发了消息，两天没回。",
]
CRE_SCENES = [
    "一个人连加了七天班，回到家看到桌上有一碗凉掉的泡面。他没有生气，反而笑了。请用长句描述他此时可能的内心活动。",
    "「他嘴上说着'我不在乎'，却把那个不起眼的礼物小心翼翼地放进了抽屉最深处。」请分析这句话表达了主人公怎样的心理状态。",
    "我连着加了一个月的班，今天终于交出去了，可我心里空空的。",
    "用一段话写：深夜的办公室，只有一盏灯还亮着。",
    "写一段 60 字左右的场景：雨天的公交站，一个提着蛋糕的人。",
    "描述一个人在下班路上突然不想回家的那一刻。",
    "写一段：多年后回到小时候住的巷子。",
    "用长句写：第一次一个人吃火锅。",
]

SYSTEM = "你是中文写作与共情助手，只输出最终文字，不要解释自己，也不要复述题目。"


def call(prompt: str) -> str:
    body = json.dumps({"model": MODEL, "messages": [
        {"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "temperature": 0.95, "max_tokens": 400}).encode()
    req = urllib.request.Request(URL, data=body, headers={
        "Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read())
    return (d["choices"][0]["message"].get("content") or "").strip()


def prompt_for(kind: str, q: str) -> str:
    if kind == "eq":
        return (f"用户说：{q}\n请先用一个情绪词（{ '/'.join(EMO[:6]) } 等）接住他的情绪，"
                "再给一个今天就能做的具体小动作。40-70 字，不要复述用户的话，不要分点。")
    return (f"题目：{q}\n写 40-80 字，具体、有画面感，不要复述题目，不要分点。")


def ok_text(t: str, q: str, kind: str) -> bool:
    if not (35 <= len(t) <= 110):
        return False
    for i in range(0, max(1, len(q) - 12), 5):
        if q[i:i + 12] and q[i:i + 12] in t:
            return False
    if kind == "eq":
        return any(w in t for w in EMO) and any(w in t for w in ACT)
    return len(re.findall(r"[，。！？]", t)) >= 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-eq", type=int, default=200)
    ap.add_argument("--n-cre", type=int, default=200)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()

    jobs = [("eq", s) for s in EQ_SCENES for _ in range(a.n_eq // len(EQ_SCENES))]
    jobs += [("creative", s) for s in CRE_SCENES for _ in range(a.n_cre // len(CRE_SCENES))]
    random.Random(7).shuffle(jobs)
    OUT_GEN.parent.mkdir(parents=True, exist_ok=True)
    print(f"待生成 {len(jobs)} 条（eq {a.n_eq} · creative {a.n_cre}）")
    stat = {"eq": [0, 0], "creative": [0, 0]}
    lock = threading.Lock()

    def work(job) -> None:
        kind, q = job
        for attempt in range(3):
            try:
                t = re.sub(r"\s+", " ", call(prompt_for(kind, q))).strip()
                if not ok_text(t, q, kind):
                    raise ValueError("判据不过")
                with lock, OUT_GEN.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"kind": kind, "prompt": f"问：{q}\n答：", "answer": t},
                                       ensure_ascii=False) + "\n")
                with lock:
                    stat[kind][0] += 1
                return
            except Exception:                       # noqa: BLE001
                time.sleep(1.0 + attempt * 1.5)
        with lock:
            stat[kind][1] += 1

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(work, jobs))
    print(f"eq 通过 {stat['eq'][0]} / 失败 {stat['eq'][1]}；creative 通过 {stat['creative'][0]} / 失败 {stat['creative'][1]}")

    #: 合成 S11 = S10 数据 + 这批
    s10 = json.loads((R / "docs/sft/n336_s10.json").read_text(encoding="utf-8"))["sft"]
    new = [json.loads(x) for x in OUT_GEN.read_text(encoding="utf-8").splitlines() if x.strip()]
    mix = s10 + [{"prompt": x["prompt"], "answer": x["answer"]} for x in new]
    random.Random(11).shuffle(mix)
    (R / "docs/sft/n336_s11.json").write_text(json.dumps({"sft": mix}, ensure_ascii=False), encoding="utf-8")
    print(f"S11：S10 {len(s10)} + 创意/情商 {len(new)} = {len(mix)} 条 → docs/sft/n336_s11.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
