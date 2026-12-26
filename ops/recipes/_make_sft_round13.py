# -*- coding: utf-8 -*-
"""S13：补「知识面」。诊断（`ops/_diag_know.py`）显示有两类问题，要分别治。

A. **多约束知识题答不全**（期中 30/42 丢分是这个）：
   题干要求「三点各一条 / 说清为什么 / 举一个例子」，模型只给一句。
   ⇒ 用"多约束模板"数据：每条答案**显式覆盖题干的每个要求**（因为/例如/三点）。

B. **硬事实记错**（期末 7/24）：王勃答成李冰、北宋答成东京。
   这类是**预训练知识**问题，SFT 只能教"题型 + 检索式回答"，很难凭空学会事实；
   所以这里补的是**百科问答的答题范式**（先给结论、再给一句依据），事实用**非考卷题**。

用法：python ops/recipes/_make_sft_round13.py --n-multi 400 --n-fact 300
产出：docs/sft/s13_knowledge.jsonl + docs/sft/n336_s13.json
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
R = pathlib.Path(__file__).resolve().parent.parent.parent
GEN = R / "docs/sft/s13_knowledge.jsonl"
MIX = R / "docs/sft/n336_s13.json"

MULTI = [
    ("从省电、省钱、环保三个方面各说一条：为什么建议空调设 26 度。", ["省电", "钱", "环保"]),
    ("说两个会伤腰的坐姿，并分别说明为什么伤腰。", ["坐", "因为"]),
    ("分三点说明：为什么运动前要热身。", ["热身", "因为", "受伤"]),
    ("举两个会让人犯困的食物，并说明原因。", ["困", "因为"]),
    ("从安全、方便、成本三个方面各说一条：为什么建议用电子发票。", ["安全", "方便", "成本"]),
    ("说清为什么冬天玻璃会起雾，并举一个生活例子。", ["因为", "例如"]),
    ("分三点说明：为什么读书要做笔记。", ["笔记", "因为", "记"]),
    ("说两个会导致手机发烫的原因，并各给一个应对办法。", ["烫", "因为", "建议"]),
    ("从时间、金钱、心情三个方面各说一条：为什么通勤太远不好。", ["时间", "钱", "心情"]),
    ("用一句话说清为什么洗头后要吹干，再举一个反面例子。", ["因为", "例如"]),
]
FACT = [
    "太阳系里体积最大的行星是哪一颗？",
    "人体最大的器官是什么？",
    "《史记》的作者是谁？",
    "长江发源于哪个省？",
    "光合作用主要发生在植物的哪个部位？",
    "中国最长的河流是哪一条？",
    "声音在空气里的传播速度大约是多少？",
    "水的沸点在标准大气压下是多少度？",
    "人体有多少块骨头（成年人）？",
    "世界上最深的海沟叫什么？",
    "第一次世界大战爆发于哪一年？",
    "圆周率近似值取两位小数是多少？",
]

SYSTEM = "你是一个准确、简洁的中文知识助手。只输出答案，不要解释自己。"


def call(p: str) -> str:
    body = json.dumps({"model": MODEL, "messages": [
        {"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
        "temperature": 0.8, "max_tokens": 320}).encode()
    req = urllib.request.Request(URL, data=body, headers={
        "Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read())
    return (d["choices"][0]["message"].get("content") or "").strip()


def multi_ok(t: str, must: list[str]) -> bool:
    if not (25 <= len(t) <= 160):
        return False
    return all(any(w in t for w in [m, m[:1]]) for m in must) and ("因为" in t or "。" in t)


def fact_ok(t: str) -> bool:
    return 6 <= len(t) <= 120 and t.count("？") <= 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-multi", type=int, default=400)
    ap.add_argument("--n-fact", type=int, default=300)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()

    jobs = [("multi", q, must) for q, must in MULTI for _ in range(a.n_multi // len(MULTI))]
    jobs += [("fact", q, []) for q in FACT for _ in range(a.n_fact // len(FACT))]
    random.Random(13).shuffle(jobs)
    print(f"待生成 {len(jobs)} 条（multi {a.n_multi} · fact {a.n_fact}）")

    GEN.parent.mkdir(parents=True, exist_ok=True)
    stat = {"multi": [0, 0], "fact": [0, 0]}
    lock = threading.Lock()

    def work(job) -> None:
        kind, q, must = job
        prompt = (f"题目：{q}\n要求：题干里的每一项都要单独回应（缺一不可），25-120 字，不要复述题目。"
                  if kind == "multi" else
                  f"题目：{q}\n只给结论（可以带一句依据），不超过 60 字。")
        for attempt in range(3):
            try:
                t = re.sub(r"\s+", " ", call(prompt)).strip()
                ok = multi_ok(t, must) if kind == "multi" else fact_ok(t)
                if not ok:
                    raise ValueError("不合格")
                with lock, GEN.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"prompt": f"问：{q}\n答：", "answer": t,
                                        "kind": kind}, ensure_ascii=False) + "\n")
                with lock:
                    stat[kind][0] += 1
                return
            except Exception:                       # noqa: BLE001
                time.sleep(0.8 + attempt * 1.5)
        with lock:
            stat[kind][1] += 1

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(work, jobs))
    print(f"multi 通过 {stat['multi'][0]} / 失败 {stat['multi'][1]}；"
          f"fact 通过 {stat['fact'][0]} / 失败 {stat['fact'][1]}")

    rows = [json.loads(x) for x in GEN.read_text(encoding="utf-8").splitlines() if x.strip()]
    s12 = json.loads((R / "docs/sft/n336_s12.json").read_text(encoding="utf-8"))["sft"]
    rng = random.Random(130)
    rng.shuffle(s12)
    mix = [{"prompt": r["prompt"], "answer": r["answer"]} for r in rows] + s12[:1200]
    rng.shuffle(mix)
    MIX.write_text(json.dumps({"sft": mix}, ensure_ascii=False), encoding="utf-8")
    print(f"S13：知识 {len(rows)} + replay {min(len(s12),1200)} = {len(mix)} 条 → {MIX.relative_to(R)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
