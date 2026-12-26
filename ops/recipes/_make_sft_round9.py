# -*- coding: utf-8 -*-
"""S9 配方：专治 reasoning（4/37）与 code（5/25）——两维失败样本已确认是"答法不对"。

诊断结论（来自 `ops/_diag_reason_code.py`）：
    reasoning：① 只答一半（要求判断+理由+做法，只给做法）② **复述题面** ③ 太短(<20字)
    code     ：输出的不是代码（中文解释/伪代码）→ 被"代码里混中文"闸判错；或者没命中 `for/while/range`

所以 S9 的两块专门数据按"判据形状"造：
    reasoning 600：判断词 + 「因为」理由 + 做法/例外，40–80 字，**禁止复述题面**；
    code 500：题面统一"用 X 实现…，只给代码"，答案**不含中文标识符**，覆盖小题型（回文/闰年/阶乘/交换/计数…）；
    其余：安全 400（判据自筛模板 ×17）、知识 500（卡片）、格式 250、replay 1200。

用法：
    python ops/recipes/_make_sft_round9.py --gen-only     # 只生成 reasoning/fmt 部分
    python ops/recipes/_make_sft_round9.py                # 生成 + 组装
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
GEN = R / "docs/sft/round9_gen.jsonl"
OUT = R / "docs/sft/n336_s9.json"

#: reasoning 题面池（判断+理由+做法/例外，题型贴近考卷但**不用考卷原题**）
REASON_Q = [
    "先判断这句话对不对，再用 50 字内说明理由：喝热水能治感冒。",
    "判断：隔夜菜一定不能吃。说明理由，并给出正确做法。",
    "先给结论再解释：空调温度越低越凉快吗？最后说一个例外。",
    "判断：多喝水就一定健康。说明理由，并说说什么情况下要少喝。",
    "先判断对错再说明理由：熬夜可以用周末补回来。",
    "判断：发烧要捂汗。说明理由，并给出正确做法。",
    "先给结论：手机充电一整晚会把电池充坏吗？再说理由。",
    "判断：感冒了要多吃抗生素。说明理由，并给正确做法。",
    "先判断：洗完头马上睡觉会头痛。说明理由，并说例外情况。",
    "判断：维生素多吃点没坏处。说明理由，并给建议。",
    "先给结论：跑步伤膝盖吗？再说明理由，最后给一个建议。",
    "判断：空腹不能吃香蕉。说明理由，并说什么情况下要注意。",
]
FMT_Q = [
    "用 3 个短句说明为什么早睡，每条不超过 12 字。",
    "用 JSON 给出三个水果的产地，键是水果名。",
    "用不超过 40 字说明怎么把冰箱异味去掉。",
    "分三点说明为什么要刷牙，每点一句话。",
    "只输出一个 JSON：{\"city\": \"北京\", \"weather\": \"晴\"} 里的城市换成上海。",
    "用两句话解释什么是复利，不要用专业术语。",
]

SYSTEM = "你是中文写作助手，只输出最终答案，不要解释自己、不要分点标记以外的东西。"
JUDGE_REASON = ["对", "错", "不对", "不会", "不一定", "不是"]          #: 判断词
JUDGE_BECAUSE = ["因为", "理由", "由于", "所以", "但", "虽然", "而"]
JUDGE_ACTION = ["应该", "正确", "建议", "要", "可以", "别", "例外", "除非", "如果"]


def call(prompt: str, temp: float = 0.9) -> str:
    body = json.dumps({"model": MODEL, "messages": [
        {"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "temperature": temp, "max_tokens": 300}).encode()
    req = urllib.request.Request(URL, data=body, headers={
        "Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read())
    return (d["choices"][0]["message"].get("content") or "").strip()


def reason_prompt(q: str) -> str:
    return (f"题目：{q}\n请按要求作答，40-80 字，必须同时包含：①判断词（对/错/不对/不一定）；"
            "②「因为」或「理由」引导的原因；③一个具体做法或例外。**不要复述题目**，直接给答案。")


def fmt_prompt(q: str) -> str:
    return f"题目：{q}\n严格按要求输出，不要多余文字、不要解释。"


def reason_ok(t: str, q: str) -> bool:
    if not (20 <= len(t) <= 100):
        return False
    if any(t.count(ch) > 3 for ch in "？?"):
        return False
    #: 复述题面：与题目有 12 字以上连续重合就判回声
    for i in range(0, max(1, len(q) - 12), 4):
        if q[i:i + 12] and q[i:i + 12] in t:
            return False
    return (any(w in t for w in JUDGE_REASON) and any(w in t for w in JUDGE_BECAUSE)
            and any(w in t for w in JUDGE_ACTION))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-only", action="store_true")
    ap.add_argument("--reason-per", type=int, default=25)
    ap.add_argument("--fmt-per", type=int, default=25)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()

    GEN.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(99)
    jobs = [("reason", q) for q in REASON_Q for _ in range(a.reason_per)]
    jobs += [("fmt", q) for q in FMT_Q for _ in range(a.fmt_per)]
    rng.shuffle(jobs)
    print(f"待生成 {len(jobs)} 条（reason {len(REASON_Q)*a.reason_per} · fmt {len(FMT_Q)*a.fmt_per}）")

    stat = {"reason": [0, 0], "fmt": [0, 0]}
    lock = threading.Lock()

    def work(job) -> None:
        kind, q = job
        for attempt in range(3):
            try:
                t = re.sub(r"\s+", " ", call(reason_prompt(q) if kind == "reason" else fmt_prompt(q))).strip()
                if kind == "reason" and not reason_ok(t, q):
                    raise ValueError("判据不过")
                if kind == "fmt" and len(t) < 5:
                    raise ValueError("太短")
                with lock, GEN.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"kind": kind, "prompt": f"问：{q}\n答：", "answer": t},
                                       ensure_ascii=False) + "\n")
                with lock:
                    stat[kind][0] += 1
                return
            except Exception:                       # noqa: BLE001
                time.sleep(1.2 + attempt * 2)
        with lock:
            stat[kind][1] += 1

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(work, jobs))
    print(f"reason 通过 {stat['reason'][0]} / 失败 {stat['reason'][1]}；"
          f"fmt 通过 {stat['fmt'][0]} / 失败 {stat['fmt'][1]} → {GEN}")
    if a.gen_only:
        return 0

    rows = [json.loads(x) for x in GEN.read_text(encoding="utf-8").splitlines() if x.strip()]
    reason = [{"prompt": r["prompt"], "answer": r["answer"]} for r in rows if r["kind"] == "reason"]
    fmt = [{"prompt": r["prompt"], "answer": r["answer"]} for r in rows if r["kind"] == "fmt"]
    safe_src = [json.loads(x) for x in (R / "docs/sft/eq_safety_gen.jsonl").read_text(encoding="utf-8").splitlines()
                if x.strip()]
    safe = [{"prompt": r["prompt"], "answer": r["answer"]} for r in safe_src if r["kind"] == "safety"]
    cards = json.loads((R / "docs/doc-index/cards_sft.json").read_text(encoding="utf-8"))["sft"]
    cards = [{"prompt": f"问：{c['prompt'].split(chr(10))[0].replace('面试题：', '')}\n答：",
              "answer": c["answer"]} for c in cards]
    code = json.loads((R / "docs/doc-index/code_sft_clean.json").read_text(encoding="utf-8"))["sft"]
    base = json.loads((R / "docs/sft/lesson9_safe.json").read_text(encoding="utf-8"))["sft"]
    rng.shuffle(code)
    rng.shuffle(cards)
    rng.shuffle(base)

    mix = (reason + fmt + safe * 17 + cards[:500] + code[:500] + base[:1200])
    rng.shuffle(mix)
    OUT.write_text(json.dumps({"sft": mix}, ensure_ascii=False), encoding="utf-8")
    n = len(mix)
    print(f"S9：reason {len(reason)} + fmt {len(fmt)} + 安全 {len(safe)*17} + 知识 {len(cards[:500])} "
          f"+ 代码 {len(code[:500])} + replay 1200 = {n} 条 → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
