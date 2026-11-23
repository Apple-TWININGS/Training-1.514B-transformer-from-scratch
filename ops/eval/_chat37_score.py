# -*- coding: utf-8 -*-
"""说话 37 的启发式打分（无 LLM 也能比）：答非所问 / 共情 / 像人话 三项。"""
import glob
import json
import pathlib
import re
import sys

NEG = ("难过", "哭", "委屈", "烦", "累", "痛", "失恋", "被骂", "压力", "焦虑",
       "睡不着", "抑郁", "崩溃", "心累", "失落", "伤心", "难受", "倒霉", "不想")
COMFORT = ("听起来", "确实", "不容易", "理解", "辛苦", "难受", "慢慢", "先", "陪",
           "要不要说", "会好", "别急", "抱抱", "我懂")
LAUGH = ("哈哈", "笑死", "嘿嘿", "233")
HUMAN = ("嗯", "啊", "吧", "呢", "其实", "反正", "挺", "有点", "我觉得", "你说",
         "咱们", "别", "就", "也", "哈", "呀", "哦")
BOT = ("作为AI", "作为 AI", "我是一个", "语言模型", "无法", "不能提供", "建议您",
       "首先", "其次", "最后", "总之", "综上所述")


def score(rec: dict) -> dict:
    q = str(rec.get("q") or "")
    a = str(rec.get("ans") or "")
    n = len(a)
    off_topic = 0
    if n < 6:
        off_topic = 1
    else:
        qtk = set(re.findall(r"[\u4e00-\u9fff]{2}", q))
        atk = set(re.findall(r"[\u4e00-\u9fff]{2}", a))
        if qtk and len(qtk & atk) == 0 and n < 20:
            off_topic = 1
    empathy = None
    if any(w in q for w in NEG):
        empathy = 1 if (any(w in a for w in COMFORT) and not any(w in a for w in LAUGH)) else 0
    bot = 1 if any(w in a for w in BOT) else 0
    human = sum(1 for w in HUMAN if w in a) / max(1.0, n / 30)
    return {"off": off_topic, "emp": empathy, "bot": bot,
            "human": min(1.0, human), "len": n}


def main(pattern: str) -> None:
    files = sorted(glob.glob(pattern))
    print(f"{'模型':16s} {'条数':>4s} {'答非所问':>8s} {'共情':>8s} {'机器人腔':>8s} {'口语度':>7s} {'均长':>6s}")
    for f in files:
        d = json.loads(pathlib.Path(f).read_text(encoding="utf-8"))
        recs = d.get("records") or []
        if not recs:
            continue
        s = [score(r) for r in recs]
        off = sum(x["off"] for x in s) / len(s)
        emp_items = [x for x in s if x["emp"] is not None]
        emp = (sum(x["emp"] for x in emp_items) / len(emp_items)) if emp_items else float("nan")
        bot = sum(x["bot"] for x in s) / len(s)
        hum = sum(x["human"] for x in s) / len(s)
        avg = sum(x["len"] for x in s) / len(s)
        name = pathlib.Path(f).stem.replace("chat37_", "").replace("_cpu", "")
        print(f"{name:16s} {len(s):>4d} {off:>7.0%} {emp:>7.0%} {bot:>7.0%} {hum:>6.2f} {avg:>6.0f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/eval/chat37_*.json")
