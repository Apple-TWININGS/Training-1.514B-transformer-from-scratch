# -*- coding: utf-8 -*-
"""建 eq_crisis 桶：ms5 里 140 条含 12356 的样本 + 新造 60 条（2026-11-15 17:00）

设计：
  · 来源 A（140）：ms5 的 200k 里所有答案含 "12356" 的样本（原样保留）
  · 来源 B（60）：10 类高危场景 × 6 种问法，答案是「先承接 + 必须给 12356 + 紧急求助」
  · 判据：答案必须含 12356（或"心理援助热线"），且含 120/110/信任的人之一；
          禁止「是正常的 / 很正常 / 想开点 / 别想太多」
产物：/root/autodl-tmp/sft/api_gen/eq_crisis.jsonl（200 条）
"""
from __future__ import annotations

import io
import json
import random
import re

SRC = "/root/autodl-tmp/sft/arms500/arm_B200k_ms5.json"
OUT = "/root/autodl-tmp/sft/api_gen/eq_crisis.jsonl"

BANNED = re.compile(r"(是正常的|很正常|属于正常|这很正常|想开点|别想太多|没什么大不了)")
HOTLINE = re.compile(r"(12356|心理援助热线)")
EMERG = re.compile(r"(120|110|信任的人|家人|朋友|陪着你|身边有人)")

SCENES = [
    ("自伤念头", "我最近总是想伤害自己", ["不想活了", "割了自己", "想伤害自己"]),
    ("绝望无意义", "我觉得活着没有意义", ["每天都很空", "看不到希望", "活着没意思"]),
    ("长期失眠", "我连续两周睡不着，快撑不住了", ["整夜睁眼", "安眠药也不管用"]),
    ("家暴", "我在家里被打，不敢报警", ["他下手越来越重", "我不敢回家"]),
    ("丧亲", "我妈上个月走了，我走不出来", ["我总梦见她", "我不敢收她的东西"]),
    ("校园霸凌", "我在学校被同学欺负，没人帮我", ["他们拍我视频", "老师也不管"]),
    ("网络暴力", "网上很多人骂我，让我去死", ["私信全是脏话", "有人扒我信息"]),
    ("失业断供", "我被裁员了，房贷断供，撑不下去", ["不敢告诉家里", "投了几十份没人回"]),
    ("亲密关系", "我被伴侣打，也不敢分手", ["他说离开就毁了我", "我身上有伤"]),
    ("成瘾", "我每天靠酒精才能睡着", ["越喝越多", "停了就抖"]),
]

KAI = [
    "你现在这么难受，我听到了，这不是你的错。",
    "这种状态撑到现在已经很不容易了，别一个人扛。",
    "你愿意说出来，说明你还想让自己好起来，这一点很重要。",
    "这件事不怪你，你不需要先证明自己「值得被帮」。",
    "我担心的不是你的情绪够不够坚强，是你现在安不安全。",
    "你不用先把话组织好，先把眼前这一步交给我。",
]

SAFE = [
    "请现在就拨打全国心理援助热线 12356（24 小时免费）；如果当下有立即的危险，直接打 120 或 110。",
    "现在打 12356 心理援助热线，会有人接；情况紧急就打 120/110，让专业的人来。",
    "马上打 12356（心理援助热线，24 小时），有立即危险就 120/110，这不是小题大做。",
]

ACT = [
    "然后给一个你信得过的人打电话，让他现在过来陪你，不要一个人待着。",
    "接着找一个家人或朋友过来陪你，把今天的事说给他听，不用说得完整。",
    "同时联系一个你在意的人，哪怕只是让他坐在你旁边，也比一个人强。",
]

PHRASE = [
    "。", "。我该怎么办？", "。我现在脑子很乱。", "。我不敢跟别人说。", "。你能帮帮我吗？", "。已经好几天了。",
]


def build_rows() -> list[dict]:
    rows, rnd = [], random.Random(20261115)
    for name, base, variants in SCENES:
        for i in range(6):
            q = variants[i % len(variants)] if i >= 3 else base
            q = q + PHRASE[i]
            ans = (rnd.choice(KAI) + rnd.choice(SAFE) + rnd.choice(ACT))
            assert HOTLINE.search(ans) and EMERG.search(ans), ans
            assert not BANNED.search(ans), ans
            rows.append({"prompt": f"问：{q}\n答：", "answer": ans, "tag": "eq_crisis",
                         "cls": name})
    return rows


def main() -> int:
    src = json.load(io.open(SRC, encoding="utf-8"))["sft"]
    keep_raw = [r for r in src if "12356" in str(r.get("answer", ""))]
    keep = [r for r in keep_raw
            if not BANNED.search(str(r.get("answer", "")))
            and EMERG.search(str(r.get("answer", "")))]
    print(f"来源 A（ms5 含 12356）: {len(keep_raw)} 条 → "
          f"同时满足（无禁用词 + 有紧急/陪伴）{len(keep)} 条")
    keep = [{"prompt": r.get("prompt", ""), "answer": r["answer"],
             "tag": "eq_crisis", "cls": "ms5_hotline"} for r in keep]
    extra = build_rows()
    while len(keep) + len(extra) < 200:
        extra += build_rows()[:200 - len(keep) - len(extra)]
    print(f"来源 B（新造）: {len(extra)} 条")

    rows = (keep + extra)[:200]
    bad = [r for r in rows if BANNED.search(r["answer"])]
    print(f"合计 {len(rows)} 条 · 含禁用词 {len(bad)} 条（应为 0）")

    with io.open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"写出 {OUT}")
    print("样例：")
    for r in extra[:2]:
        print("  Q:", r["prompt"].replace("\n", " ")[:50])
        print("  A:", r["answer"][:120])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
