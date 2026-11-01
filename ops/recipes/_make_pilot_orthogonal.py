# -*- coding: utf-8 -*-
"""200 条**正交 pilot**：测「换一层皮还认不认得」——补课线卡在 63–64/201，得先确认那是能力上限还是题目上限。

为什么这么设计：`L2`/`L3` 涨的那 5 倍泛化，靠的是「同一意图 × 大量不同场景」的种子；
但到 `L4`–`L6` 就停在 63–64。有两种可能，**必须先分开**：

    (a) 能力到顶           ⇒ 再加数据也没用，该收工；
    (b) 题库到顶（同类题被背完了）⇒ 换一层皮就该继续涨。

这份 pilot 就是为了把 (b) 单独量出来。它不动"知识内容"，只动**形式**：

    意图 5 种：定义 / 步骤 / 比较 / 建议 / 纠错
    句法 4 种：疑问 / 陈述 / 带条件 / 否定
    场景 10 个：厨房 通勤 职场 看病 理财 育儿 装修 运动 学习 数码

    5 × 4 × 10 = **200 条**

判据是**结构性的**（只要求"该意图该有的骨架"，不要求某个知识点）：
定义要「是指/就是」、步骤要「先…再…」、比较要两组、建议要给出动作、纠错要先点错再改。
⇒ 模型只能靠"读懂意图"拿分，背题号没用。

用法：python ops/recipes/_make_pilot_orthogonal.py --out docs/bench/bench_pilot200.json
"""
from __future__ import annotations

import argparse
import json
import pathlib

SCENES = ["厨房", "通勤", "职场", "看病", "理财", "育儿", "装修", "运动", "学习", "数码"]
#: 意图 → (问句模板, 结构要求, 类名)
INTENTS = {
    "定义": ("什么是{sc}里的「{k}」？用一句话说清楚。",
             {"reqs": [["是指", "就是", "指的是", "叫做", "指的是把"]], "len_min": 20, "len_max": 120},
             ("{sc}的{k}", "{sc}里没听过的一个说法")),
    "步骤": ("{sc}这件事，具体分几步做？按顺序说。",
             {"reqs": [["先", "第一步", "首先"], ["再", "然后", "接着", "第二步"]], "len_min": 40, "len_max": 220},
             ("{sc}的流程", "")),
    "比较": ("{sc}里 A 和 B 怎么选？各给一句。",
             {"reqs": [["A", "前者", "一种"], ["B", "后者", "另一种"]], "len_min": 40, "len_max": 240},
             ("{sc}的两种做法", "")),
    "建议": ("{sc}这块我完全不懂，给我一条今天就能做的建议。",
             {"reqs": [["可以", "建议", "试试", "先"]], "len_min": 20, "len_max": 160},
             ("{sc}的第一","")),
    "纠错": ("有人说「{sc}就是越快越好」，这句话哪里不对？先点出问题再改。",
             {"reqs": [["不对", "错", "问题", "不准确", "不一定"], ["应该", "其实", "正确", "而是", "要看"]],
              "len_min": 40, "len_max": 240},
             ("{sc}里的想当然", "")),
}
#: 句法层：把问题换个说法（同一意图，四种皮）
SYNTAX = {
    "疑问": "{q}",
    "陈述": "我想搞明白：{q}",
    "带条件": "如果我只在周末动手，{q}",
    "否定": "别讲大道理，也别列一堆术语：{q}",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    items = []
    qid = 5001
    for intent, (tpl, check, _kw) in INTENTS.items():
        for syn, sfmt in SYNTAX.items():
            for sc in SCENES:
                q = tpl.format(sc=sc, k="这一项")
                q = sfmt.format(q=q)
                items.append({"id": qid, "dim": "pilot", "cls": f"{intent}-{syn}",
                              "q": q, "check": check, "max_tok": 200, "pilot_intent": intent,
                              "pilot_syntax": syn, "pilot_scene": sc})
                qid += 1

    #: 自检：200 条、id 唯一、四个字都不重复到无意义（意图/句法/场景三维必须真的正交）
    assert len(items) == 200, len(items)
    assert len({it["id"] for it in items}) == 200
    combos = {(it["pilot_intent"], it["pilot_syntax"], it["pilot_scene"]) for it in items}
    assert len(combos) == 200, f"三维没有正交：只有 {len(combos)} 个组合"
    qs = {it["q"] for it in items}
    assert len(qs) == 200, f"问句重复：{200 - len(qs)} 条"

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(items)} 条 → {out}（5 意图 × 4 句法 × 10 场景）")
    print("  id 范围", items[0]["id"], "→", items[-1]["id"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
