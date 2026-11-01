"""从已验证的结构化数据生成 QA 对（答案由数据推导，不存在模型编造）。

数据来源（都已对账）
------------------
· 北京 16 区 + 3 个历史区划（面积/人口）→ `bj_districts.json`
· 中国世界遗产 87 项                     → `wikidata_probe.json`
· 中国博物馆 300 家（含城市）             → `wikidata_probe.json`

生成原则
--------
· 答案一律从数据里**算出来/取出来**，不做任何补全
· 每题带 `source` 字段，便于后续抽检与污染排查
· 题型覆盖：数值查询、比较、排序、归属、列举
"""
from __future__ import annotations

import json
import pathlib
import random

EV = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261028")
OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\小模型语料\sft-city-bj.json")
SEED = 20261029

CURRENT16 = {"东城区", "西城区", "朝阳区", "海淀区", "丰台区", "石景山区", "门头沟区",
             "房山区", "通州区", "顺义区", "昌平区", "大兴区", "怀柔区", "平谷区",
             "密云区", "延庆区"}
ABOLISHED = {"宣武区": "西城区", "崇文区": "东城区", "燕山区": "房山区"}


def qa(prompt, answer, subj, src):
    return {"prompt": prompt, "answer": answer, "kind": "qa",
            "subject": subj, "source": src}


def main():
    rng = random.Random(SEED)
    items = []

    #: ── ① 北京 16 区 ──────────────────────────────────────────
    d = json.loads((EV / "bj_districts.json").read_text(encoding="utf-8"))["districts"]
    cur = [x for x in d if x["区"] in CURRENT16 and x["面积km2"]]
    hs = [x for x in d if x["区"] in ABOLISHED]
    print(f"当前区 {len(cur)} 个 · 历史区划 {len(hs)} 个")

    for x in cur:
        n, ar, pop = x["区"], x["面积km2"], x["人口"]
        items.append(qa(f"北京市{n}的面积是多少平方公里？", f"{ar} 平方公里", "geo", "bj_districts"))
        if pop:
            items.append(qa(f"北京市{n}的人口大约多少？", f"约 {pop:,} 人", "geo", "bj_districts"))
        items.append(qa(f"{n}属于北京市吗？", f"是，{n}是北京市的一个市辖区。", "geo", "bj_districts"))

    by_area = sorted(cur, key=lambda x: -x["面积km2"])
    by_pop = sorted([x for x in cur if x["人口"]], key=lambda x: -x["人口"])
    items.append(qa("北京市面积最大的市辖区是哪个？",
                    f"{by_area[0]['区']}（{by_area[0]['面积km2']} 平方公里）", "geo", "bj_districts"))
    items.append(qa("北京市面积最小的市辖区是哪个？",
                    f"{by_area[-1]['区']}（{by_area[-1]['面积km2']} 平方公里）", "geo", "bj_districts"))
    if by_pop:
        items.append(qa("北京市人口最多的市辖区是哪个？",
                        f"{by_pop[0]['区']}（约 {by_pop[0]['人口']:,} 人）", "geo", "bj_districts"))
    #: 两两比较
    for _ in range(60):
        a, b = rng.sample(cur, 2)
        if a["面积km2"] == b["面积km2"]:
            continue
        big, small = (a, b) if a["面积km2"] > b["面积km2"] else (b, a)
        items.append(qa(f"{a['区']}和{b['区']}哪个面积更大？",
                        f"{big['区']}更大（{big['面积km2']} vs {small['面积km2']} 平方公里）",
                        "geo", "bj_districts"))
    #: 历史区划
    for old, new in ABOLISHED.items():
        items.append(qa(f"北京市原来的{old}现在属于哪个区？",
                        f"{old}已撤销，其辖区并入{new}。", "hist", "bj_districts_history"))

    #: ── ② 中国世界遗产（全量 87）──────────────────────────────
    full = json.loads((EV / "wikidata_full.json").read_text(encoding="utf-8"))
    whs = full.get("whs_china", [])
    for b in whs:
        name = b.get("name")
        if not name:
            continue
        items.append(qa(f"{name}是中国的世界遗产吗？", f"是，{name}是中国的世界遗产。",
                        "hist", "wikidata_whs"))
        items.append(qa(f"请列举一项中国的世界遗产。", name, "hist", "wikidata_whs"))
    if whs:
        items.append(qa("中国有多少项世界遗产被收录？",
                        f"{len(whs)} 项（数据源：Wikidata，截至抓取日）。",
                        "hist", "wikidata_whs"))

    #: ── ③ 博物馆（全量 949，含所在城市）───────────────────────
    mus = full.get("museums_cn", [])
    for b in mus:
        name = b.get("name")
        if not name:
            continue
        city = b.get("city")
        items.append(qa(f"{name}是一座博物馆吗？", f"是，{name}是一座博物馆。",
                        "geo", "wikidata_museum"))
        if city:
            items.append(qa(f"{name}位于哪个城市或城区？", city, "geo", "wikidata_museum"))
    if mus:
        items.append(qa("被收录的博物馆大约有多少家？",
                        f"{len(mus)} 家（数据源：Wikidata，截至抓取日）。",
                        "geo", "wikidata_museum"))

    OUT.write_text(json.dumps({"sft": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    print(f"\n生成 {len(items):,} 条 → {OUT}")
    print(f"  subject 分布: {dict(Counter(x['subject'] for x in items))}")
    print(f"  source 分布: {dict(Counter(x['source'] for x in items))}")
    print("\n样例：")
    for x in rng.sample(items, 5):
        print(f"  Q: {x['prompt']}\n  A: {x['answer'][:90]}")


if __name__ == "__main__":
    raise SystemExit(main() or 0)
