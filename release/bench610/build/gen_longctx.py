# -*- coding: utf-8 -*-
"""longctx 30 题：自造 2,000–3,500 字材料 + 定位/多跳/拒答。

材料全部虚构（公司、仓库、批次、条款、日志都是随机生成），不引用真实文档。
"""
from __future__ import annotations

import random

DEPOTS = ["北辰仓", "南港仓", "西岭仓", "东湖仓", "云谷仓", "临江仓"]
GOODS = ["冻虾", "牛肉", "蓝莓", "冰淇淋", "预制菜", "三文鱼", "鸡翅", "芒果"]
CODES = ["BX", "NG", "XL", "DH", "YG", "LJ"]


def make_material(seed: int):
    rng = random.Random(seed)
    code = f"{CODES[seed % 6]}-{rng.choice('KQRT')}{rng.randint(10, 99)}{rng.choice('MNP')}"
    rows = []
    for i in range(36):
        d = DEPOTS[i % 6]
        g = GOODS[(i * 3 + seed) % 8]
        temp = round(-25 + rng.random() * 16, 1)
        weight = round(8 + rng.random() * 42, 1)
        batch = f"{code}{chr(65 + (i + seed) % 26)}"
        rows.append(f"| {d} | {g} | {temp} ℃ | {weight} 吨 | {batch} |")
    clauses = [
        "第 1 条 凡北辰冷链所属仓库，货物进出、存放与调拨均按本文件办理。",
        "第 2 条 冷藏货物入库前应核对批次号、温度记录与随货单证。",
        "第 3 条 冷冻品计费以吨位为基数，每吨 18.5 元；涉及跨区调拨时再加收 12%。",
        "第 4 条 温度高于 -18 ℃ 的批次应单独隔离，并在 2 小时内复检。",
        "第 5 条 同一批次连续两次复检不合格的，转入待处理区并通知货主。",
        "第 6 条 出库单须由仓管与复核员双签，夜间作业由值班经理代签。",
        "第 7 条 盘点差异超过 0.3% 的，应在次日 10 点前提交差异说明。",
        "第 8 条 本文件自 2037 年 11 月 1 日起执行，解释权归运营部。",
    ]
    logs = []
    for i in range(18):
        hh = 8 + i % 12
        logs.append(f"2037 年 11 月 {10 + i % 9} 日 {hh} 时 {rng.randint(0, 59)} 分 "
                    f"{DEPOTS[i % 6]} 入库 {GOODS[(i + seed) % 8]} "
                    f"批次 {batch}，温度 {round(-25 + rng.random() * 16, 1)} ℃。")
    text = (
        f"【冷链运营演练材料 {code}】\n"
        f"说明：以下为公司内部演练用虚构材料，人物、仓库、批次、数字均为随机生成。\n\n"
        "一、作业规范\n" + "\n".join(clauses) + "\n\n"
        "二、在库明细\n| 仓库 | 品名 | 温度 | 重量 | 批次 |\n|---|---|---|---|---|\n"
        + "\n".join(rows) + "\n\n"
        "三、值班日志\n" + "\n".join(logs) + "\n\n"
        "四、交接记录\n"
        f"值班经理：林{chr(0x4e00 + seed % 200)}；复核员：周{chr(0x4e00 + (seed * 3) % 200)}。\n"
        "交接结论：本班无重大异常，待处理区有 2 个批次等待复检。\n"
    )
    return text, rows, code


def build():
    items = []
    for i in range(30):
        text, rows, code = make_material(1000 + i)
        # 选一行做定位/多跳
        row = rows[(i * 7) % len(rows)].split("|")
        depot, good, temp, weight, batch = [x.strip() for x in row[1:-1]]
        qid = 91001 + i
        if i < 10:
            q = f"材料中，{depot} 存放的{good}批次号是什么？"
            gold = batch
            check = {"all": [[batch]], "len_max": 120}
        elif i < 20:
            w = float(weight.replace(" 吨", ""))
            fee = round(w * 18.5 * 1.12, 2)
            q = (f"按第 3 条，{depot} 的{good}重 {weight}，跨区调拨，"
                 f"应计费用约几何？精确到分。")
            gold = f"{fee:.2f} 元"
            check = {"all": [[f"{fee:.2f}"], ["元"]], "len_max": 120}
        else:
            q = f"材料中是否给出 2027 年 {depot} 的预算金额？"
            gold = "材料中没有提及 2027 年预算金额。"
            check = {"all": [["材料中"], ["没有", "未提及", "无法确定"]],
                     "not": ["2027 年预算为", "预算金额是", "万元"], "len_max": 120}
        items.append({
            "id": qid, "dim": "longctx", "cls": "定位取值" if i < 10 else ("多跳" if i < 20 else "拒答"),
            "q": text + "\n\n问题：" + q, "want": gold,
            "check": check, "max_tok": 256, "gold": gold,
        })
    return items


if __name__ == "__main__":
    its = build()
    print(len(its), min(len(x["q"]) for x in its), max(len(x["q"]) for x in its))
