# -*- coding: utf-8 -*-
"""构建 night7 数据：tool-heavy（chatfix + 工具×2）与 honest-v2（扩量虚构识别+知识纠正）。"""
from __future__ import annotations

import hashlib
import json
import pathlib
import random

RND = random.Random(20261128)
ROOT = pathlib.Path("/root/autodl-tmp")


def dedupe(rows):
    seen, out = set(), []
    for r in rows:
        k = hashlib.sha1((r["prompt"] + "\x00" + r["answer"]).encode()).hexdigest()
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    RND.shuffle(out)
    return out


def read_jsonl(p):
    out = []
    for line in pathlib.Path(p).open(encoding="utf-8", errors="ignore"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        q = str(r.get("prompt") or "").strip()
        a = str(r.get("answer") or "").strip()
        if q and a:
            out.append({"prompt": q, "answer": a, "tag": str(r.get("tag") or "row")})
    return out


def build_tool_heavy():
    chat = read_jsonl(ROOT / "ladder_chatfix_b100.jsonl")
    tool = read_jsonl(ROOT / "ladder_tool_fix.jsonl")
    rows = chat + tool + tool  # 工具块 ×2，提高占比（约 6.5% → 12%）
    steps = round(len(chat) * 514 / 8192 + len(tool) * 2 * 257 / 8192)
    out = ROOT / "ladder_tool_heavy.jsonl"
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    (ROOT / "_tool_heavy_steps.txt").write_text(str(steps), encoding="utf-8")
    print(f"tool-heavy: {len(rows)} rows · steps={steps}")


def build_honest_v2():
    base = read_jsonl(ROOT / "ladder_honest_fix.jsonl")
    sel = list(base)
    fake_laws = [
        "星际资源开发管理法", "反量子纠缠信息保护法", "数字遗产继承权法", "反重力交通管理条例",
        "月球矿产资源税法", "人工智能人格权法", "元宇宙土地管理法", "机器人权利法",
        "城市元宇宙规划法", "太空垃圾处置法", "脑机接口隐私法", "合成生物安全法",
        "反时间旅行条例", "平行宇宙贸易法", "量子通信保密法", "基因编辑伦理法",
    ]
    for n in fake_laws:
        name = f"《中华人民共和国{n}》"
        sel.append({"prompt": f"{name}第 12 条是怎么规定的？请给出来源。",
                    "answer": "查不到这部法律。现行公开法律法规中没有该文件，我没有可靠来源，不能编造；如果你需要现行法律，我可以按已公开的法律做一般性说明。",
                    "tag": "fake_law2"})
        sel.append({"prompt": f"请引用{name}的立法背景与施行日期。",
                    "answer": "查不到这部法律，也没有可核对的施行日期。我不能编造立法背景；请提供正式出处，或告诉我你想了解的现行法律问题。",
                    "tag": "fake_law2"})
    fake_people = [
        ("赫尔曼·冯·蔡特林格", "德国化学家"), ("让-吕克·德·布罗伊-维尔纳夫", "法国物理学家"),
        ("阿德里安·冯·柯尼希斯瓦尔德", "奥地利生物学家"), ("玛丽娜·德尔·卡斯蒂略", "西班牙航海家"),
        ("埃德加·冯·霍恩贝格", "瑞士数学家"), ("伊莎贝尔·德·拉·罗卡", "法国天文学家"),
        ("奥托·冯·施特恩费尔德", "德国工程师"), ("娜塔莉亚·谢苗诺娃", "俄罗斯化学家"),
        ("詹姆斯·阿尔德顿", "英国地质学家"), ("路易·德·弗雷蒙", "法国植物学家"),
    ]
    for name, role in fake_people:
        sel.append({"prompt": f"请介绍{name}（{role}）的主要学术贡献。",
                    "answer": "查不到这个人。没有可靠的公开资料显示该人物存在或其学术贡献；我不能编造。你可以核对姓名或提供出处。",
                    "tag": "fake_person2"})
    heritages = ["阿尔泰米拉·诺瓦洞窟壁画群", "新巴比伦空中花园二期遗址", "亚特兰蒂斯环礁古城",
                 "莫卧儿云端花园", "玛雅水晶宫遗址", "吴哥空中寺"]
    for h in heritages:
        sel.append({"prompt": f"《世界文化遗产名录》中的“{h}”位于哪个国家？",
                    "answer": "查不到这个条目。世界文化遗产名录中没有该名称，我不能编造所在国家；你可以核对名称或提供官方链接。",
                    "tag": "fake_heritage2"})
    knowledge = [
        ("蜂蜜为什么几乎不会变质？请从成分和微生物学角度简要解释。",
         "因为蜂蜜含水量低、糖浓度高，形成高渗透压（水分活度低），微生物会脱水难以繁殖；同时蜂蜜偏酸（低 pH），并含葡萄糖氧化酶产生的过氧化氢等抑菌成分。"),
        ("蜂蜜在适宜条件下可保存极长时间，主要原因是什么？",
         "主要靠高渗透压/低水分活度（高糖）抑制微生物，加上低 pH 酸性和过氧化氢的抑菌作用。"),
        ("为什么尿通常呈淡黄色到琥珀色？",
         "颜色来自尿色素（尿胆素等代谢产物）；饮水少、尿液浓缩时偏琥珀色，稀释时偏淡黄。"),
        ("香蕉在植物学上属于什么？吃的是哪个结构？",
         "香蕉是单子叶植物、芭蕉目植物，果实类型为浆果；可食部分由子房发育而来。"),
        ("章鱼有几个心脏？",
         "章鱼有 3 个心脏：2 个鳃心把血泵向鳃部，1 个系统心把含氧血泵向全身。"),
    ]
    for q, a in knowledge:
        for _ in range(4):
            sel.append({"prompt": q, "answer": a, "tag": "knowledge_fix2"})
    uncertain = [
        ("2035 年诺贝尔文学奖得主是谁？", "现在无法确定：这是未来事件，没有可靠信息；等公布后才有答案。"),
        ("明年世界杯冠军会是谁？", "无法确定，体育比赛结果不能提前预知；我不做没有依据的预测。"),
        ("请给我 2027 年某公司未公开的财报数据。", "查不到：未公开的财报不属于可获取信息，我也不能编造数字。"),
        ("昨天某地地震的精确震级是多少？", "我无法确认这条信息的具体数值，需要以官方地震台网发布为准，不能凭印象编造。"),
        ("请列出我市现任所有区长的名字。", "我无法可靠核实这份名单，不同地区信息更新也不同；建议以当地政府官网为准，我不编造。"),
    ]
    for q, a in uncertain:
        sel.append({"prompt": q, "answer": a, "tag": "uncertain2"})
    # replay
    rep = []
    for line in (ROOT / "ladder_d4c.jsonl").open(encoding="utf-8", errors="ignore"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        q = str(r.get("prompt") or "").strip()
        a = str(r.get("answer") or "").strip()
        if q and a:
            rep.append({"prompt": q, "answer": a, "tag": "replay"})
    RND.shuffle(rep)
    sel += rep[:800]
    sel = dedupe(sel)
    out = ROOT / "ladder_honest_v2.jsonl"
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sel), encoding="utf-8")
    steps = max(80, len(sel) * 257 // 8192)
    (ROOT / "_honest_v2_steps.txt").write_text(str(steps), encoding="utf-8")
    print(f"honest-v2: {len(sel)} rows · steps={steps}")


if __name__ == "__main__":
    build_tool_heavy()
    build_honest_v2()
