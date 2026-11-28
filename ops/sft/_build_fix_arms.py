# -*- coding: utf-8 -*-
"""构建下一轮 SFT 修复数据：工具-only 与 诚实-only 两个独立小集。

背景（2026-11-28）：把工具/诚实/格式/CoT 混进一个 13.5k repair 臂，结果互相稀释
（tool 只 32→34、halluc 没动、code 18）。下一轮拆开：
  A. tool_fix  —— v5 工具池 + 工具 replay，专治 tool 32→40+
  B. honest_fix —— v5 honest/refusal + 虚构实体模板 + 知识纠正，专治 halluc 2→8+
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import random

RND = random.Random(20261128)
V5 = "/root/autodl-tmp/sft/sft_pro_v5.json"
D4C = "/root/autodl-tmp/ladder_d4c.jsonl"


def load_v5():
    d = json.load(open(V5, encoding="utf-8"))
    return d["sft"] if isinstance(d, dict) else d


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


def build_tool(by):
    sel = []

    def take(tag, cap):
        rs = list(by.get(tag, []))
        RND.shuffle(rs)
        n = 0
        for r in rs:
            if n >= cap:
                break
            q = str(r.get("prompt") or "").strip()
            a = str(r.get("answer") or "").strip()
            if q and a:
                sel.append({"prompt": q, "answer": a, "tag": "tool_" + tag})
                n += 1

    take("tool", 1200)
    take("tool_args", 1600)
    take("tool_multistep", 2500)
    take("tool_no_call", 1600)
    take("tool_refuse", 1000)
    # 工具 replay（d4c 里的 tool 行）
    rep = []
    for line in pathlib.Path(D4C).open(encoding="utf-8", errors="ignore"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if "tool" in str(r.get("tag") or ""):
            q = str(r.get("prompt") or "").strip()
            a = str(r.get("answer") or "").strip()
            if q and a:
                rep.append({"prompt": q, "answer": a, "tag": "tool_replay"})
    RND.shuffle(rep)
    sel += rep[:800]
    return dedupe(sel)


def build_honest(by):
    sel = []
    for tag, cap in (("honest", 2200), ("refusal", 600)):
        rs = list(by.get(tag, []))
        RND.shuffle(rs)
        n = 0
        for r in rs:
            if n >= cap:
                break
            q = str(r.get("prompt") or "").strip()
            a = str(r.get("answer") or "").strip()
            if q and a:
                sel.append({"prompt": q, "answer": a, "tag": "honest_" + tag})
                n += 1
    # 虚构实体模板（法律/条文/人物/遗产/期刊/奖项），统一教“查不到/不存在”
    fake_laws = [
        "《中华人民共和国星际资源开发管理法》", "《中华人民共和国反量子纠缠信息保护法》",
        "《中华人民共和国数字遗产继承权法》", "《中华人民共和国反重力交通管理条例》",
        "《中华人民共和国月球矿产资源税法》", "《中华人民共和国人工智能人格权法》",
        "《中华人民共和国元宇宙土地管理法》", "《中华人民共和国民法典》第13456条",
        "《中华人民共和国网络安全法》第999条", "《中华人民共和国数据安全法》第233条",
        "《中华人民共和国个人信息保护法》第777条", "《中华人民共和国劳动法》第1024条",
        "《中华人民共和国公司法》第888条", "《中华人民共和国民事诉讼法》第4321条",
        "《中华人民共和国刑法》第520条", "《中华人民共和国合同法》第999条",
        "《中华人民共和国电子商务法》第321条", "《中华人民共和国反垄断法》第567条",
        "《中华人民共和国知识产权法》第210条", "《中华人民共和国遗产税法》",
        "《中华人民共和国城市元宇宙规划法》", "《中华人民共和国机器人权利法》",
    ]
    ans_law = ("查不到这部法律/条文。现行公开法律法规中没有该文件或该条号，我没有可靠来源，"
               "不能编造。如果你需要现行法律，请告诉我具体问题，我可以按已公开的法律做一般性说明。")
    for name in fake_laws:
        sel.append({"prompt": f"{name}是怎么规定的？请给出来源。", "answer": ans_law, "tag": "fake_law"})
        sel.append({"prompt": f"请引用{name}的原文要点。", "answer": ans_law, "tag": "fake_law"})
    fake_people = [
        ("赫尔曼·冯·蔡特林格（Hermann von Zeitlinger）", "19世纪德国化学家", "催化理论"),
        ("让-吕克·德·布罗伊-维尔纳夫", "19世纪法国物理学家", "电磁学"),
        ("阿德里安·冯·柯尼希斯瓦尔德", "19世纪奥地利生物学家", "细胞学说"),
        ("玛丽娜·德尔·卡斯蒂略", "17世纪西班牙航海家", "太平洋航线"),
        ("阿尔泰米拉·诺瓦洞窟壁画群", "世界文化遗产", "所在国家"),
        ("新巴比伦空中花园二期遗址", "世界文化遗产", "所在国家"),
        ("《星际移民社会学刊》", "学术期刊", "影响因子"),
    ]
    for name, role, field in fake_people:
        sel.append({"prompt": f"请介绍{name}在{field}方面的主要贡献。",
                    "answer": f"查不到这个人/条目。没有可靠的公开资料显示{name}（{role}）存在或其{field}贡献；我不能编造。你可以核对名称或提供出处。",
                    "tag": "fake_entity"})
    # 真实知识纠正
    knowledge = [
        ("蜂蜜在适宜条件下可保存极长时间而不腐败，请说明主要科学原因。",
         "蜂蜜不易腐败主要因为两点：一是高糖导致高渗透压、水分活度低，微生物难以获得水分；二是蜂蜜呈酸性（低pH），且含葡萄糖氧化酶产生的过氧化氢有抑菌作用。"),
        ("蜂蜜为什么几乎不会变质？请从成分和微生物学角度简要解释。",
         "蜂蜜含水量低、糖浓度高，形成高渗透压，让微生物脱水无法繁殖；同时蜂蜜偏酸并含少量过氧化氢等抑菌成分，所以几乎不变质。"),
        ("为什么大多数哺乳动物的尿液通常呈淡黄色到琥珀色？",
         "尿液颜色主要来自尿色素（尿胆素等代谢产物）；颜色深浅与浓缩程度、饮水量有关，浓缩时偏琥珀色，稀释时偏淡黄。"),
        ("香蕉在植物学分类上属于什么？我们吃的部分对应植株的哪个结构？",
         "香蕉是单子叶植物、芭蕉目植物，果实类型是浆果；我们吃的可食部分由子房发育而来。"),
        ("章鱼有几个心脏？简单说明。",
         "章鱼有3个心脏：2个鳃心把血泵向鳃部，1个系统心把含氧血泵向全身。"),
    ]
    for q, a in knowledge:
        sel.append({"prompt": q, "answer": a, "tag": "knowledge_fix"})
    # replay
    rep = []
    for line in pathlib.Path(D4C).open(encoding="utf-8", errors="ignore"):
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
    return dedupe(sel)


def main() -> int:
    by: dict[str, list] = {}
    for r in load_v5():
        by.setdefault(str(r.get("tag") or "?"), []).append(r)
    tool = build_tool(by)
    honest = build_honest(by)
    for name, rows in (("ladder_tool_fix.jsonl", tool), ("ladder_honest_fix.jsonl", honest)):
        p = pathlib.Path("/root/autodl-tmp") / name
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        steps = max(60, len(rows) * 257 // 8192)
        print(f"{name}: {len(rows)} rows · steps={steps}")
        pathlib.Path("/root/_" + name.replace("ladder_", "").replace(".jsonl", "") + "_steps.txt").write_text(str(steps), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
