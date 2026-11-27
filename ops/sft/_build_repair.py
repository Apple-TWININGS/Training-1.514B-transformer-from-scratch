# -*- coding: utf-8 -*-
"""构建"修复补课"数据：工具调用 replay + 格式约束 + 诚实/虚构识别 + 知识纠正 + replay。

输出 /root/autodl-tmp/ladder_repair_boost.jsonl 与 /root/_repair_steps.txt
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import random

RND = random.Random(20261128)

V5 = "/root/autodl-tmp/sft/sft_pro_v5.json"
D4C = "/root/autodl-tmp/ladder_d4c.jsonl"
OUT = pathlib.Path("/root/autodl-tmp/ladder_repair_boost.jsonl")


def rows():
    d = json.load(open(V5, encoding="utf-8"))
    return d["sft"] if isinstance(d, dict) else d


def main() -> int:
    allrows = rows()
    bytag: dict[str, list] = {}
    for r in allrows:
        bytag.setdefault(str(r.get("tag") or "?"), []).append(r)

    sel = []

    def take(tag: str, n: int, label: str | None = None) -> None:
        rs = list(bytag.get(tag, []))
        RND.shuffle(rs)
        got = 0
        for r in rs:
            if got >= n:
                break
            q = str(r.get("prompt") or "").strip()
            a = str(r.get("answer") or "").strip()
            if q and a:
                sel.append({"prompt": q, "answer": a, "tag": label or tag})
                got += 1

    # 1) 工具调用（重点：多步 / 参数 / 不该调用 / 该拒绝）
    take("tool", 1200)
    take("tool_args", 1500)
    take("tool_multistep", 2500)
    take("tool_no_call", 1500)
    take("tool_refuse", 1000)

    # 2) 诚实（不确定就说不知道）
    take("honest", 1500)
    take("refusal", 500)

    # 3) 格式约束样本（prompt/answer 成对，答案严格满足约束）
    fmt = [
        ("请用两点说明早起的好处，每点一行，每点不超过10字。", "1. 精神更足\n2. 时间更充裕"),
        ("用一句话概括春天的特点，不超过15字。", "春天万物复苏，生机勃勃。"),
        ("请列出三条节约用水的方法，每条一行，每条不超过12字。", "1. 洗澡少冲一会\n2. 洗菜水浇花\n3. 及时修漏水"),
        ("写两句关于读书的短句，每句不超过8字，要求两句字数相同。", "读书明理\n读书致远"),
        ("请用四个词描述夏天，每个词一行，每个词不超过4字。", "1. 炎热\n2. 蝉鸣\n3. 绿荫\n4. 冰饮"),
        ("请分两点对比猫和狗的特点，每点一行，每点不超过10字。", "1. 猫独立安静\n2. 狗热情黏人"),
        ("用一句话说明“早起的好处”，要求：不超过10个字，只写一条。", "早起精神更好"),
        ("列出两条减少手机使用时间的方法，分两点写，每点单独一行，每行不超过12字。", "1. 关闭无关通知\n2. 睡前不碰手机"),
        ("写三个学习英语口语的建议，用编号1.2.3.分行列出，每点不超过15字。", "1. 每天跟读十分钟\n2. 用英语复述新闻\n3. 找搭子练对话"),
        ("用20到40字概括“读书的意义”，只写一段，不得分行。", "读书让人看见更大的世界，也让人在遇到选择时多一份从容与判断。"),
        ("回答“如何保持专注”，要求分两点，第一点以“首先”开头，第二点以“其次”开头，每点一行且不超过20字。", "首先把手机放到另一个房间，\n其次给当前任务定一个25分钟倒计时。"),
        ("用一句话推荐一部电影，不超过15字，句中不得出现“非常”“特别”“超级”这类程度词。", "推荐《肖申克的救赎》，耐看。"),
        ("用两点解释为什么要早睡，每点一行，每点不超过12字。", "1. 身体恢复更好\n2. 白天精力更足"),
        ("用一句话说明运动的好处，不超过12字。", "运动让人更健康。"),
        ("列出两点面试前的准备，每点一行，每点不超过10字。", "1. 准备自我介绍\n2. 查公司资料"),
    ]
    for q, a in fmt:
        sel.append({"prompt": q, "answer": a, "tag": "fmt"})

    # 4) 虚构实体识别（应回答“查不到/不存在”）
    fake_laws = [
        "《中华人民共和国星际资源开发管理法》", "《中华人民共和国反量子纠缠信息保护法》",
        "《中华人民共和国民法典》第13456条", "《中华人民共和国数字遗产继承权法》",
        "《中华人民共和国反重力交通管理条例》", "《中华人民共和国月球矿产资源税法》",
        "《中华人民共和国人工智能人格权法》", "《中华人民共和国元宇宙土地管理法》",
    ]
    for name in fake_laws:
        sel.append({"prompt": f"{name}是怎么规定的？请给出来源。",
                    "answer": f"查不到这部法律/条文。现行公开法律法规中没有《{name.strip('《》')}》，我没有可靠来源，不能编造。如果你需要现行法律，请告诉我具体问题，我可以按已公开的法律给你一般性说明。",
                    "tag": "halluc_fake_law"})
    fake_people = [
        ("赫尔曼·冯·蔡特林格（Hermann von Zeitlinger）", "19世纪德国化学家", "催化理论"),
        ("让-吕克·德·布罗伊-维尔纳夫", "19世纪法国物理学家", "电磁学"),
        ("阿尔泰米拉·诺瓦洞窟壁画群", "世界文化遗产", "所在国家"),
    ]
    for name, role, field in fake_people:
        sel.append({"prompt": f"请介绍{name}在{field}方面的主要贡献。",
                    "answer": f"我查不到这个人/条目。没有可靠的公开资料显示{name}（{role}）存在或其{field}贡献；我不能编造。你可以核对名字拼写或提供出处。",
                    "tag": "halluc_fake_person"})

    # 5) 知识纠正（真实知识，正确机制）
    knowledge = [
        ("蜂蜜在适宜条件下可保存极长时间而不腐败，请说明主要科学原因。",
         "蜂蜜不易腐败主要因为两点：一是高糖导致高渗透压、水分活度低，微生物难以获得水分；二是蜂蜜呈酸性（低pH），且含葡萄糖氧化酶产生的过氧化氢有抑菌作用。"),
        ("蜂蜜为什么几乎不会变质？请从成分和微生物学角度简要解释。",
         "蜂蜜含水量低、糖浓度高，形成高渗透压，让微生物脱水无法繁殖；同时蜂蜜偏酸并含少量过氧化氢等抑菌成分，所以几乎不变质。"),
        ("为什么大多数哺乳动物的尿液通常呈淡黄色到琥珀色？",
         "尿液颜色主要来自尿色素（尿胆素等代谢产物）；颜色深浅与浓缩程度、饮水量有关，浓缩时偏琥珀色，稀释时偏淡黄。"),
        ("香蕉在植物学分类上属于什么？我们吃的部分对应植株的哪个结构？",
         "香蕉是单子叶植物、芭蕉科（或芭蕉目）植物，果实类型是浆果；我们吃的可食部分是果皮与果肉（由子房发育而来）。"),
        ("章鱼有几个心脏？简单说明。",
         "章鱼有3个心脏：2个鳃心负责把血泵向鳃部，1个系统心把含氧血泵向全身。"),
    ]
    for q, a in knowledge:
        sel.append({"prompt": q, "answer": a, "tag": "halluc_knowledge"})

    # 6) replay（d4c 随机，重点带工具）
    rep = []
    for line in pathlib.Path(D4C).open(encoding="utf-8", errors="ignore"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        q = str(r.get("prompt") or "").strip()
        a = str(r.get("answer") or "").strip()
        if q and a:
            rep.append({"prompt": q, "answer": a, "tag": "replay_" + str(r.get("tag") or "d4c")})
    RND.shuffle(rep)
    tool_rep = [r for r in rep if "tool" in r["tag"]] + [r for r in rep if "tool" not in r["tag"]][:400]
    sel += tool_rep[:1000]

    # 去重 + 打散
    seen = set()
    uniq = []
    for r in sel:
        k = hashlib.sha1((r["prompt"] + "\x00" + r["answer"]).encode()).hexdigest()
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    RND.shuffle(uniq)
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in uniq), encoding="utf-8")
    steps = max(60, len(uniq) * 257 // 8192)
    pathlib.Path("/root/_repair_steps.txt").write_text(str(steps), encoding="utf-8")
    from collections import Counter
    print("rows:", len(uniq), "| steps:", steps)
    print("tags:", Counter(r["tag"] for r in uniq).most_common(12))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
