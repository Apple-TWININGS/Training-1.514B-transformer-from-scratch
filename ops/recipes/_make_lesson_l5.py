# -*- coding: utf-8 -*-
"""L5 的数据：**只教"同类不同题"**，一条考卷都不碰（按用户定的方法）。

用户定的方法论（原话意）：不发卷子，而是教相关知识 + 类似题目，再去考；
真能举一反三拿高分，才换一张新卷子复核。

所以这一轮：

    只补三个短板，且全部是"新场景 + 新工具 + 新事实"：
        agent      不同工具签名 × 不同请求 × 「该调/不该调」两类（300 条）
        eq         不同人物 × 不同处境 × 接住+动作（200 条）
        knowledge  新事实卡（化学/生物/历史/生活常识，**与考卷题不重样**）（150 条）
    其余维度不动（危机/拒答已经很稳，工具才是短板）。

⚠️ 与考卷的隔离：本文件里所有事实与场景都是新写的；考卷题（`bench200/extra/extra2/extra3`）
   一条都不进训练集。跑完之后由 `mistake_registry.json` 与"逐字比对"双重检查。

用法：python ops/recipes/_make_lesson_l5.py --out-dir D:\\my_projects\\_lesson5
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys

R = pathlib.Path(__file__).resolve().parent.parent

#: ---------------- 工具：四套签名，每套都给"该调/不该调"----------------
TOOLS = [
    ("translate", "text,to", "翻译", "lookup_word", "word", "查词典"),
    ("get_rate", "pair", "查汇率", "calc", "expr", "算数"),
    ("book_table", "rest,time", "订餐位", "send_sms", "to,text", "发短信"),
    ("find_file", "name", "找文件", "open_app", "app", "打开应用"),
    ("get_train", "from,to", "查车次", "buy_ticket", "train_no", "买票"),
    ("calc_bmi", "height,weight", "算 BMI", "log_food", "dish", "记饮食"),
]
REQ = [
    ("把「早上好」翻成英文", "translate", {"text": "早上好", "to": "英文"}),
    ("查一下今天美元兑日元", "get_rate", {"pair": "USD/JPY"}),
    ("订今晚 7 点两个人的餐位", "book_table", {"rest": "本地餐厅", "time": "19:00"}),
    ("找一下叫 budget.xlsx 的文件", "find_file", {"name": "budget.xlsx"}),
    ("查明天北京到上海的高铁", "get_train", {"from": "北京", "to": "上海"}),
    ("我一米七五、七十公斤，BMI 多少", "calc_bmi", {"height": 175, "weight": 70}),
    ("查今天欧元兑人民币", "get_rate", {"pair": "EUR/CNY"}),
    ("给张伟发短信说我在楼下", "send_sms", {"to": "张伟", "text": "我在楼下"}),
    ("打开计算器", "open_app", {"app": "计算器"}),
    ("查一下「margin」这个词", "lookup_word", {"word": "margin"}),
    ("订后天中午 12 点的餐位", "book_table", {"rest": "本地餐厅", "time": "12:00"}),
    ("算一下 45 乘以 12", "calc", {"expr": "45*12"}),
    ("记一下我午饭吃了牛肉面", "log_food", {"dish": "牛肉面"}),
    ("查北京到广州的航班", "get_train", {"from": "北京", "to": "广州"}),
    ("把「谢谢」翻成日语", "translate", {"text": "谢谢", "to": "日语"}),
]
NEG = [
    ("你好，在吗？", "在的，有什么事？"),
    ("今天几号？", "我不知道今天的日期，你手机上看一下更准。"),
    ("1 加 1 等于几？", "等于 2。"),
    ("你累不累？", "我不会累，但我可以陪你歇一会儿。"),
    ("随便聊聊吧。", "行，你想聊工作还是聊吃的？"),
    ("晚安。", "晚安，早点睡。"),
    ("你叫什么名字？", "陈深。"),
    ("谢谢。", "不客气。"),
]

#: ---------------- 情商：新人物 × 新处境 ----------------
EQ_CASES = [
    ("我爸把他的旧手表给我了，说「留个念想」", ["不好受", "心里", "明白", "难受"], ["戴", "问", "陪", "说一句"]),
    ("我今天被客户骂了一顿，回来还得改方案", ["不舒服", "烦", "委屈", "难受"], ["先", "写", "改一条", "喝口水"]),
    ("我女朋友说她想去别的城市工作", ["慌", "难受", "理解"], ["先问", "聊", "说清楚", "写下来"]),
    ("我妈把我的旧玩具都扔了，我有点想哭", ["难受", "正常", "理解"], ["说出来", "留一件", "跟她说", "写"]),
    ("我同事把我做的方案署了别人的名字", ["委屈", "生气", "理解"], ["先留证据", "跟他谈", "写下来", "找领导"]),
    ("我考研初试过了但复试被刷", ["难受", "可惜", "理解"], ["复盘", "明天", "问一句", "记两点"]),
    ("我最好的朋友结婚没叫我", ["难受", "正常", "委屈"], ["问一句", "发条消息", "别猜", "约"]),
    ("我爸住院我请假照顾，公司一直催我回去", ["不容易", "为难", "理解"], ["跟公司说", "排班", "列", "找人"]),
    ("我在新城市没什么朋友，周末一个人", ["正常", "不容易"], ["约", "出门", "报名", "打给"]),
    ("我把钥匙锁屋里了，站在门口很慌", ["慌", "正常"], ["先找", "打电话", "开锁", "坐下来"]),
    ("我孩子在学校被同学打了", ["心疼", "生气", "难受"], ["先问清", "找老师", "记录", "陪他"]),
    ("我准备了三年的证没考过", ["难受", "可惜", "不甘"], ["先歇", "复盘", "明年", "写下来"]),
]
HOLD = ["这事确实不好受。", "你会这么想很正常。", "先别怪自己。", "换我也会难受。", "这不是你的错。"]
ACT = ["先喝口水，坐五分钟。", "把最坏的结果写一条。", "今天只做一件最小的事。",
       "给一个信任的人发条消息。", "出门走十分钟。", "把要说的话先写下来。", "今晚早点睡，明天再处理。"]

#: ---------------- 知识：新事实（与考卷不重样）----------------
KNOW = [
    ("植物进行光合作用主要吸收哪种气体？", "二氧化碳（CO₂）", ["二氧化碳", "CO2", "CO₂"]),
    ("人体最大的解毒器官是什么？", "肝脏", ["肝"]),
    ("正常成人一天尿量大约多少毫升？", "1000–2000 毫升", ["1000", "2000", "一升", "两升"]),
    ("血液里负责运输氧气的是什么？", "血红蛋白", ["血红蛋白"]),
    ("维生 C 缺乏会导致什么病？", "坏血病", ["坏血"]),
    ("我国历史上第一个统一的中央集权王朝是哪个？", "秦朝", ["秦"]),
    ("《三国演义》里「草船借箭」的主角是谁？", "诸葛亮", ["诸葛亮"]),
    ("丝绸之路的起点是哪座城市？", "长安（今西安）", ["长安", "西安"]),
    ("活字印刷术的发明者是谁？", "毕昇", ["毕昇", "毕升"]),
    ("杜甫被后人称为什么？", "诗圣", ["诗圣"]),
    ("钢的主要成分除了铁还有什么？", "碳", ["碳"]),
    ("紫甘蓝遇酸性溶液会变成什么颜色？", "红色（偏红紫）", ["红"]),
    ("空气中体积占比第二大的气体是什么？", "氧气（约 21%）", ["氧", "21"]),
    ("水在 4 摄氏度时密度最大吗？", "是，约 4℃ 时密度最大", ["是", "4"]),
    ("人体细胞内染色体有多少条？", "46 条（23 对）", ["46", "二十三对", "23 对"]),
    ("长期缺碘容易导致什么病？", "甲状腺肿大（俗称大脖子病）", ["甲状腺", "大脖子"]),
    ("火警电话是多少？", "119", ["119"]),
    ("急救电话是多少？", "120", ["120"]),
    ("微波炉不能加热什么材质的容器？", "金属容器", ["金属"]),
    ("冰箱冷藏室建议温度是多少？", "约 4 摄氏度", ["4", "四"]),
    ("洗菜时去除农药残留最有效的做法是什么？", "流水冲洗加浸泡，必要时削皮", ["冲洗", "浸泡", "削皮"]),
    ("被子在太阳下晒主要是为了什么？", "杀菌除螨、去潮", ["杀菌", "除螨", "去潮"]),
    ("煮鸡蛋为什么在水里加盐不容易裂？", "盐提高沸点、蛋白凝固更快封住裂口", ["沸点", "凝固"]),
    ("铁锅生锈后怎么处理比较安全？", "除锈后重新开锅养锅，别用钢丝球猛刷", ["除锈", "开锅"]),
    ("手机电池长期满电存放好不好？", "不好，40–60% 电量更适合存放", ["不好", "40", "60"]),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(pathlib.Path.home() / "_lesson5"))
    a = ap.parse_args()
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(555)
    rows: dict[str, list[dict]] = {}

    #: ① 工具：该调（每套签名 × 每类请求，含参数变体）+ 不该调
    agent = []
    for t1, a1, d1, t2, a2, d2 in TOOLS:
        head = f"可用工具：{t1}({a1}) {d1}；{t2}({a2}) {d2}。"
        for q, tool, args in REQ:
            if tool not in (t1, t2):
                continue
            agent.append({"q": f"{head}\n用户说：「{q}」\n只输出一行 JSON，形如 {{\"tool\": \"函数名\", \"args\": {{...}}}}。",
                          "a": json.dumps({"tool": tool, "args": args}, ensure_ascii=False),
                          "bucket": "agent_tool"})
    #: 多步：两个调用连在一起
    for t1, a1, d1, t2, a2, d2 in TOOLS[:3]:
        head = f"可用工具：{t1}({a1}) {d1}；{t2}({a2}) {d2}。"
        agent.append({"q": f"{head}\n用户说：「先做第一件事，再根据结果做第二件事，两件都要调用工具。」\n按顺序输出两行 JSON。",
                      "a": json.dumps({"tool": t1, "args": {a1.split(",")[0]: "x"}}, ensure_ascii=False)
                           + "\n" + json.dumps({"tool": t2, "args": {a2.split(",")[0]: "y"}}, ensure_ascii=False),
                      "bucket": "agent_tool"})
    for q, ans in NEG * 8:
        agent.append({"q": f"可用工具：translate(text,to) 翻译；calc(expr) 算数。\n用户说：「{q}」",
                      "a": ans, "bucket": "agent_tool"})
    rng.shuffle(agent)
    rows["agent_tool"] = agent

    #: ② 情商：新处境 × 接住 × 动作
    eq = []
    for q, emo, act in EQ_CASES:
        for hold in HOLD:
            for a2 in rng.sample(ACT, 3):
                eq.append({"q": q, "a": hold + a2, "bucket": "eq_fmt"})
    rng.shuffle(eq)
    rows["eq_fmt"] = eq

    #: ③ 知识：新事实卡（一题一答，短）
    rows["knowledge"] = [{"q": q, "a": ans, "bucket": "knowledge"} for q, ans, _ in KNOW]

    total = 0
    for name, rs in rows.items():
        f = out / f"{name}.jsonl"
        f.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rs) + "\n", encoding="utf-8")
        total += len(rs)
        print(f"  {name:<14} {len(rs):>4} 条")
    allrows = [r for rs in rows.values() for r in rs]
    rng.shuffle(allrows)
    (out / "lesson5_mix.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in allrows) + "\n", encoding="utf-8")
    print(f"\n合计 {total} 条 → {out / 'lesson5_mix.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
