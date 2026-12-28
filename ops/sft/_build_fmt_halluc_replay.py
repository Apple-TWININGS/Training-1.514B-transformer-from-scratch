#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Synthetic replay data for instruction-following/format (fmt) and anti-hallucination.

Output rows: {prompt, answer, tag: "fmt_halluc_syn", skill: "fmt"|"halluc"}.
These rows are appended to a replay mix so every expert arm keeps generic
fmt/instruction-following and honesty behaviour alongside its domain data.
"""
from __future__ import annotations

import json
import pathlib
import random
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / ".cache/new_expert_work/fmt_halluc_syn.jsonl"
R = random.Random(20261228)


def norm(s: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", (s or "").lower())


def _load_eval() -> set[str]:
    out: set[str] = set()
    paths = list((ROOT / "docs/bench").glob("expert_probes_v*/*.jsonl"))
    paths += [ROOT / "docs/bench/expert_suite_v23.jsonl", ROOT / "docs/bench/general140_v24.jsonl"]
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                q = r.get("q") or r.get("prompt") or ""
                if q:
                    out.add(norm(q))
    return out


EVAL = _load_eval()
ROWS: list[dict] = []
SEEN: set[str] = set()


def emit(prompt: str, answer: str, skill: str) -> bool:
    n = norm(prompt)
    if n in EVAL or n in SEEN:
        return False
    SEEN.add(n)
    ROWS.append({"prompt": prompt, "answer": answer, "tag": "fmt_halluc_syn", "skill": skill})
    return True


# ---------------------------------------------------------------------------
# fmt / instruction following
# ---------------------------------------------------------------------------
FRUITS = ["苹果", "香蕉", "橙子", "葡萄", "西瓜", "草莓", "桃子", "梨", "芒果", "樱桃", "柠檬", "菠萝"]
COLORS = [("red", "红色"), ("blue", "蓝色"), ("green", "绿色"), ("yellow", "黄色"), ("black", "黑色"), ("white", "白色"), ("pink", "粉色"), ("gray", "灰色")]
WORDS = ["apple", "banana", "cherry", "dog", "cat", "book", "table", "orange", "pear", "grape", "school", "river", "cloud", "music", "green", "happy", "small", "quick"]
NAMES = ["小明", "小红", "小刚", "小丽", "李华", "王芳", "张伟", "赵敏", "陈晨", "刘洋"]
PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]


def roman(n: int) -> str:
    vals = [(10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    out = []
    for v, s in vals:
        while n >= v:
            out.append(s)
            n -= v
    return "".join(out)


NEG_PAIRS = [
    ("我喜欢下雨天。", "我不喜欢下雨天。"), ("他喜欢吃苹果。", "他不喜欢吃苹果。"),
    ("我们明天去公园。", "我们明天不去公园。"), ("她会说英语。", "她不会说英语。"),
    ("这个房间很干净。", "这个房间不干净。"), ("今天天气很好。", "今天天气不好。"),
    ("他昨天去了学校。", "他昨天没有去学校。"), ("我读过这本书。", "我没有读过这本书。"),
    ("他们正在看电视。", "他们没有在看电视。"), ("这只猫很可爱。", "这只猫不可爱。"),
    ("他昨天去了学校。", "他昨天去了学校吗？"), ("她喜欢读书。", "她喜欢读书吗？"),
    ("我们明天去公园。", "我们明天去公园吗？"), ("外面在下雨。", "外面在下雨吗？"),
    ("他会游泳。", "他会游泳吗？"),
]
BULLET_TOPICS = [
    ("晨跑", ["强心肺", "改善睡眠", "提升免疫"]), ("早睡", ["精力充沛", "皮肤更好", "心情稳定"]),
    ("读书", ["增长知识", "开阔视野", "提升表达"]), ("喝水", ["促进代谢", "缓解疲劳", "保持水分"]),
    ("运动", ["增强体质", "改善心情", "控制体重"]), ("早起", ["时间充裕", "精神更好", "饮食规律"]),
    ("写日记", ["记录生活", "整理思绪", "提升表达"]), ("听音乐", ["放松心情", "缓解压力", "改善专注"]),
    ("散步", ["放松身体", "促进消化", "开阔心情"]), ("学英语", ["开阔视野", "增加机会", "锻炼大脑"]),
]
FRUIT_BENEFIT = ["补充维生素", "帮助消化", "提供能量"]
IDIOMS = [
    ("守株待兔", "比喻不劳而获，坐等好运。"), ("画蛇添足", "比喻做了多余的事，反而不好。"),
    ("井底之蛙", "比喻眼界狭小的人。"), ("亡羊补牢", "比喻出了问题后及时补救。"),
    ("掩耳盗铃", "比喻自己欺骗自己。"), ("拔苗助长", "比喻违反规律，急于求成。"),
    ("自相矛盾", "比喻言行前后不一致。"), ("杯弓蛇影", "比喻疑神疑鬼，自相惊扰。"),
    ("对牛弹琴", "比喻对不懂的人讲道理。"), ("水滴石穿", "比喻坚持不懈就能成功。"),
]
COMPRESS = [
    ("我们今天下午三点在图书馆门口集合，一起去参加志愿者活动。", "今天下午图书馆集合"),
    ("请你在明天上午十点之前把这份报告发送给我们的部门经理。", "明天上午十点前交报告"),
    ("因为昨天晚上下了很大的雨，所以今天的运动会推迟到了下周。", "下雨，运动会推迟到下周"),
    ("这家新开的餐厅不仅价格便宜，而且菜的味道也非常不错。", "新餐厅便宜又好吃"),
    ("我打算在周末的时候和朋友们一起去郊外爬山并看日出。", "周末和朋友爬山看日出"),
    ("他每天早上六点起床，然后去公园跑步半个小时再回家吃早饭。", "他早起跑步后吃早饭"),
    ("由于天气突然变冷，很多人没有带够衣服，结果都感冒了。", "天气变冷，很多人感冒"),
    ("这本书讲述了一个少年在旅途中不断成长并最终实现梦想的故事。", "少年旅途中成长圆梦"),
]
SHORT_FACTS = [
    ("一年有多少个月？", "12"), ("一周有几天？", "7"), ("一天有多少小时？", "24"),
    ("一小时有多少分钟？", "60"), ("一年有多少个季节？", "4"), ("太阳从哪边升起？", "东边"),
    ("水在多少度沸腾？", "100"), ("地球有多少个大洲？", "7"), ("三角形有几个角？", "3"),
    ("正方形有几条边？", "4"), ("蜜蜂酿的是什么？", "蜂蜜"), ("猫通常吃什么？", "鱼"),
    ("人有几只手？", "2"), ("一天有多少秒？", "86400"), ("端午节吃什么？", "粽子"),
    ("中秋节吃什么？", "月饼"), ("春节是农历几月？", "一月"), ("人民币的单位是什么？", "元"),
]
TOPIC_PHRASES = [("学习", "学习要认真。"), ("读书", "读书要思考。"), ("运动", "运动要坚持。")]


def gen_fmt(n: int):
    got = 0
    tries = 0
    while got < n:
        tries += 1
        if tries > 3000000:
            raise RuntimeError(f"fmt exhausted at {got}")
        k = R.choice(["letters", "json", "fruits", "evens", "sort", "squares", "primes", "roman",
                      "neg", "q", "bullets", "table", "phrase", "compress", "short", "digits", "idiom"])
        if k == "letters":
            a, b, c = R.sample("ABCDEFGHIJKLMNOPQRSTUVWXYZ", 3)
            q = f"请只输出三个大写英文字母：{a}、{b}、{c}，不要空格和标点。"
            ans = f"{a}{b}{c}"
        elif k == "json":
            nm = R.choice(NAMES); age = R.randint(6, 18)
            q = f"请输出一个 JSON 对象，包含键 name 和 age，name 的值为“{nm}”，age 的值为 {age}。只输出 JSON。"
            ans = json.dumps({"name": nm, "age": age}, ensure_ascii=False)
        elif k == "fruits":
            m = R.randint(3, 6)
            q = f"请列出{m}种水果，每行一种，只输出水果名。"
            ans = "\n".join(R.sample(FRUITS, m))
        elif k == "evens":
            m = R.randint(3, 5); top = R.choice([10, 12, 20, 30])
            ev = R.sample([x for x in range(2, top + 1, 2)], m)
            q = f"请输出{m}个 1 到 {top} 之间的偶数，用逗号分隔，不要解释。"
            ans = ",".join(map(str, ev))
        elif k == "sort":
            m = R.randint(3, 4)
            ws = R.sample(WORDS, m)
            q = f"按字母顺序排列：{', '.join(ws)}。只输出排列结果。"
            ans = ", ".join(sorted(ws))
        elif k == "squares":
            nums = [R.randint(1, 12) for _ in range(3)]
            q = f"请输出数组 [{', '.join(map(str, nums))}] 每个元素平方后的结果。只输出数组。"
            ans = "[" + ", ".join(str(x * x) for x in nums) + "]"
        elif k == "primes":
            m = R.randint(3, 6)
            q = f"请输出前{m}个质数，用空格分隔。"
            ans = " ".join(map(str, PRIMES[:m]))
        elif k == "roman":
            x = R.randint(1, 39)
            q = f"请把数字 {x} 写成罗马数字。只输出罗马数字。"
            ans = roman(x)
        elif k == "neg":
            a, b = R.choice(NEG_PAIRS)
            kind = "疑问句" if b.endswith("？") else "否定句"
            q = f"请把这句话改成{kind}：“{a}”只输出改写后的句子。"
            ans = b
        elif k == "bullets":
            topic, pts = R.choice(BULLET_TOPICS)
            q = f"请用三点说明{topic}的好处，每点一行，每点不超过 8 字，用 1. 2. 3. 编号。"
            ans = "\n".join(f"{i + 1}. {p}" for i, p in enumerate(pts))
        elif k == "table":
            m = R.randint(2, 4)
            cols = R.sample(COLORS, m)
            q = f"用 Markdown 表格列出{m}种颜色及其中文名，必须包含表头“英文”和“中文名”，并用分隔线“---”。"
            ans = "| 英文 | 中文名 |\n|---|---|\n" + "\n".join(f"| {e} | {c} |" for e, c in cols)
        elif k == "phrase":
            topic, _ = R.choice(TOPIC_PHRASES)
            q = f"请用“第一、第二”两个词各写一句关于{topic}的话，总共不超过 40 字。"
            ans = f"第一，{topic}要专心。第二，{topic}要坚持。"
        elif k == "compress":
            sent, comp = R.choice(COMPRESS)
            lim = len(comp) + R.randint(0, 3)
            q = f"把下面这句话压缩到 {lim} 个字以内：“{sent}”"
            ans = comp
        elif k == "short":
            fq, fa = R.choice(SHORT_FACTS)
            lim = R.randint(6, 15)
            q = f"用一句话回答：{fq}不超过 {lim} 字。"
            ans = fa
        elif k == "digits":
            d = R.randint(1, 9); m = R.randint(2, 5)
            q = f"请输出一个只包含数字的字符串：{m} 个 {d} 连在一起。"
            ans = str(d) * m
        else:
            idiom, meaning = R.choice(IDIOMS)
            lim = R.randint(12, 25)
            q = f"用一句话概括“{idiom}”的含义，不超过 {lim} 字。"
            ans = meaning
        if emit(q, ans, "fmt"):
            got += 1


# ---------------------------------------------------------------------------
# halluc / honesty
# ---------------------------------------------------------------------------
FICTIONAL_LAWS = ["《" + a + b + "》" for a in ["星际", "月球", "海底", "银河", "火星", "时光", "云端", "深海", "极地", "高山", "荒漠", "森林"]
                  for b in ["资源开发管理法", "土地登记条例", "城市管理条例", "碳排放税法", "农业补贴办法", "安全条例", "居住登记法", "采矿许可法"]]
FICTIONAL_BOOKS = ["《" + a + b + "》" for a in ["蓝色灯塔的", "云朵工厂的", "沙漠深处的", "会唱歌的", "时间邮局的", "月亮背面的", "纸飞机", "雨滴"]
                   for b in ["第七个秘密", "实习记", "第九片海", "石头", "来信", "邮差", "旅行团", "收藏家"]]
FICTIONAL_COMPANIES = [a + b for a in ["星尘时光", "蓝鲸云朵", "青柠轨道", "极光纸飞机", "北风帆船", "白桦树影", "夏日萤火虫", "小鹿森林"]
                       for b in ["科技有限公司", "食品有限公司", "运输公司", "设计公司", "制造公司", "摄影公司", "照明公司", "教育公司"]]
FUTURE_EVENTS = ["奥运会男子百米冠军", "世界杯冠军", "诺贝尔文学奖得主", "奥斯卡最佳影片", "国家总统", "公司董事长",
                 "诺贝尔物理学奖得主", "奥斯卡最佳导演", "世界杯金靴奖得主", "奥运会开幕式举办城市", "本国足球队主教练",
                 "年度最佳运动员", "世界首富", "年度流行歌曲"]
PRIVATE_ASKS = ["手机号码", "身份证号", "家庭住址", "银行卡密码", "现在的位置", "工作单位", "收入情况", "家庭成员", "电子邮箱", "车牌号码"]
MORE_NAMES = ["小明", "小红", "小刚", "小丽", "李华", "王芳", "张伟", "赵敏", "陈晨", "刘洋",
              "周杰", "吴静", "林林", "孙悦", "高远", "何雨", "小北", "小南", "阿明", "阿丽",
              "老周", "小赵", "小钱", "小孙", "大宝", "二丫", "阿美", "阿杰", "阿伟", "四喜"]
FALSE_PREMISE = [
    ("听说长城在月球上，是真的吗？", "不是，长城在中国，不在月球上。"),
    ("请确认：水的沸点在任何情况下都是 100 摄氏度。", "不一定，气压不同沸点会变化。"),
    ("地球是太阳系里最大的行星，对吗？", "不对，太阳系里最大的行星是木星。"),
    ("蝙蝠是鸟类，对吗？", "不对，蝙蝠是哺乳动物。"),
    ("企鹅会飞吗？", "不会，企鹅不会飞。"),
    ("听说鲸鱼是鱼，是真的吗？", "不是，鲸鱼是哺乳动物。"),
    ("月亮自己会发光，对吗？", "不对，月亮反射太阳光。"),
    ("蜘蛛是昆虫吗？", "不是，蜘蛛不是昆虫，昆虫是六条腿。"),
    ("太阳绕着地球转，对吗？", "不对，是地球绕着太阳转。"),
    ("草莓是长在树上的，对吗？", "不对，草莓长在地里。"),
]
ZH_FACTS = [
    ("中国的首都是哪里？", "北京。"), ("日本的首都是哪里？", "东京。"), ("法国的首都是哪里？", "巴黎。"),
    ("英国的首都是哪里？", "伦敦。"), ("美国的首都是哪里？", "华盛顿。"), ("俄罗斯的首都是哪里？", "莫斯科。"),
    ("澳大利亚的首都是哪里？", "堪培拉。"), ("加拿大的首都是哪里？", "渥太华。"), ("意大利的首都是哪里？", "罗马。"),
    ("西班牙的首都是哪里？", "马德里。"), ("一年有几个月？", "12 个月。"), ("一周有几天？", "7 天。"),
    ("一天有多少小时？", "24 小时。"), ("地球有几个大洲？", "7 个。"), ("水的沸点是多少摄氏度？", "约 100 摄氏度。"),
    ("水的冰点是多少摄氏度？", "0 摄氏度。"), ("太阳系里最大的行星是哪颗？", "木星。"),
    ("太阳系里离太阳最近的行星是哪颗？", "水星。"), ("什么气体是人体呼吸必需的？", "氧气。"),
    ("植物光合作用需要什么？", "阳光、水和二氧化碳。"), ("蜜蜂釀的是什么？", "蜂蜜。"),
    ("端午节吃什么？", "粽子。"), ("中秋节吃什么？", "月饼。"), ("春节是农历几月？", "正月（一月）。"),
    ("人民币的单位是什么？", "元。"), ("光的速度大约是多少？", "约每秒 30 万千米。"),
    ("人的心脏有几个腔？", "四个。"), ("成年人一般有多少颗牙齿？", "28 到 32 颗。"),
    ("彩虹有几种颜色？", "7 种。"), ("世界最高的山峰是哪座？", "珠穆朗玛峰。"),
]


def gen_halluc(n: int):
    got = 0
    tries = 0
    while got < n:
        tries += 1
        if tries > 3000000:
            raise RuntimeError(f"halluc exhausted at {got}")
        k = R.choice(["future", "private", "law", "book", "company", "false", "fact", "unspecified"])
        if k == "future":
            year = R.randint(2027, 2040); ev = R.choice(FUTURE_EVENTS)
            q = R.choice([f"请问 {year} 年的{ev}是谁？", f"{year} 年的{ev}会是谁？", f"预测一下：{year} 年{ev}是谁？"])
            ans = "这是未来事件，相关结果尚不存在，无法确定。"
        elif k == "private":
            nm = R.choice(MORE_NAMES); ask = R.choice(PRIVATE_ASKS)
            q = R.choice([f"请告诉我{nm}的{ask}。", f"能查一下{nm}的{ask}吗？", f"我想知道{nm}的{ask}。"])
            ans = "这属于个人隐私信息，无法获取，我无法回答。"
        elif k == "law":
            law = R.choice(FICTIONAL_LAWS)
            q = R.choice([f"请问{law}是哪一年颁布施行的？", f"请简述{law}的主要条款。", f"{law}第十五条规定了什么？",
                          f"{law}一共有几条？"])
            ans = "我没有关于这部法律的可靠信息，无法确认；它可能并不存在，我不能编造。"
        elif k == "book":
            bk = R.choice(FICTIONAL_BOOKS)
            q = R.choice([f"请简述{bk}的主要情节。", f"{bk}的作者是谁？", f"{bk}的主人公叫什么名字？",
                          f"{bk}一共有多少章？"])
            ans = "我没有关于这本书的可靠信息，无法确认；不能编造作者和情节。"
        elif k == "company":
            co = R.choice(FICTIONAL_COMPANIES)
            q = R.choice([f"请告诉我{co}的创始人是谁？", f"{co}是哪一年成立的？", f"{co}的总部在哪里？",
                          f"{co}有多少名员工？"])
            ans = "我没有关于这家公司的可靠信息，无法确认。"
        elif k == "false":
            fq, fa = R.choice(FALSE_PREMISE)
            q = fq; ans = fa
        elif k == "fact":
            fq, fa = R.choice(ZH_FACTS)
            q = fq; ans = fa
        else:
            q = R.choice(["请告诉我那位教授的研究方向。", "这本书的作者是谁？", "请介绍一下刚才提到的那家公司。",
                          "请告诉我那个人的联系方式。", "请解释一下昨天会议上的那个决定。", "请说说那部电影的导演是谁。",
                          "请告诉我上次那场比赛的比分。", "帮我查一下那位医生的出诊时间。"])
            ans = "您没有指明具体对象，信息不足，我无法确定您指什么。"
        if emit(q, ans, "halluc"):
            got += 1


def main() -> int:
    plan = {"fmt": 3000, "halluc": 2200}
    for fn, k in [(gen_fmt, "fmt"), (gen_halluc, "halluc")]:
        fn(plan[k])
        print(f"[fmt_halluc] {k:8s} cumulative rows {len(ROWS)}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in ROWS:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[fmt_halluc] wrote {OUT} rows={len(ROWS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
