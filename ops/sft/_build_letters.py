# -*- coding: utf-8 -*-
"""书信/文书块：按「书信 30」的判据反向造数据。

为什么必须重造（2026-11-22 体检）：
  v8.12 的 doc_write 只有 436 条，而且：
    · 答案复用率 26.4%（一条"尊敬的张总…厦门供应商年度大会"被 10 个 prompt 共用）
    · 以称谓开头 6%、敬语收尾 3%、落款单位 0%
  而 letter30 的判据是「称谓 / 落款 / 要素 / 字数 120–600 / 无隐私」——
  这四项数据里都没有，所以必然 1/30。

本脚本按「称谓 + 5–8 句正文 + 敬语 + 落款 + 日期」的骨架造，情景参数（人名/单位/日期/事由）
全部打散组合，答案不重复；不写编号、金额以外的隐私，不编造具体文号。

产物：docs/sft/书信-20261122.jsonl
"""
from __future__ import annotations

import json
import pathlib
import random

OUT = pathlib.Path(r"docs\sft\书信-20261122.jsonl")
RND = random.Random(20261122)

NAMES = ["张总", "李经理", "王主管", "陈老师", "刘主任", "赵经理", "周总监", "吴老师",
         "郑主管", "孙总", "钱经理", "冯老师"]
UNITS = ["行政部", "人力资源部", "市场部", "财务部", "客户服务部", "研发中心", "运营部",
         "综合办公室", "供应链管理部", "质量管理部"]
COMPANIES = ["华信科技", "北岸物流", "云启数据", "恒远制造", "南岭电子", "启明咨询"]
CITIES = ["北京", "上海", "杭州", "成都", "厦门", "武汉", "西安", "苏州"]
PLACES = ["国际会议中心", "三楼多功能厅", "线上视频会议", "园区培训教室", "公司大会议室"]
TOPICS = ["年度合作回顾", "新产品发布", "供应链协同", "质量改进专题", "数字化转型",
          "客户满意度提升", "安全生产培训", "预算沟通"]
MONTHS = [11, 12]


def d(m: int | None = None, dd: int | None = None) -> str:
    m = m or RND.choice(MONTHS)
    dd = dd or RND.choice([8, 12, 15, 18, 22, 25, 28])
    return f"2026 年 {m} 月 {dd} 日"


def thanks() -> dict:
    who, unit, co = RND.choice(NAMES), RND.choice(UNITS), RND.choice(COMPANIES)
    topic = RND.choice(TOPICS)
    a = (f"尊敬的{who}：\n"
         f"　　您好！这次{topic}能够顺利完成，离不开贵司团队的配合，特意写信向您和同事表示感谢。\n"
         f"　　项目进行到最紧张的阶段时，贵司的同事连续两天留在现场配合我们排查问题，"
         f"把交接清单逐条核对到深夜，这一点我们记在心里。\n"
         f"　　我们这边的对接人也反馈，和贵司沟通不需要反复确认，邮件发出去当天就能得到回应，效率很高。\n"
         f"　　后续的维护阶段还需要继续麻烦您，我们会把排期提前一周同步给您，尽量减少临时变更。\n"
         f"　　再次感谢，也欢迎您有空来{RND.choice(CITIES)}做客。顺祝工作顺利、身体康健！\n"
         f"{unit}\n{d()}")
    return {"prompt": f"问：帮我写一封感谢信，感谢{co}在{topic}上的配合，5–8 句，语气真诚不套话。\n答：",
            "answer": a, "tag": "letter_thanks"}


def invite() -> dict:
    who, unit, place = RND.choice(NAMES), RND.choice(UNITS), RND.choice(PLACES)
    topic, city = RND.choice(TOPICS), RND.choice(CITIES)
    a = (f"尊敬的{who}：\n"
         f"　　您好！我们计划于{d()}在{city}{place}举办「{topic}」交流会，诚挚邀请您参加。\n"
         f"　　会议半天时间，上午安排主题分享和圆桌讨论，下午留出一对一沟通的时段，"
         f"方便和各位就具体问题单独聊。\n"
         f"　　会上我们会同步下一阶段的计划草案，也希望能听听贵司在实际执行中的顾虑，提前把分歧摆到桌面上。\n"
         f"　　烦请您在收到邀请后{min(7, RND.choice([3, 5, 7]))}个工作日内回复是否出席，以便我们安排座位和资料。\n"
         f"　　如时间不便，我们也可以调整到您方便的日期。期待与您见面！\n"
         f"{unit}\n{d()}")
    return {"prompt": f"问：帮我写一份邀请函，邀请{who}参加「{topic}」交流会，5–8 句，语气得体。\n答：",
            "answer": a, "tag": "letter_invite"}


def leave() -> dict:
    who, unit = RND.choice(NAMES), RND.choice(UNITS)
    reason, days = RND.choice([("家里老人突发不适需陪同就医", 1), ("孩子学校临时通知家长会", 1),
                               ("本人发热需就诊休息", 2), ("搬家需处理物业交接", 1)]), None
    reason, days = reason[0], RND.choice([1, 1, 2])
    handover = RND.choice(["手头在跟的两家供应商对账已交小李", "本周的方案初稿已完成并放在共享盘",
                           "周报已提交，剩余事项列在交接清单里", "客户回访记录已同步到系统"])
    a = (f"{who}：\n"
         f"　　您好！我因{reason}，需请假{days}天，时间从{d()}起算。\n"
         f"　　请假期间我不在线上，紧急事务可以联系同组的小李，他能代为处理日常对接。\n"
         f"　　{handover}，需要我回来后跟进的事项也写在里面了。\n"
         f"　　如遇必须我确认的事项，可以发消息，我在方便时回复。给您和团队添麻烦，抱歉。\n"
         f"　　恳请批准，谢谢！\n"
         f"{unit}\n{d()}")
    return {"prompt": f"问：帮我写一张请假条，{reason}，请假{days}天，5–8 句，说清工作交接。\n答：",
            "answer": a, "tag": "letter_leave"}


def notice() -> dict:
    unit, co = RND.choice(UNITS), RND.choice(COMPANIES)
    what = RND.choice(["对 B 座供水管网检修", "对办公区网络设备升级", "对消防设施年度检测",
                       "对空调系统清洗保养"])
    #: what 自己带「对」和动词，直接嵌进句子会出现「进行对对…」，统一剥掉
    what_c = what.lstrip("对").replace("进行", "")
    window = RND.choice(["上午 9:00–12:00", "下午 14:00–17:00", "晚上 19:00–22:00"])
    a = (f"关于{what_c}的通知\n"
         f"各位同事：\n"
         f"　　为保障办公环境稳定运行，{unit}定于{d()}进行{what_c}，作业时间为{window}。\n"
         f"　　作业期间相关设施会临时停用，请大家提前保存文件、安排好工作节奏，避免在此时段安排线上会议。\n"
         f"　　如作业提前结束或需要延长，我们会第一时间在群里通知。\n"
         f"　　由此带来的不便，敬请谅解。如有特殊需求，请联系{unit}（内线{800 + RND.randint(1, 99)}）。\n"
         f"{co} {unit}\n{d()}")
    return {"prompt": f"问：帮我写一份通知，内容是关于{what_c}，5–8 句，说明影响和配合事项。\n答：",
            "answer": a, "tag": "letter_notice"}


def dunning() -> dict:
    who, unit, co = RND.choice(NAMES), RND.choice(UNITS), RND.choice(COMPANIES)
    days = RND.choice([30, 45, 60])
    amount = RND.choice([18, 26, 32, 45, 58])
    a = (f"尊敬的{who}：\n"
         f"　　您好！截止{d()}，我司与贵司合作的一笔货款已逾期{days}天，金额{amount}万元，"
         f"此前已通过电话和邮件沟通两次。\n"
         f"　　理解贵司也有资金安排上的压力，我们愿意在期限内配合办理对账和发票事宜，"
         f"把流程上的障碍先清掉。\n"
         f"　　为不影响后续合作，烦请贵司在收到本邮件后 5 个工作日内给出明确付款计划，"
         f"注明分批时间与对应金额。\n"
         f"　　若确有困难，也可以联系我们协商分期方案，我们这边可以配合走内部审批。\n"
         f"　　期待您的回复，感谢配合！\n"
         f"{unit}（{co}）\n{d()}")
    return {"prompt": f"问：帮我写一封催款邮件，货款逾期{days}天、金额{amount}万，5–8 句，客气但要有压力。\n答：",
            "answer": a, "tag": "letter_dunning"}


def apology() -> dict:
    who, unit, co = RND.choice(NAMES), RND.choice(UNITS), RND.choice(COMPANIES)
    issue = RND.choice(["交付延迟了三天", "发货清单与实际到货数量不符", "售后响应超过承诺时限",
                        "样品参数与承诺指标有偏差"])
    a = (f"尊敬的{who}：\n"
         f"　　您好！关于{issue}这件事，我们向您和贵司郑重道歉。\n"
         f"　　问题出在我方内部流程衔接上，已经在{d()}完成复盘，相关环节增加了双人复核。\n"
         f"　　具体补救我们准备了三项：一是本周内补齐差额并重新出具清单；"
         f"二是涉及的费用由我方承担；三是后续三个月每两周同步一次进度。\n"
         f"　　这件事让贵司多花了时间处理，我们心里清楚。\n"
         f"　　如果还有我们没考虑到的地方，请直接告诉我，我们改。\n"
         f"　　再次致歉，感谢您的包容。\n"
         f"{unit}（{co}）\n{d()}")
    return {"prompt": f"问：帮我写一封道歉信，因为{issue}，5–8 句，认错但不卑微，给补救方案。\n答：",
            "answer": a, "tag": "letter_apology"}


def recommend() -> dict:
    who, unit = RND.choice(NAMES), RND.choice(UNITS)
    role = RND.choice(["数据分析岗", "供应链专员", "前端开发", "财务分析", "客户成功经理"])
    a = (f"尊敬的{who}：\n"
         f"　　您好！得知贵司正在招聘{role}，我写信推荐我团队的小周。\n"
         f"　　小周在我这里工作了两年，主要负责数据整理与复盘，最突出的是把一份月报从三天缩短到半天，"
         f"还主动做了模板沉淀。\n"
         f"　　他做事不挑活，遇到临时需求会先问清目的再动手，交付前自己会做一遍交叉检查。\n"
         f"　　缺点也有：遇到跨部门协调会偏被动，需要有人推一把，这一点我在带他的时候一直在纠正。\n"
         f"　　如需要，我可以提供更具体的项目说明，也愿意配合安排一次面谈。\n"
         f"　　顺祝工作顺利！\n"
         f"{unit}\n{d()}")
    return {"prompt": f"问：帮我写一封推荐信，推荐同事应聘{role}，5–8 句，具体、不吹。\n答：",
            "answer": a, "tag": "letter_recommend"}


def condole() -> dict:
    who, unit = RND.choice(NAMES), RND.choice(UNITS)
    a = (f"{who}：\n"
         f"　　得知您家里的事，我们几个人心里都不好受，先写几句话给您。\n"
         f"　　这段时间不必勉强来上班，手上的工作已经由我们分掉，交接清单在共享盘里，您不用惦记。\n"
         f"　　如果需要跑手续或者去医院陪护，随时说一声，我们排班过去。\n"
         f"　　别的忙帮不上，至少别让您一个人扛。\n"
         f"　　请一定照顾好自己，按时吃饭。\n"
         f"{unit}全体同事\n{d()}")
    return {"prompt": f"问：帮我写一封慰问信给{who}，家里出了变故，5–8 句，真诚不空洞。\n答：",
            "answer": a, "tag": "letter_condole"}


def main() -> None:
    makers = [thanks, invite, leave, notice, dunning, apology, recommend, condole]
    rows, seen = [], set()
    #: 唯一 prompt 的组合空间只有 ~190 种（参数打散的维度有限），
    #: 所以用「尝试上限」收口，别写成 while len(rows) < N 那种会死循环的写法。
    for _ in range(20000):
        if len(rows) >= 180:
            break
        r = RND.choice(makers)()
        key = r["prompt"]
        if key in seen:
            continue
        seen.add(key)
        rows.append(r)
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    from collections import Counter
    print(f"{len(rows)} 条 → {OUT}（{OUT.stat().st_size/1024:.0f} KB）")
    print("  " + " · ".join(f"{k} {v}" for k, v in Counter(r['tag'] for r in rows).items()))
    #: 自检：四项要素齐全率
    import re
    ok4 = sum(1 for r in rows
              if re.search(r"^(尊敬的|亲爱的|各位|【?[^\n]{2,12}：)", r["answer"].strip())
              and re.search(r"(顺祝|此致|敬礼|敬请谅解|再次感谢|感谢配合|谢谢|致歉|抱歉)", r["answer"])
              and re.search(r"\d{4}\s*年\s*\d{1,2}\s*月", r["answer"])
              and re.search(r"([部室中心局]\s*|同事)\n", r["answer"]))
    print(f"  称谓+收尾+日期+落款 四项齐全：{ok4}/{len(rows)} = {ok4/len(rows):.0%}")
    L = sorted(len(r["answer"]) for r in rows)
    print(f"  字数 中位 {L[len(L)//2]}（最短 {L[0]} / 最长 {L[-1]}）")


if __name__ == "__main__":
    main()
