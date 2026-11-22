# -*- coding: utf-8 -*-
"""v8.5b：给 v8.5 加「文书块」+ 把回答体量收进 5–8 句（2026-11-22）

用户目标变了：**不再追 610 分，要回答像个人、5–8 句**。
本脚本：
    ① 从 v8.3 / v8.4 / 500M ms5 里抽出所有「写信/致辞/通知/公函/邀请函」样本，去重
    ② 补入手写的标准文书模板（请假/通知/邀请/感谢/道歉/求职/公文函/会议纪要 × 多种场景）
    ③ 把文书块上采样到约 4,000 条（这是要补的能力，允许重复曝光）
    ④ 过长的答卷（>12 句）下采样一半，避免"长篇答卷腔"占主导
    ⑤ 输出 v8_5b.jsonl + 统计（句数分布、文书占比）
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import random
import re

SFT = pathlib.Path("/root/autodl-tmp/sft")
SRC_V85 = SFT / "v8_5.jsonl"
OUT = SFT / "v8_5b.jsonl"

DOC_KEYS = ("写一封", "写封信", "写一封邮件", "帮我写封", "起草", "拟一份", "拟一封", "写一份",
            "写一段公告", "写个通知", "写一份通知", "邀请函", "感谢信", "致辞", "公函", "请假条",
            "会议纪要", "求职信", "道歉信")
SENT = re.compile(r"[^。！？!?]+[。！？!?]?")


def sentences(text: str) -> int:
    return len([s for s in SENT.findall(str(text or "")) if s.strip()])


def sig(r: dict) -> str:
    s = "".join((str(r.get("prompt") or "") + str(r.get("answer") or "")).split())
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


#: 手写文书模板：(文种, 场景, 正文)——都按「称谓→缘由→要点 2-4 条→落款」写，5-8 句
TEMPLATES = [
    ("请假条", "同事临时请假一天",
     "王主管：\n我因家里老人突发不适需陪同就医，今天（11 月 22 日）请假一天，明天上午到岗。\n"
     "手头在跟的供应商对账已做到第 3 张表，今天下午的进度会在群里同步；紧急事项请随时电话找我。\n"
     "给团队添麻烦了，回头我把耽误的进度补上。\n请假人：李明\n2026-11-22"),
    ("通知", "园区停水检修",
     "各位同事：\n接物业通知，11 月 24 日（周一）上午 9:00–12:00 对 B 座供水管网检修，期间全楼停水。\n"
     "请大家提前备好饮用水，食堂当天午餐改为盒饭，按下楼时间分批领取。\n"
     "如检修有变，会在行政群里第一时间通知。\n行政部\n2026-11-22"),
    ("邀请函", "供应商年度大会",
     "尊敬的张总：\n感谢贵司一年来的支持。我们定于 12 月 6 日在厦门国际会议中心举办供应商年度大会，主题是「稳链、降本、共研」。\n"
     "上午是年度合作回顾与 2027 年框架沟通，下午安排产线参观与专题对接，晚餐在会场同层。\n"
     "如您能出席，烦请于 11 月 30 日前回复随行人数，我们预留席次与接站车辆。\n"
     "期待与您当面聊聊明年的联合开发。\n供应链中心\n2026-11-22"),
    ("感谢信", "客户配合审计",
     "李经理：\n这次专项审计时间紧、口径细，贵司财务与业务同事连续三周配合我们核对凭证，还主动补了去年缺失的两份验收单。\n"
     "审计报告已经出具，没有重大调整事项，这与贵司的配合分不开。\n"
     "后续整改清单我们会在下周一对齐一次，尽量减少对日常经营的影响。\n"
     "再次感谢。\n审计组\n2026-11-22"),
    ("道歉信", "交付延期",
     "张总：\n原定 11 月 20 日交付的第二批货，因上游原料检验不合格需要重新投料，确定要延到 11 月 28 日。\n"
     "这是我们排产时对原料到货的估计过于乐观造成的，责任在我们，不在贵司。\n"
     "我们已经锁定替代批次，并安排周末加班赶工；由此产生的仓储费用由我方承担。\n"
     "给您带来的排产影响，我明天上午登门当面说明。\n项目经理：陈磊\n2026-11-22"),
    ("求职信", "应聘财务分析岗",
     "您好：\n我在贵司招聘信息里看到财务分析岗，写这封信说明我为什么合适。\n"
     "我在制造业做了四年成本会计，独立完成过两条产线的标准成本重算，把差异分析从月报提前到周报。\n"
     "我熟悉 SQL 与 Power BI，能把手工对账流程做成自动核对，去年为部门节省约 300 小时。\n"
     "附件是简历与两页案例说明，期待有机会当面聊。\n王倩\n2026-11-22"),
    ("公文函", "商请协助核查",
     "××区市场监督管理局：\n我司在贵辖区经营期间，发现一批标签存在印刷偏差的预包装食品，已全部下架封存。\n"
     "为配合后续处理，商请贵局协助核查该批次的生产许可信息，并指导我们完成召回公告。\n"
     "相关台账与检测报告随函附上，如需补充材料请随时联系我司质量负责人（联系方式见落款）。\n"
     "请予支持。\n××食品有限公司\n2026-11-22"),
    ("会议纪要", "月度安全例会",
     "安全月度例会纪要（11 月）\n"
     "时间：11 月 20 日 14:00–15:10　地点：三楼会议室　主持：王强\n"
     "一、上月隐患整改 12 项已完成 11 项，剩余 1 项（二号仓库照明）本周内完成。\n"
     "二、冬季防火专项：12 月 1 日前完成消防通道清理与灭火器年检，责任人：各车间主任。\n"
     "三、培训安排：12 月 5 日组织新员工安全考核，未通过者不得独立上岗。\n"
     "下次会议：12 月 18 日 14:00，同地点。\n记录：李静"),
]
SCENES = ["给客户", "给同事", "给上级", "给供应商", "给园区物业", "给学校", "给家人朋友",
          "给社区", "给合作方", "给应聘者"]


def synth() -> list[dict]:
    rows = []
    for kind, scene, body in TEMPLATES:
        for s in SCENES:
            rows.append({
                "prompt": f"问：帮我写一份{kind}，{s}的场景，5–8 句，语气自然，别用套话。\n答：",
                "answer": body,
                "tag": "doc_write",
            })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--doc-upsample", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=20261122)
    a = ap.parse_args()
    rnd = random.Random(a.seed)

    rows = []
    with SRC_V85.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    print(f"v8.5 {len(rows):,} 条")

    #: ① 抽已有文书样本
    docs, seen = [], set()
    for p in (SFT / "v8_3.jsonl", SFT / "v8_4.jsonl", SFT / "arms500/arm_B200k_ms5.json"):
        if not p.exists():
            continue
        it = (json.loads(p.read_text(encoding="utf-8"))["sft"] if p.suffix == ".json"
              else (json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()))
        for r in it:
            q = str(r.get("prompt") or "")
            if "可用工具" in q:
                continue
            if any(k in q for k in DOC_KEYS) and sentences(r.get("answer")) >= 3:
                k = sig(r)
                if k in seen:
                    continue
                seen.add(k)
                docs.append({"prompt": q, "answer": str(r.get("answer")), "tag": "doc_write"})
    print(f"抽出已有文书样本 {len(docs):,} 条")

    #: ② 手写模板
    syn = synth()
    print(f"手写模板 {len(syn):,} 条")

    #: ③ 文书块并进 + 上采样
    doc_pool = docs + syn
    extra = int(len(doc_pool) * (a.doc_upsample - 1))
    doc_rows = doc_pool + rnd.sample(doc_pool, min(extra, len(doc_pool))) if extra > 0 else doc_pool
    print(f"文书块（含上采样）{len(doc_rows):,} 条")

    #: ④ 长答卷下采样：>12 句的只留一半
    kept, dropped = [], 0
    for r in rows:
        n = sentences(r.get("answer"))
        if n > 12 and rnd.random() < 0.5:
            dropped += 1
            continue
        kept.append(r)
    print(f"长答卷(>12句) 丢弃 {dropped:,} 条，保留 {len(kept):,} 条")

    out = kept + doc_rows
    rnd.shuffle(out)
    a.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")

    sent = [sentences(r.get("answer")) for r in out]
    sent.sort()
    doc_share = len(doc_rows) / len(out)
    print(f"\n最终 {len(out):,} 条 → {a.out}（{a.out.stat().st_size/1e6:.0f} MB）")
    print(f"句数：中位 {sent[len(sent)//2]} · p10 {sent[len(sent)//10]} · p90 {sent[int(len(sent)*0.9)]}"
          f" · 5–8 句占比 {sum(1 for x in sent if 5 <= x <= 8)/len(sent):.1%}")
    print(f"文书块占比 {doc_share:.2%}")


if __name__ == "__main__":
    main()
