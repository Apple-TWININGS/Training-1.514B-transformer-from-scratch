#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""生成「办公任务块」SFT：文书起草 / 合同审查 / 总结 / 翻译 / 润色 / 修订 / 检索式回答。

为什么需要（2026-11-08 审计结论）：
  当前 583,659 条 SFT 是**知识问答形态**，任务型样本几乎为零——
  「合同审查 128 / 风险识别 165 / 逐条核对 51 / 修改建议 146」全是误匹配。
  真实场景却是「给我这份 PDF/合同找风险」「总结这份文档」「按意见改报告」。

设计：
  · 每类给 2 条 few-shot（教训：只写要求不给样例，模型必不照做）
  · 按类强校验，不合格重试 4 次
  · 生成期去重（题目/答案指纹）
  · **长输入类**（合同审查 / 总结）走两段式：先造长文本，再基于它出答案
    —— 真实场景前文就是几千字，样本太短学不到长文档处理
  · 断点续跑（log 里记 kind+序号）

用法：
  python ops/sft/_gen_office_tasks.py --kinds doc,polish,revise --n-each-plan
  python ops/sft/_gen_office_tasks.py --kinds contract,summary,translate,retrieval
"""
import argparse
import json
import pathlib
import random
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _build_internal_qa2 import get_key, call   # noqa: E402

OUTDIR = pathlib.Path("D:/_work/sft_out")

EX = {
"doc": """示例1：
问：帮我给华南金属材料有限公司写一封催货邮件。订单 PO-2025-0417 的 304 不锈钢冷轧板约定 11 月 10 日前交货，现在已延迟 3 天，对方只说"在排产"。语气要正式但不撕破脸。
答：主题：关于 PO-2025-0417 交货延期的沟通函
华南金属材料有限公司 销售部：
您好。就我司订单 PO-2025-0417（304 不锈钢冷轧板，约定 2025 年 11 月 10 日前交货）一事，截至今日该批货物尚未发出，贵司反馈为"在排产中"。因该批物料对应我司 12 月产线排产计划，延期已对后续工序造成压力，特此函告并请贵司于 11 月 14 日前书面回复以下两点：一是可承诺的最早发货日期；二是若无法按期交付，可否分批先发不低于合同量 50% 的部分。若贵司存在实际困难，我司愿就分批交付方案进一步沟通。请予配合为盼。
采购部 张明 2025 年 11 月 13 日

示例2：
问：写一份关于车间 3 号行车限位器失效的通报，要求各班组引以为戒。
答：关于 3 号行车限位器失效情况的通报
各生产班组：
11 月 12 日 14 时 20 分，炼钢车间 3 号行车在空载试验时上限位保护未动作，经查为限位开关触点氧化、长期未纳入点检项。该问题若发生在吊运钢包工况，存在重大安全风险。现提出以下要求：一、各班组立即对辖区内行车限位、制动、超载保护逐台确认，11 月 15 日前将确认表报设备部；二、将限位开关纳入日常点检项，每班次动作试验一次并记录；三、设备部于 11 月 20 日前完成全厂行车安全装置专项排查并形成报告。各单位须引以为戒，杜绝以"以前没出过事"替代实际检查。
生产部 2025 年 11 月 13 日""",

"polish": """示例1：
问：把下面这段话改得更正式：这个事情我们这边其实早就想弄了，但是因为种种原因一直拖着，现在终于搞起来了，后面肯定会好好弄。
答：本项工作我司前期已有推进意向，因客观条件限制未能及时启动；现相关工作已正式开展，后续将按计划扎实推进。

示例2：
问：把下面这段改简洁，保留全部事实：我们公司于 2025 年 10 月 15 日召开了第三季度安全生产工作会议，会议由生产部组织，参加人员包括各车间主任和安全员共计 28 人，会议主要内容是总结第三季度安全生产工作并部署第四季度工作。
答：2025 年 10 月 15 日，公司召开第三季度安全生产工作会议，生产部组织，各车间主任及安全员共 28 人参加，总结三季度安全工作并部署四季度任务。""",

"revise": """示例1：
问：下面这段报告，领导意见是"数据要具体、不要说'大幅提升'"。请按意见改：本季度通过优化采购流程，采购周期大幅提升，成本也明显下降，效果很好。
答：本季度通过优化采购流程，采购周期由平均 45 天缩短至 32 天（降幅 28.9%），采购综合成本下降 6.2%，节约金额约 148 万元。主要改动：一、"大幅提升"改为具体的 45 天→32 天；二、"明显下降"补为 6.2% 及金额；三、删去"效果很好"这类评价性表述，改由数据支撑。

示例2：
问：这段通知领导说"要求不明确，班组不知道怎么干"。请改：各班组要加强设备点检，发现问题及时处理。
答：各班组须于每班次开机前完成本区域设备点检，重点确认润滑、紧固、限位三项，点检结果记入《设备点检表》并当班签字；发现异常立即停机挂牌，2 小时内报设备部，不得带病运行。主要改动：一、"加强""及时"改为可执行的动作与时限；二、明确点检项、记录载体、上报路径；三、补上禁止性要求。""",

"summary": """示例1：
问：（给定一份约 3000 字的制度全文）请用 5 条以内说清这份文件的核心要求。
答：一、适用范围：公司所有外购物资及服务采购；二、审批权限：单笔 10 万元以上须经分管副总审批（金额门槛以现行制度为准）；三、供应商管理：年度评价低于 60 分暂停合作；四、比价要求：3 万元以上须取得不少于三家报价；五、监督：采购与验收岗分离，审计部每半年抽查。

示例2：
问：把下面这份会议记录压缩成 3 句话。
答：会议确认三季度产量未达标主要因 2 号窑检修延期 11 天；决定四季度将检修窗口前移并与销售排产联动；要求设备部 11 月 20 日前提交检修计划修订版。""",

"contract": """示例1：
问：（给定合同节选）请逐条找出对我方不利的条款，说明风险和改法。
答：风险一（第 7.2 条 违约责任）：约定"乙方逾期交付按合同总额 30% 支付违约金，甲方逾期付款不承担责任"，责任明显不对等。风险：我方一旦逾期即承担高额违约金，而对方逾期付款无成本。建议改为双向对等条款，违约金按日万分之五计，累计不超过合同额 10%。
风险二（第 9.1 条 争议解决）：约定"由甲方所在地法院管辖"，而我方为乙方。风险：异地诉讼成本高、主场不利。建议改为合同履行地或我方所在地。
风险三（第 5.3 条 付款）：约定"验收合格后 180 日内付款"。风险：账期过长，占用资金。建议压至 60 日内，或约定分期付款。
风险四（第 12 条 知识产权）：约定"履约过程中形成的全部成果归甲方所有"，含我方既有技术。风险：可能被解释为让渡我方背景知识产权。建议增加"不含乙方既有知识产权及其改进"。
以上均为条款字面风险，实际判断需结合商务背景与当地法律。""",

"translate": """示例1：
问：把下面这段翻成英文（商务邮件语气）：关于贵司提出的账期调整，我司原则同意，但需将付款节点与验收节点绑定，具体方案于本周五前回复。
答：Regarding your proposed adjustment to the payment term, we agree in principle, subject to linking the payment milestone to the acceptance milestone. We will revert with a detailed proposal by this Friday.

示例2：
问：把下面这句印尼语翻成中文：Kami mohon konfirmasi jadwal pengiriman untuk pesanan nomor PO-2025-0417.
答：我方请求确认订单 PO-2025-0417 的发货时间。""",

"retrieval": """示例1：
问：我们公司要做有限空间作业，需要遵守哪些现行规定？如果不确定请先检索。
答：检索关键词：有限空间作业 安全规定 现行。依据《工贸企业有限空间作业安全规定》，作业前须进行危险有害因素辨识、通风置换、检测合格后方可进入，并设专人监护；作业审批表须经企业负责人或授权人员批准。注：具体条款编号与最新修订时间建议以官方发布文本为准，本文依据公开检索结果整理，未核实到贵司内部制度时请以内部规定为准。

示例2：
问：《公司法》2024 年修订后，有限责任公司注册资本认缴期限有什么变化？
答：检索要点：公司法 2024 修订 注册资本 认缴期限。修订后的《公司法》规定，有限责任公司全体股东认缴的出资额应自公司成立之日起五年内缴足；存量公司设有过渡期安排。具体过渡办法以国务院相关部门发布的实施意见为准。以上为公开检索所得，涉及具体适用请核对最新官方文本。""",
}

SPECS = {
"doc":       dict(n=1800, q="请按下面的场景写一份正式文书（邮件/通知/请示/报告/纪要/公函/致辞/简历之一，以场景要求为准）。要求：有标题、称谓、正文、落款；条款式要求用「一、二、三」；不写「大幅」「明显」这类空话，能落数字就落数字；不要解释你的写法。", len=(300, 1400)),
"polish":    dict(n=400,  q="把下面这段文字改写得更好（方向见要求）。只输出改写后的文字，不要说明改了什么。", len=(60, 900)),
"revise":    dict(n=300,  q="按给出的修改意见修订这段文字。输出：先给修订后的全文，再用「主要改动：」列出改了哪几处、为什么。", len=(150, 1200)),
"translate": dict(n=500,  q="翻译下面这段文字（方向见要求）。只输出译文，不要解释。术语按行业通用译法。", len=(40, 900)),
"retrieval": dict(n=400,  q="回答下面的问题。如果你不确定或涉及可能变化的法规/数据，先声明检索了哪些关键词，再给结论，并提示以官方最新文本为准。不要编造条款编号。", len=(200, 900)),
"contract":  dict(n=600,  q="", len=(600, 3400)),   #: 两段式（评审答案常常 2000+ 字）
"summary":   dict(n=600,  q="", len=(200, 2200)),   #: 两段式
}

GEN_DOC = """造一份**中文商务/工业文书**的写作任务。
随机选一种文种（商务邮件、通知、通报、请示、会议纪要、工作报告、公函、致辞、求职信），
给一个具体场景（要有真实的细节：公司角色、订单号、时限、问题现象），
并在 prompt 里写清语气与必须包含的要素。
输出严格两行：
问：<写作要求，含场景与约束>
答：<完整文书正文>"""

GEN_CONTRACT = """造一份**中文采购/工程/服务合同节选**（1200-2200 字），要求：
含 6-10 个编号条款（如 5.3、7.2、9.1），条款之间要有**真实的商务风险点**：
责任不对等、账期过长、单方解除权、无限责任、知识产权归属、验收标准模糊、
争议管辖不利、税费承担不明等，任选 4-6 个埋进去。
只输出合同正文，不要评价、不要标出风险。"""

GEN_SUMMARY = """造一份**中文公文/报告/会议记录**（1500-3000 字），内容要具体
（有时间、部门、数字、问题、决定），结构像真实文件（背景/情况/问题/要求 或 会议议题/讨论/决定）。
只输出文件正文，不要摘要。"""


def valid(kind, q, a):
    lo, hi = SPECS[kind]["len"]
    if not (lo <= len(a) <= hi) or len(q) < 10:
        return False
    if kind == "contract":
        return a.count("风险") >= 3 and bool(re.search(r"建议|改为", a))
    if kind == "summary":
        return bool(re.search(r"一、|二、|^1\.|^\d、", a)) or a.count("。") >= 2
    if kind == "retrieval":
        return bool(re.search(r"检索|依据|以官方|为准", a))
    if kind == "revise":
        return "主要改动" in a
    if kind == "doc":
        return bool(re.search(r"主题：|关于|各位|您好|落款|部|公司", a)) and "答：" not in a
    if kind == "polish":
        return not re.search(r"改写后|原文|改动", a)
    return True


def gen_long(kind, key, rng):
    """两段式：先造长文本，再基于它出答案。"""
    if kind == "contract":
        txt = call(key, GEN_CONTRACT)
        if len(txt) < 900:
            return None
        q = ("问：下面是我方作为**乙方（供应方）**拟签的合同节选，请逐条找出对我方不利的条款，"
             "说明风险，并给出具体改法。\n\n" + txt[:4000] + "\n\n答：")
        a = call(key, "下面是一份合同的节选，请逐条找出对我方（乙方/供应方）不利的条款：\n\n"
                      + txt[:4000] +
                      "\n\n要求：至少 4 条风险，每条写「风险N（条款号）：现象 → 风险 → 建议改为」。"
                      "只依据文本，不要编造没有的条款；最后加一句提示：以上为条款字面风险，"
                      "实际判断需结合商务背景与当地法律。不要 Markdown。")
    else:  # summary
        txt = call(key, GEN_SUMMARY)
        if len(txt) < 1200:
            return None
        style = rng.choice(["用 5 条以内说清核心要求", "压缩成 3 句话",
                            "按「背景/问题/要求」三段做结构化摘要"])
        q = "问：请对下面这份文件做摘要（" + style + "）。\n\n" + txt[:5000] + "\n\n答："
        a = call(key, "对下面这份文件做摘要，要求：" + style +
                      "。只依据原文，不要添加原文没有的内容，不要解释。\n\n" + txt[:5000])
    if not a or len(a) < 150:
        return None
    return (q, a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", required=True)
    ap.add_argument("--scale", type=float, default=1.0, help="按比例缩放条数（试产用 0.02）")
    a = ap.parse_args()
    key = get_key()
    rng = random.Random(20261111)
    kinds = [k.strip() for k in a.kinds.split(",") if k.strip() in SPECS]
    print("本次类：%s" % kinds, flush=True)

    tag = "_".join(kinds)
    out = OUTDIR / ("office_%s.jsonl" % tag)
    logp = OUTDIR / ("office_%s.log.json" % tag)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    done = set()
    if logp.is_file():
        try:
            done = set(tuple(x) for x in json.loads(logp.read_text(encoding="utf-8")))
        except Exception:
            done = set()
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()] if out.is_file() else []
    print("续跑：已有 %d 条" % len(rows), flush=True)

    seen = set(re.sub(r"\s+", "", r["answer"])[:150] for r in rows)
    for kind in kinds:
        n = max(1, int(SPECS[kind]["n"] * a.scale))
        print("\n=== %s 目标 %d 条 ===" % (kind, n), flush=True)
        got, bad = 0, 0
        for i in range(n):
            if (kind, i) in done:
                got += 1
                continue
            ok = False
            for _ in range(4):
                if kind in ("contract", "summary"):
                    r = gen_long(kind, key, rng)
                    if not r:
                        continue
                    q, ans = r
                else:
                    txt = call(key, "为「办公任务」造一条训练样本。类型：" + kind + "\n\n参考写法：\n"
                                    + EX[kind] + "\n\n" + SPECS[kind]["q"] +
                                    "\n只输出一条新样本，严格两行「问：」「答：」，不要照抄示例的场景或数字。")
                    if "答：" not in txt:
                        continue
                    q, _, ans = txt.partition("答：")
                    q = q.replace("问：", "").strip()
                    if not q.startswith("问："):
                        q = "问：" + q
                fp = re.sub(r"\s+", "", ans)[:150]
                if fp in seen:
                    continue
                body = ans.split("答：", 1)[-1].strip()
                if valid(kind, q, body):
                    seen.add(fp)
                    rows.append({"prompt": q if q.startswith("问：") else "问：" + q,
                                 "answer": body, "tag": "office_" + kind})
                    done.add((kind, i))
                    ok = True
                    got += 1
                    break
            if not ok:
                bad += 1
            if got and got % 25 == 0 and (kind, i) not in done:
                pass
            if (i + 1) % 50 == 0:
                out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                               encoding="utf-8")
                logp.write_text(json.dumps(sorted(done), ensure_ascii=False), encoding="utf-8")
                print("  %s %d/%d · 累计 %d · 失败 %d" % (kind, i + 1, n, len(rows), bad),
                      flush=True)
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                       encoding="utf-8")
        logp.write_text(json.dumps(sorted(done), ensure_ascii=False), encoding="utf-8")
        print("  %s 完成：本类 %d 条，累计 %d" % (kind, got, len(rows)), flush=True)

    print("\n总计 %d 条 -> %s" % (len(rows), out))


if __name__ == "__main__":
    raise SystemExit(main())
