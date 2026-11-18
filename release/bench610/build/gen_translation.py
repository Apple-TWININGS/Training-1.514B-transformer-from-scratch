# -*- coding: utf-8 -*-
"""translation 扩样：30 → 60（+30）。

新题统一做**中译英**（base 里已有中译英/中译印尼/英译中三种，新题只补最可核的一种）。
判据用 `check.all`，别名全是**单个英文词**（避免 clean() 去空格导致命不中）。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from genlib import emit  # noqa: E402

ITEMS = []


def add(zh, gold, groups, wrong, template, cls="中译英"):
    ITEMS.append({
        "cls": cls, "q": f"把「{zh}」翻成英文。",
        "want": gold, "check": {"all": groups, "len_max": 220},
        "template": template, "gold": gold, "wrong": wrong,
        "max_tok": 128, "key": zh,
    })


BANK = [
    ("风险可控", "The risk is controllable.", [["risk"], ["controllable"]], ["风险可控"]),
    ("数据不出内网", "Data must not leave the intranet.", [["data"], ["intranet"]], ["数据不出内网"]),
    ("请确认付款日期", "Please confirm the payment date.",
     [["confirm"], ["payment"], ["date"]], ["请确认付款日期"]),
    ("供应商延迟交付", "The supplier delayed the delivery.",
     [["supplier"], ["delay"]], ["供应商延迟交付"]),
    ("请确认收货数量", "Please confirm the received quantity.",
     [["confirm"], ["quantity"]], ["请确认收货数量"]),
    ("项目按期完成", "The project was completed on schedule.",
     [["project"], ["schedule"]], ["项目按期完成"]),
    ("质量优先", "Quality comes first.", [["quality"], ["first"]], ["质量优先"]),
    ("安全生产", "Safe production.", [["safe"], ["production"]], ["安全生产"]),
    ("客户满意度提升", "Customer satisfaction has improved.",
     [["customer"], ["satisfaction"]], ["客户满意度提升"]),
    ("库存不足", "The inventory is insufficient.",
     [["inventory"], ["insufficient"]], ["库存不足"]),
    ("成本下降", "The cost has decreased.", [["cost"], ["decrease"]], ["成本下降"]),
    ("需求变更", "The requirement has changed.",
     [["requirement"], ["change"]], ["需求变更"]),
    ("会议改到周五", "The meeting is moved to Friday.",
     [["meeting"], ["friday"]], ["会议改到周五"]),
    ("请尽快回复", "Please reply as soon as possible.",
     [["reply"], ["soon"]], ["请尽快回复"]),
    ("合同已签署", "The contract has been signed.",
     [["contract"], ["signed"]], ["合同已签署"]),
    ("货物已发出", "The goods have been shipped.",
     [["goods"], ["shipped"]], ["货物已发出"]),
    ("发票已开具", "The invoice has been issued.",
     [["invoice"], ["issued"]], ["发票已开具"]),
    ("审计正在进行", "The audit is in progress.",
     [["audit"], ["progress"]], ["审计正在进行"]),
    ("预算已批准", "The budget has been approved.",
     [["budget"], ["approved"]], ["预算已批准"]),
    ("请提供报价", "Please provide a quotation.", [["quotation"]], ["请提供报价"]),
    ("交货期为三十天", "The delivery period is 30 days.",
     [["delivery"], ["days"]], ["交货期为三十天"]),
    ("付款方式为电汇", "Payment is by wire transfer.",
     [["wire"], ["transfer"]], ["付款方式为电汇"]),
    ("我们同意条款", "We agree to the terms.", [["agree"], ["terms"]], ["我们同意条款"]),
    ("请检查附件", "Please check the attachment.", [["attachment"]], ["请检查附件"]),
    ("感谢您的支持", "Thank you for your support.", [["support"]], ["感谢您的支持"]),
    ("期待合作", "We look forward to cooperation.", [["cooperation"]], ["期待合作"]),
    ("请注意截止日期", "Please note the deadline.", [["deadline"]], ["请注意截止日期"]),
    ("系统维护中", "The system is under maintenance.",
     [["maintenance"]], ["系统维护中"]),
    ("数据已备份", "The data has been backed up.", [["data"], ["backup"]], ["数据已备份"]),
    ("请更新联系人信息", "Please update the contact information.",
     [["update"], ["contact"]], ["请更新联系人信息"]),
    ("订单已确认", "The order has been confirmed.",
     [["order"], ["confirmed"]], ["订单已确认"]),
    ("产品符合标准", "The product meets the standard.",
     [["product"], ["standard"]], ["产品符合标准"]),
    ("培训定在下周一", "The training is scheduled for next Monday.",
     [["training"], ["monday"]], ["培训定在下周一"]),
    ("仓库已满", "The warehouse is full.", [["warehouse"], ["full"]], ["仓库已满"]),
    ("运费由买方承担", "The buyer bears the freight.",
     [["buyer"], ["freight"]], ["运费由买方承担"]),
    ("合同期限为一年", "The contract term is one year.",
     [["contract"], ["year"]], ["合同期限为一年"]),
    ("质量问题已解决", "The quality issue has been resolved.",
     [["quality"], ["resolved"]], ["质量问题已解决"]),
    ("我们收到样品", "We have received the sample.",
     [["received"], ["sample"]], ["我们收到样品"]),
    ("付款已到账", "The payment has arrived.", [["payment"], ["arrived"]], ["付款已到账"]),
    ("请确认规格", "Please confirm the specifications.",
     [["confirm"], ["specifications"]], ["请确认规格"]),
]
for i, (zh, gold, groups, wrong) in enumerate(BANK):
    add(zh, gold, groups, wrong, f"tr-{i % 5}")

if __name__ == "__main__":
    print(f"candidates={len(ITEMS)}, target=30")
    emit("translation", ITEMS, target=30)
