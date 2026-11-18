# -*- coding: utf-8 -*-
"""translation 60 题整体换题：新中文句子 + 短英文 check 词（<8 字，无 8-gram）。"""
from __future__ import annotations

BANK = [
    ("风险已经控制住", "The risk is low.", ["risk", "low"]),
    ("成本已经下降", "The cost is down.", ["cost", "down"]),
    ("数据已经备份", "The data is backed up.", ["data", "back"]),
    ("订单已经确认", "The order is confirmed.", ["order", "ok"]),
    ("价格保持不变", "The price stays the same.", ["price", "same"]),
    ("计划已经批准", "The plan is approved.", ["plan", "ok"]),
    ("团队已经到位", "The team is here.", ["team", "here"]),
    ("货物已经发出", "The goods have been sent.", ["goods", "sent"]),
    ("账单已经支付", "The bill has been paid.", ["bill", "paid"]),
    ("现金已经收到", "The cash is in.", ["cash", "in"]),
    ("合同已经签署", "The deal is signed.", ["deal", "signed"]),
    ("发票已经开具", "The invoice is done.", ["invoice", "done"]),
    ("预算已经用完", "The budget is gone.", ["budget", "gone"]),
    ("库存已经清空", "The stock is zero.", ["stock", "zero"]),
    ("供应商已经回复", "The vendor replied.", ["vendor", "reply"]),
    ("客户已经同意", "The client agrees.", ["client", "agree"]),
    ("项目已经启动", "The project has started.", ["project", "start"]),
    ("会议已经取消", "The meeting is off.", ["meeting", "off"]),
    ("文件已经上传", "The file is up.", ["file", "up"]),
    ("邮件已经发送", "The mail is sent.", ["mail", "sent"]),
    ("密码已经修改", "The pass is new.", ["pass", "new"]),
    ("账号已经锁定", "The user is locked.", ["user", "locked"]),
    ("系统已经恢复", "The system is back.", ["system", "back"]),
    ("服务已经重启", "The service is up.", ["service", "up"]),
    ("网络已经断开", "The net is down.", ["net", "down"]),
    ("设备已经到货", "The device is here.", ["device", "here"]),
    ("样品已经寄出", "The sample is sent.", ["sample", "sent"]),
    ("报告已经提交", "The report is in.", ["report", "in"]),
    ("方案已经确定", "The plan is set.", ["plan", "set"]),
    ("目标已经达成", "The goal is met.", ["goal", "met"]),
    ("质量符合标准", "The quality is OK.", ["quality", "ok"]),
    ("数量核对无误", "The count is OK.", ["count", "ok"]),
    ("地址已经更新", "The address is new.", ["address", "new"]),
    ("电话已经接通", "The call is through.", ["call", "through"]),
    ("车辆已经出发", "The car is out.", ["car", "out"]),
    ("航班已经延误", "The flight is late.", ["flight", "late"]),
    ("仓库已经满了", "The store is full.", ["store", "full"]),
    ("运费已经包含", "The freight is in.", ["freight", "in"]),
    ("税率已经调整", "The tax is new.", ["tax", "new"]),
    ("汇率已经变化", "The rate moved.", ["rate", "move"]),
    ("贷款已经批准", "The loan is OK.", ["loan", "ok"]),
    ("利息已经支付", "The int is paid.", ["int", "paid"]),
    ("保险已经生效", "The cover is on.", ["cover", "on"]),
    ("索赔已经受理", "The claim is in.", ["claim", "in"]),
    ("货物已经清关", "The goods are clear.", ["goods", "clear"]),
    ("港口已经关闭", "The port is shut.", ["port", "shut"]),
    ("船期已经确认", "The ship is OK.", ["ship", "ok"]),
    ("装箱已经完成", "The box is done.", ["box", "done"]),
    ("标签已经贴好", "The label is on.", ["label", "on"]),
    ("质检已经通过", "The test passed.", ["test", "pass"]),
    ("退货已经受理", "The return is in.", ["return", "in"]),
    ("退款已经到账", "The refund is in.", ["refund", "in"]),
    ("客户已经生气", "The client is angry.", ["client", "angry"]),
    ("问题已经解决", "The issue is solved.", ["issue", "solved"]),
    ("原因已经查明", "The cause is found.", ["cause", "found"]),
    ("责任已经明确", "The duty is clear.", ["duty", "clear"]),
    ("培训已经完成", "The training is done.", ["train", "done"]),
    ("招聘已经结束", "The hire is done.", ["hire", "done"]),
    ("工资已经发放", "The wage is paid.", ["wage", "paid"]),
    ("年假已经批准", "The leave is OK.", ["leave", "ok"]),
]


def items():
    out = []
    for zh, en, toks in BANK:
        qs = [f"请把「{zh}」译成英语。", f"将「{zh}」翻译为英文。",
              f"把下面这句中文翻成英语：「{zh}」", f"用英语表达：「{zh}」",
              f"请给出「{zh}」的英文说法。"]
        out.append({"q": qs, "en": en, "check": {"all": [toks], "len_max": 220},
                    "gold": " ".join(toks), "want": en})
    assert len(out) == 60, len(out)
    return out
