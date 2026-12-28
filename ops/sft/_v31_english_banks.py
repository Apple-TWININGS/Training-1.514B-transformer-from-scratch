#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Static banks for the V31 English + translation domain data builder.

Everything in this module is NEW content written for V31 (seed 20261229):
new sentence pairs, new template slot banks, new vocabulary / grammar / QA
banks.  Nothing here is copied from `_build_english_expert_data.py` (V28) or
from the gated teacher files; V28's batch is only used as an "already seen"
set by the builder so new prompts do not collide with it.

The banks are stored as compact ``|||`` separated text blocks and parsed into
lists at import time (keeps the content easy to review / extend).
"""
from __future__ import annotations


def _rows(raw: str) -> list[list[str]]:
    out: list[list[str]] = []
    for line in raw.strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        cells = [c.strip() for c in line.split("|||")]
        out.append(cells)
    return out


# ===========================================================================
# 1. Translation prompt phrasings (mirror the probes / 610 prompt styles)
# ===========================================================================
# single-sentence prompts (probes style: 把下面这句译成英文： / 请把... / 译成英文：)
ZH2EN_SINGLE = [
    "把下面这句译成英文：{body}",
    "请把下面这句译成英文：{body}",
    "译成英文：{body}",
    "把这句话翻译成英文：{body}",
    "把下面这句中文译成英文：{body}",
    "请将下面的句子翻译成英文：{body}",
    "Translate the following sentence into English: {body}",
    "Translate this sentence into English: {body}",
]
EN2ZH_SINGLE = [
    "把下面这句译成中文：{body}",
    "请把下面这句译成中文：{body}",
    "译成中文：{body}",
    "把这句话翻译成中文：{body}",
    "把下面这句英文译成中文：{body}",
    "请将下面的句子翻译成中文：{body}",
    "Translate the following sentence into Chinese: {body}",
    "Translate this sentence into Chinese: {body}",
]
# 610-board style quote prompts (short single sentences only, no inner quotes)
ZH2EN_QUOTE = [
    "把「{body}」翻成英文。",
    "把“{body}”翻译成英文。",
    "请把「{body}」译成英文。",
]
EN2ZH_QUOTE = [
    "Translate into Chinese: '{body}'",
    "把「{body}」翻成中文。",
]
# paragraph prompts (2-3 sentences)
ZH2EN_PARA = [
    "把下面这段中文翻译成英文：{body}",
    "请把下面这段中文翻译成英文：{body}",
    "把下面这段话译成英文：{body}",
    "请将下面这段话翻译成英文：{body}",
    "Translate the following paragraph into English: {body}",
    "把以下内容翻译成英文：{body}",
]
EN2ZH_PARA = [
    "把下面这段英文翻译成中文：{body}",
    "请把下面这段英文翻译成中文：{body}",
    "把下面这段话译成中文：{body}",
    "请将下面这段话翻译成中文：{body}",
    "Translate the following paragraph into Chinese: {body}",
    "把以下内容翻译成中文：{body}",
]

# ===========================================================================
# 2. Translation sentence-pair bank: zh ||| en ||| group
#    groups: biz (email/contract/finance), tech (tech/product), life
# ===========================================================================
PAIRS_RAW = """
# --- business email / office ---
感谢您的及时回复。 ||| Thank you for your prompt reply. ||| biz
附件是本周的会议纪要，请查收。 ||| Please find the meeting minutes for this week attached. ||| biz
请查收附件中的最新报价单。 ||| Please find the latest quotation attached. ||| biz
如果有任何问题，请随时与我联系。 ||| Please feel free to contact me if you have any questions. ||| biz
我们期待与贵公司建立长期合作关系。 ||| We look forward to establishing a long-term partnership with your company. ||| biz
关于您上周提出的问题，我们正在内部讨论。 ||| We are discussing your question from last week internally. ||| biz
请在下周五之前确认是否参加。 ||| Please confirm your attendance by next Friday. ||| biz
我们建议把会议改到下周三下午三点。 ||| We suggest moving the meeting to next Wednesday at 3 p.m. ||| biz
由于日程冲突，本次会议需要推迟。 ||| The meeting needs to be postponed due to a scheduling conflict. ||| biz
感谢您抽出时间审阅我们的方案。 ||| Thank you for taking the time to review our proposal. ||| biz
请将修改后的合同发给我审阅。 ||| Please send me the revised contract for review. ||| biz
我们已收到您的付款，谢谢。 ||| We have received your payment. Thank you. ||| biz
很抱歉给您带来不便，我们已加急处理。 ||| We apologize for the inconvenience and have expedited the processing. ||| biz
报价有效期为三十天。 ||| The quotation is valid for thirty days. ||| biz
请确认您能否参加下周的产品评审会。 ||| Please confirm whether you can attend next week's product review meeting. ||| biz
我们已将您的反馈转交给相关部门。 ||| We have forwarded your feedback to the relevant department. ||| biz
附件中的报告包含了本季度的销售数据。 ||| The attached report contains this quarter's sales figures. ||| biz
请把这份文件抄送给财务部。 ||| Please copy the finance department on this document. ||| biz
我们计划于下月初发布新版本。 ||| We plan to release the new version early next month. ||| biz
如您需要更多信息，请告知。 ||| Please let us know if you need further information. ||| biz
我想确认一下下周一上午的会议是否照常举行。 ||| I would like to confirm whether Monday morning's meeting will take place as scheduled. ||| biz
这份合同需要法务部门审批。 ||| This contract requires approval from the legal department. ||| biz
请审阅附件中的合同草案，并在周五前反馈意见。 ||| Please review the draft contract attached and send your comments by Friday. ||| biz
关于延迟交货的问题，我们正在与供应商沟通。 ||| We are in contact with the supplier regarding the delayed delivery. ||| biz
感谢您耐心等待我们的回复。 ||| Thank you for your patience while waiting for our reply. ||| biz
我们很高兴地通知您，您的申请已获批准。 ||| We are pleased to inform you that your application has been approved. ||| biz
请提供贵公司的银行账户信息，以便我们安排付款。 ||| Please provide your company's bank details so that we can arrange payment. ||| biz
本次会议将由张经理主持。 ||| The meeting will be chaired by Manager Zhang. ||| biz
我们希望在月底前完成这笔交易。 ||| We hope to close the deal by the end of the month. ||| biz
请查收随附的发票，并在到期日前付款。 ||| Please find the invoice attached and pay it before the due date. ||| biz
由于需求量较大，我们需要延长交货周期。 ||| Due to high demand, we need to extend the delivery time. ||| biz
感谢您对我们产品的关注。 ||| Thank you for your interest in our products. ||| biz
我们期待您的宝贵意见。 ||| We look forward to your valuable feedback. ||| biz
如需更改订单，请在发货前通知我们。 ||| If you need to change your order, please notify us before shipment. ||| biz
我们已确认收到您的退款申请。 ||| We have confirmed receipt of your refund request. ||| biz
请核对附件中的数字，如有出入请告知。 ||| Please check the figures in the attachment and let us know if anything is wrong. ||| biz
会议时间拟定为周四上午十点。 ||| The meeting is tentatively scheduled for Thursday at 10 a.m. ||| biz
请提前十分钟到达会议室。 ||| Please arrive at the meeting room ten minutes early. ||| biz
感谢各位的参与和支持。 ||| Thank you all for your participation and support. ||| biz
关于预算调整，我们会在下周例会上进一步讨论。 ||| We will discuss the budget adjustment further at next week's regular meeting. ||| biz
这份报价包含运费和税费。 ||| This quotation includes shipping and taxes. ||| biz
请把报告发给全体团队成员。 ||| Please send the report to the whole team. ||| biz
我们已按您的要求修改了付款条件。 ||| We have revised the payment terms as requested. ||| biz
很遗憾，我们无法接受这一价格。 ||| Unfortunately, we cannot accept this price. ||| biz
我们希望能在本周内得到答复。 ||| We hope to receive a reply within this week. ||| biz
由于不可预见的情况，交付时间将有所延迟。 ||| Due to unforeseen circumstances, the delivery will be delayed. ||| biz
请确认您是否收到我们的邮件。 ||| Please confirm whether you received our email. ||| biz
我们会尽快处理您的请求。 ||| We will process your request as soon as possible. ||| biz
这项任务需要在周五下班前完成。 ||| This task needs to be completed before the end of the day on Friday. ||| biz
感谢您出席今天的会议。 ||| Thank you for attending today's meeting. ||| biz
请尽快把修改后的方案发给我。 ||| Please send me the revised plan as soon as possible. ||| biz
附件是上季度的销售报告。 ||| Attached is last quarter's sales report. ||| biz
关于付款日期，我们需要再确认一下。 ||| We need to confirm the payment date again. ||| biz
请在下周一之前反馈意见。 ||| Please give your feedback before next Monday. ||| biz
我们已将会议改到周五下午两点。 ||| We have moved the meeting to Friday at 2 p.m. ||| biz
这份文件需要两位负责人签字。 ||| This document needs to be signed by two people in charge. ||| biz
感谢您抽出时间参加面试。 ||| Thank you for taking the time to attend the interview. ||| biz
请告知我们您方便的会议时间。 ||| Please let us know a meeting time that works for you. ||| biz
由于供应商延迟交付，订单将推迟一周发出。 ||| Because the supplier delayed delivery, the order will be shipped one week later. ||| biz
我们正在评估您的报价，预计本周五前给出正式回复。 ||| We are evaluating your quotation and expect to give you a formal reply by this Friday. ||| biz
请确认附件中的合同版本是否为最终稿。 ||| Please confirm whether the contract version attached is the final draft. ||| biz
关于您提出的付款周期问题，我们建议将账期调整为六十天。 ||| Regarding your question about the payment cycle, we suggest adjusting the credit term to sixty days. ||| biz
请于本周五前寄回一份签署件。 ||| Please return one signed copy by this Friday. ||| biz
我们已加急处理您的订单，预计明天下午送达。 ||| We have expedited your order and expect it to arrive tomorrow afternoon. ||| biz
请核查发票金额与合同金额是否一致。 ||| Please check whether the invoice amount matches the contract amount. ||| biz
感谢您的宝贵建议，我们会认真考虑。 ||| Thank you for your valuable suggestion. We will consider it carefully. ||| biz
我们建议将市场推广费用削减百分之十。 ||| We suggest cutting marketing spending by 10%. ||| biz
请把节省下来的资金转投到产品研发上。 ||| Please reallocate the savings to product research and development. ||| biz
我们计划在下周例会上讨论销售额下滑的问题。 ||| We plan to discuss the sales decline at next week's regular meeting. ||| biz
请提前告知我们您的行程安排。 ||| Please let us know your schedule in advance. ||| biz
# --- contracts ---
本协议自双方签字之日起生效。 ||| This Agreement shall take effect on the date of signature by both parties. ||| biz
本协议有效期为三年。 ||| This Agreement shall remain valid for three years. ||| biz
任何一方均可提前三十日书面通知对方终止本协议。 ||| Either party may terminate this Agreement by giving thirty days' prior written notice to the other party. ||| biz
甲方应在收到乙方书面通知后十个工作日内完成付款。 ||| Party A shall complete the payment within ten business days after receiving written notice from Party B. ||| biz
乙方应按约定日期交付货物。 ||| Party B shall deliver the goods on the agreed date. ||| biz
如一方违约，另一方有权解除合同并要求赔偿损失。 ||| If either party breaches the contract, the other party shall have the right to terminate it and claim damages. ||| biz
本合同项下的任何争议应提交仲裁解决。 ||| Any dispute arising under this Contract shall be submitted to arbitration. ||| biz
双方应对在合作过程中知悉的对方商业秘密承担保密义务。 ||| Both parties shall keep confidential the other party's trade secrets learned during the cooperation. ||| biz
未经对方书面同意，任何一方不得将本合同项下的权利义务转让给第三方。 ||| Neither party may assign its rights or obligations under this Contract to a third party without the other party's prior written consent. ||| biz
若因不可抗力导致一方无法履行义务，该方不承担违约责任。 ||| If a party is unable to perform its obligations due to force majeure, it shall not be liable for breach of contract. ||| biz
本合同自双方签字盖章之日起生效。 ||| This Contract shall take effect on the date it is signed and sealed by both parties. ||| biz
乙方应在收到甲方通知后十五日内完成整改。 ||| Party B shall complete the rectification within fifteen days after receiving notice from Party A. ||| biz
逾期未付款的，每逾期一日按应付金额的千分之五支付违约金。 ||| If payment is overdue, liquidated damages shall be paid at 0.5% of the amount due for each day of delay. ||| biz
本合同的解释与履行适用中华人民共和国法律。 ||| The interpretation and performance of this Contract shall be governed by the laws of the People's Republic of China. ||| biz
保密义务在本合同终止后继续有效三年。 ||| The confidentiality obligations shall survive the termination of this Contract for three years. ||| biz
任何一方未在收到书面通知后三十日内纠正违约行为的，守约方有权解除本协议。 ||| If either party fails to remedy the breach within thirty days after receiving written notice, the non-breaching party shall have the right to terminate this Agreement. ||| biz
本协议的任何修改均须以书面形式作出，并经双方签字确认。 ||| Any amendment to this Agreement must be made in writing and signed by both parties. ||| biz
双方同意，因本合同引起的争议应首先通过友好协商解决。 ||| The parties agree that any dispute arising from this Contract shall first be resolved through friendly negotiation. ||| biz
如本合同期满前六十日任何一方未提出书面异议，本合同自动续期一年。 ||| If neither party raises a written objection sixty days before the expiration of this Contract, it shall be automatically renewed for one year. ||| biz
乙方应保证其提供的服务符合国家相关法律法规。 ||| Party B shall ensure that the services it provides comply with relevant national laws and regulations. ||| biz
甲方有权对乙方的履约情况进行监督和检查。 ||| Party A shall have the right to supervise and inspect Party B's performance. ||| biz
本合同的任何条款如被认定为无效，不影响其余条款的效力。 ||| If any provision of this Contract is held to be invalid, the validity of the remaining provisions shall not be affected. ||| biz
承租方应于每月五日前支付租金。 ||| The lessee shall pay the rent before the fifth day of each month. ||| biz
未经许可方事先书面同意，被许可方不得再许可本协议授予的权利。 ||| The licensee shall not sublicense the rights granted under this Agreement without the licensor's prior written consent. ||| biz
本协议项下的所有通知均应以书面形式送达对方。 ||| All notices under this Agreement shall be delivered to the other party in writing. ||| biz
若乙方未能按期交付，甲方有权按日收取违约金。 ||| If Party B fails to deliver on schedule, Party A shall have the right to charge liquidated damages on a daily basis. ||| biz
双方确认，本协议构成双方就本事项达成的完整约定。 ||| The parties confirm that this Agreement constitutes the entire agreement between them on this matter. ||| biz
任何一方违反保密义务的，应赔偿由此给守约方造成的全部损失。 ||| Any party that breaches the confidentiality obligation shall compensate the non-breaching party for all losses arising therefrom. ||| biz
卖方应在收到买方书面通知后七日内退还货款。 ||| The Seller shall refund the purchase price within seven days after receiving written notice from the Buyer. ||| biz
本协议一式两份，双方各执一份。 ||| This Agreement is made in duplicate, with each party holding one copy. ||| biz
因履行本合同发生的费用由双方按照约定分担。 ||| Expenses incurred in performing this Contract shall be shared by both parties as agreed. ||| biz
未经甲方书面许可，乙方不得将本合同项下的工作分包给第三方。 ||| Without Party A's written consent, Party B shall not subcontract any work under this Contract to a third party. ||| biz
甲方迟延付款超过十五日的，乙方有权暂停提供服务。 ||| If Party A delays payment for more than fifteen days, Party B shall have the right to suspend its services. ||| biz
本合同未尽事宜，由双方另行协商解决。 ||| Matters not covered in this Contract shall be settled by both parties through further negotiation. ||| biz
双方同意以电子邮件作为有效的书面通知方式。 ||| The parties agree to use email as an effective means of written notice. ||| biz
本协议自双方签署之日起生效，有效期为两年。 ||| This Agreement shall take effect on the date of signature by both parties and remain in force for two years. ||| biz
任何一方违反本协议项下义务的，另一方有权要求赔偿由此造成的直接经济损失。 ||| If either party breaches its obligations under this Agreement, the other party shall have the right to claim compensation for the direct economic losses caused thereby. ||| biz
# --- finance / HR ---
本季度公司营收同比增长百分之十五。 ||| The company's revenue grew 15% year on year this quarter. ||| biz
请在本月底前完成报销申请。 ||| Please complete your reimbursement request before the end of this month. ||| biz
财务部将于每周二下午集中处理付款。 ||| The finance department processes payments on Tuesday afternoons. ||| biz
这笔费用需要部门经理审批后才能报销。 ||| This expense must be approved by the department manager before reimbursement. ||| biz
请核对发票金额与合同金额是否一致。 ||| Please check whether the invoice amount matches the contract amount. ||| biz
公司将为新员工提供为期一周的入职培训。 ||| The company will provide a one-week onboarding training for new employees. ||| biz
请在本周五前提交下个月的排班表。 ||| Please submit next month's schedule by this Friday. ||| biz
我们正在招聘一名有经验的产品经理。 ||| We are hiring an experienced product manager. ||| biz
这次调薪将从下个季度开始生效。 ||| This salary adjustment will take effect from next quarter. ||| biz
员工每年享有十天带薪年假。 ||| Employees are entitled to ten days of paid annual leave each year. ||| biz
面试安排在下周三上午十点。 ||| The interview is scheduled for next Wednesday at 10 a.m. ||| biz
请把个人简历发送到招聘邮箱。 ||| Please send your resume to the recruitment email address. ||| biz
这次审计发现三处流程问题。 ||| The audit found three process issues. ||| biz
风险可控，但我们需要加强内部监督。 ||| The risk is manageable, but we need to strengthen internal oversight. ||| biz
该笔款项已于昨日到账。 ||| The payment arrived in our account yesterday. ||| biz
请把报销单据按时间顺序整理好。 ||| Please sort the reimbursement receipts in chronological order. ||| biz
本月的预算已经用完，新的支出需要提前申请。 ||| This month's budget has been used up, and new spending needs to be requested in advance. ||| biz
# --- tech / IT docs ---
系统会在检测到异常时自动回滚到上一个稳定版本。 ||| The system automatically rolls back to the last stable version when it detects an abnormality. ||| tech
当请求超时时，API 会返回 504 状态码。 ||| The API returns a 504 status code when the request times out. ||| tech
请确保所有环境变量在部署前已正确配置。 ||| Please make sure all environment variables are properly configured before deployment. ||| tech
该接口默认返回 JSON 格式的数据。 ||| This API returns data in JSON format by default. ||| tech
如果令牌无效，服务器将拒绝请求并返回 401 状态码。 ||| If the token is invalid, the server rejects the request and returns a 401 status code. ||| tech
客户端应在重试前采用指数退避策略。 ||| The client should use exponential backoff before retrying. ||| tech
该服务在峰值负载下会自动扩容。 ||| The service scales out automatically under peak load. ||| tech
数据库迁移脚本必须具有幂等性。 ||| Database migration scripts must be idempotent. ||| tech
开启详细日志后，排查问题会更加容易。 ||| Enabling verbose logging makes troubleshooting easier. ||| tech
请定期备份数据，并将备份存储在异地。 ||| Please back up your data regularly and store the backups off-site. ||| tech
用户点击保存按钮后，系统会在后台同步数据。 ||| After the user clicks the Save button, the system syncs the data in the background. ||| tech
如果连接中断，任务会进入待重试队列。 ||| If the connection drops, the task is placed in a retry queue. ||| tech
该功能默认关闭，可在设置页面中开启。 ||| This feature is disabled by default and can be enabled on the settings page. ||| tech
请先阅读使用说明，再运行这个脚本。 ||| Please read the instructions before running this script. ||| tech
该接口的调用频率限制为每分钟一百次。 ||| The API is rate-limited to one hundred calls per minute. ||| tech
请在提交代码前运行单元测试。 ||| Please run the unit tests before committing the code. ||| tech
这个错误通常是由缺少依赖引起的。 ||| This error is usually caused by missing dependencies. ||| tech
请检查网络连接是否正常。 ||| Please check whether the network connection is working properly. ||| tech
系统将在每周日凌晨三点执行清理任务。 ||| The system runs the cleanup job at 3 a.m. every Sunday. ||| tech
缓存命中率下降时，页面响应时间会明显增加。 ||| When the cache hit rate drops, page response times increase significantly. ||| tech
请将所有敏感信息存储在环境变量中，而不是写死在代码里。 ||| Please store all sensitive information in environment variables rather than hard-coding it. ||| tech
该版本修复了若干已知的安全漏洞。 ||| This release fixes several known security vulnerabilities. ||| tech
部署前，请确认所有检查均已通过。 ||| Before deployment, please confirm that all checks have passed. ||| tech
日志文件超过五百兆时会被自动归档。 ||| Log files are automatically archived when they exceed 500 MB. ||| tech
该服务将于本周六凌晨进行计划内维护。 ||| The service will undergo scheduled maintenance early this Saturday morning. ||| tech
如果数据库连接失败，应用程序会尝试重新连接三次。 ||| If the database connection fails, the application attempts to reconnect three times. ||| tech
请在请求头中携带有效的访问令牌。 ||| Please include a valid access token in the request header. ||| tech
这个页面在移动设备上的加载速度较慢。 ||| This page loads slowly on mobile devices. ||| tech
新用户首次登录时需要修改初始密码。 ||| New users must change their initial password on first login. ||| tech
请确认您使用的浏览器版本不低于 11。 ||| Please make sure your browser version is 11 or higher. ||| tech
该命令会删除所有临时文件。 ||| This command deletes all temporary files. ||| tech
由于服务器负载过高，部分用户暂时无法登录。 ||| Some users are temporarily unable to log in due to high server load. ||| tech
开发团队正在修复这个缺陷，预计明天发布补丁。 ||| The development team is fixing this bug and expects to release a patch tomorrow. ||| tech
该文档介绍了接口的请求参数和返回格式。 ||| This document describes the request parameters and response format of the API. ||| tech
请使用最新版本的 SDK 进行集成。 ||| Please use the latest version of the SDK for integration. ||| tech
每个请求都必须包含时间戳和签名。 ||| Every request must include a timestamp and a signature. ||| tech
为了防止数据丢失，建议开启自动保存功能。 ||| To prevent data loss, we recommend enabling the auto-save feature. ||| tech
测试环境与生产环境的配置应保持一致。 ||| The configurations of the test and production environments should be consistent. ||| tech
错误信息应记录到日志中，方便后续排查。 ||| Error messages should be written to the log for later troubleshooting. ||| tech
该功能目前仅对付费用户开放。 ||| This feature is currently available only to paying users. ||| tech
请勿在公共网络下传输敏感数据。 ||| Do not transmit sensitive data over public networks. ||| tech
这个组件依赖另外两个模块。 ||| This component depends on two other modules. ||| tech
请重启服务使配置生效。 ||| Please restart the service to apply the configuration. ||| tech
用户可以在个人中心管理自己的订阅。 ||| Users can manage their subscriptions in the account center. ||| tech
如果请求参数缺失，接口将返回 400 错误。 ||| If a request parameter is missing, the API returns a 400 error. ||| tech
我们建议为每个租户使用独立的数据库。 ||| We recommend using a separate database for each tenant. ||| tech
该页面支持按日期筛选记录。 ||| This page supports filtering records by date. ||| tech
请确保上传的文件不超过十兆。 ||| Please make sure the uploaded file does not exceed 10 MB. ||| tech
该接口支持分页查询。 ||| This API supports paginated queries. ||| tech
这个问题的根本原因是内存泄漏。 ||| The root cause of this issue is a memory leak. ||| tech
请将所有错误上报给监控系统。 ||| Please report all errors to the monitoring system. ||| tech
每次发布前都需要更新变更日志。 ||| The changelog needs to be updated before every release. ||| tech
该字段为可选，但建议填写。 ||| This field is optional, but we recommend filling it in. ||| tech
如果请求超时，请检查网络链路和服务器负载。 ||| If the request times out, check the network path and server load. ||| tech
# --- product / manual ---
这款耳机采用主动降噪技术，单次充电可连续播放三十小时。 ||| These headphones feature active noise cancellation and can play for thirty hours on a single charge. ||| tech
本产品支持无线快充，充电十分钟可使用约五小时。 ||| This product supports fast wireless charging and provides about five hours of use after a ten-minute charge. ||| tech
请在使用前仔细阅读本说明书。 ||| Please read this manual carefully before use. ||| tech
请勿将设备暴露在高温或潮湿的环境中。 ||| Do not expose the device to high temperatures or moisture. ||| tech
首次使用前，请将电池充满。 ||| Please fully charge the battery before first use. ||| tech
按电源键三秒即可开机。 ||| Press and hold the power button for three seconds to turn on the device. ||| tech
设备连接成功后，指示灯会变为蓝色。 ||| Once the device is connected, the indicator light turns blue. ||| tech
清洁本产品前，请先断开电源。 ||| Disconnect the power before cleaning this product. ||| tech
本产品保修期为一年。 ||| This product comes with a one-year warranty. ||| tech
如遇质量问题，请凭购买凭证联系售后。 ||| If you encounter quality issues, please contact customer service with your proof of purchase. ||| tech
这款笔记本重量仅为一点二公斤，便于携带。 ||| This laptop weighs only 1.2 kilograms and is easy to carry. ||| tech
这款搅拌机配备六片不锈钢刀片，可拆洗。 ||| This blender comes with six stainless-steel blades and a removable, washable jar. ||| tech
请在通风良好的地方使用本设备。 ||| Please use this device in a well-ventilated area. ||| tech
包装内包含主机、充电线和说明书。 ||| The package includes the main unit, a charging cable, and a user manual. ||| tech
本产品适用于家庭和办公室场景。 ||| This product is suitable for both home and office use. ||| tech
请按照屏幕提示完成初始设置。 ||| Please follow the on-screen instructions to complete the initial setup. ||| tech
使用完毕后，请关闭电源并拔下插头。 ||| After use, please turn off the power and unplug the device. ||| tech
本设备可在零下十度至四十度的环境中正常工作。 ||| This device works properly at temperatures from -10°C to 40°C. ||| tech
请将产品存放在儿童接触不到的地方。 ||| Keep the product out of the reach of children. ||| tech
如需更换滤芯，请参考说明书第四章。 ||| To replace the filter, please refer to Chapter 4 of the manual. ||| tech
本产品已通过国家相关安全认证。 ||| This product has passed the relevant national safety certifications. ||| tech
这款冰箱采用节能设计，每天耗电不到一度。 ||| This refrigerator uses an energy-saving design and consumes less than one kilowatt-hour per day. ||| tech
请在水平稳定的台面上放置本设备。 ||| Please place the device on a flat, stable surface. ||| tech
本产品的实际续航时间可能因使用环境而异。 ||| Actual battery life may vary depending on the usage environment. ||| tech
打开包装后，请检查配件是否齐全。 ||| After opening the package, please check that all accessories are included. ||| tech
如需退货，请在收到商品后七日内联系我们。 ||| If you wish to return the item, please contact us within seven days of receiving it. ||| tech
本产品不适用于户外使用。 ||| This product is not intended for outdoor use. ||| tech
请勿自行拆卸或维修设备。 ||| Do not disassemble or repair the device yourself. ||| tech
这款音箱支持蓝牙 5.3，连接稳定。 ||| This speaker supports Bluetooth 5.3 for a stable connection. ||| tech
更新固件前，请确保设备电量充足。 ||| Before updating the firmware, please make sure the device has enough battery power. ||| tech
# --- daily / casual ---
你今晚有空吗？我们一起去吃饭吧。 ||| Are you free tonight? Let's go out for dinner. ||| life
抱歉，我来晚了，路上堵车了。 ||| Sorry I'm late. There was a lot of traffic on the way. ||| life
这周末你打算做什么？ ||| What are you going to do this weekend? ||| life
好久不见，你最近怎么样？ ||| Long time no see. How have you been? ||| life
我今天有点累，想早点休息。 ||| I'm a bit tired today and want to go to bed early. ||| life
别担心，这件事交给我吧。 ||| Don't worry. Leave this to me. ||| life
你能帮我看看这个句子翻译得对不对吗？ ||| Could you help me check whether this sentence is translated correctly? ||| life
明天会下雨，出门记得带伞。 ||| It's going to rain tomorrow, so remember to take an umbrella. ||| life
我们约在地铁站门口见吧。 ||| Let's meet at the entrance of the subway station. ||| life
这家餐厅的菜又便宜又好吃。 ||| The food at this restaurant is cheap and delicious. ||| life
麻烦你把窗户打开，好吗？ ||| Could you please open the window? ||| life
我明天早上要去医院做检查。 ||| I'm going to the hospital for a check-up tomorrow morning. ||| life
你能再说一遍吗？我没听清楚。 ||| Could you say that again? I didn't hear you clearly. ||| life
这个周末我打算在家收拾房间。 ||| I'm going to tidy up my room at home this weekend. ||| life
谢谢你的帮忙，改天我请你喝咖啡。 ||| Thank you for your help. I'll buy you a coffee sometime. ||| life
请问附近有便利店吗？ ||| Excuse me, is there a convenience store nearby? ||| life
我们下次再聊吧，我得去开会了。 ||| Let's talk later. I have to go to a meeting. ||| life
这条裙子很适合你。 ||| This dress looks great on you. ||| life
我忘了带钥匙，只能等家人回来。 ||| I forgot my keys and have to wait for my family to come home. ||| life
地铁上人很多，我们挤了半天才上去。 ||| The subway was so crowded that it took us a while to get on. ||| life
请把盐递给我一下。 ||| Could you pass me the salt? ||| life
我最近在学做饭，已经会做几道菜了。 ||| I've been learning to cook recently and can already make a few dishes. ||| life
要不要一起去公园散散步？ ||| Would you like to go for a walk in the park? ||| life
今晚的月亮真圆啊。 ||| The moon is so full tonight. ||| life
你记得带上身份证和护照。 ||| Remember to bring your ID card and passport. ||| life
这家店周末通常要排队。 ||| This restaurant usually has a queue at weekends. ||| life
我手机没电了，可以借你的充电器用一下吗？ ||| My phone is out of battery. Can I borrow your charger? ||| life
天气这么好，我们出去走走吧。 ||| The weather is so nice. Let's go out for a walk. ||| life
你已经等了很久了吗？ ||| Have you been waiting long? ||| life
别着急，时间还来得及。 ||| Don't rush. There's still enough time. ||| life
他把伞落在办公室了。 ||| He left his umbrella in the office. ||| life
你最近在追什么剧？ ||| What series have you been watching lately? ||| life
我们明天早上八点出发。 ||| We'll set off at eight tomorrow morning. ||| life
我真没想到会在这里遇见你。 ||| I didn't expect to run into you here. ||| life
请稍等，我马上回来。 ||| Please wait a moment. I'll be right back. ||| life
你说得对，我完全同意。 ||| You're right. I completely agree. ||| life
我打算下个月去成都旅游。 ||| I'm planning to travel to Chengdu next month. ||| life
周末的票已经卖完了。 ||| The tickets for the weekend are sold out. ||| life
这杯咖啡太烫了，我等会儿再喝。 ||| This coffee is too hot. I'll drink it later. ||| life
我们找个时间一起去看电影吧。 ||| Let's find some time to go to the movies together. ||| life
# --- customer service ---
请问有什么可以帮您？ ||| How may I help you? ||| life
您的问题我们已经记录，会尽快处理。 ||| We have noted your issue and will handle it as soon as possible. ||| life
非常抱歉，该商品目前缺货。 ||| We are very sorry, but this item is currently out of stock. ||| life
您的订单预计将在三到五个工作日内送达。 ||| Your order is expected to arrive within three to five business days. ||| life
如需修改收货地址，请在发货前联系我们。 ||| To change the delivery address, please contact us before shipment. ||| life
您可以在订单详情页面查看物流信息。 ||| You can check the shipping status on the order details page. ||| life
很抱歉，该优惠券已过期。 ||| We are sorry, but this coupon has expired. ||| life
您的退款将在审核通过后原路退回。 ||| Your refund will be returned to the original payment method after approval. ||| life
请提供您的订单号，以便我们为您查询。 ||| Please provide your order number so that we can look it up for you. ||| life
如需人工服务，请按零。 ||| For a human agent, please press zero. ||| life
我们已为您登记补发一件商品。 ||| We have arranged to send you a replacement item. ||| life
感谢您的耐心等待。 ||| Thank you for your patience. ||| life
该商品支持七天无理由退货。 ||| This item can be returned within seven days without a reason. ||| life
您的会员将于下月到期，请及时续费。 ||| Your membership will expire next month, so please renew it in time. ||| life
请您描述一下问题的具体情况。 ||| Could you describe the problem in more detail? ||| life
我们已经将您的问题升级给技术部门处理。 ||| We have escalated your issue to the technical team. ||| life
您的账户已被暂时冻结，请联系客服解锁。 ||| Your account has been temporarily frozen. Please contact customer service to unlock it. ||| life
请通过官网或 App 提交退款申请。 ||| Please submit your refund request through the official website or app. ||| life
很抱歉，我们没有权限查看您的个人信息。 ||| We are sorry, but we do not have access to your personal information. ||| life
您可以在两个工作日内收到我们的回复。 ||| You will receive our reply within two business days. ||| life
感谢您提出的宝贵建议，我们会认真考虑。 ||| Thank you for your valuable suggestion. We will consider it carefully. ||| life
订单已发出，无法取消。 ||| The order has already been shipped and cannot be canceled. ||| life
请检查您填写的手机号是否正确。 ||| Please check whether the phone number you entered is correct. ||| life
您的投诉我们已经受理，会在三天内给您答复。 ||| We have accepted your complaint and will get back to you within three days. ||| life
如有其他问题，欢迎随时咨询。 ||| If you have any other questions, please feel free to ask. ||| life
# --- travel / health / study / news ---
请问去火车站怎么走？ ||| Excuse me, how do I get to the train station? ||| life
我想订一张明天下午去上海的高铁票。 ||| I'd like to book a high-speed train ticket to Shanghai for tomorrow afternoon. ||| life
这趟航班预计延误两个小时。 ||| This flight is expected to be delayed by two hours. ||| life
请出示您的护照和登机牌。 ||| Please show your passport and boarding pass. ||| life
酒店入住时间是下午两点。 ||| Hotel check-in time is 2 p.m. ||| life
请问这附近有什么好玩的景点吗？ ||| Are there any interesting attractions nearby? ||| life
我最近睡眠不太好，白天总是没精神。 ||| I haven't been sleeping well lately and feel tired during the day. ||| life
医生建议我多喝水、多休息。 ||| The doctor advised me to drink more water and get more rest. ||| life
请按时服药，每天三次，饭后服用。 ||| Please take the medicine on time, three times a day, after meals. ||| life
他因为感冒请了两天假。 ||| He took two days off because he had a cold. ||| life
定期锻炼有助于保持身体健康。 ||| Regular exercise helps keep you healthy. ||| life
请问这个考试需要提前报名吗？ ||| Does this exam require registration in advance? ||| life
老师让我们明天交作业。 ||| The teacher asked us to hand in our homework tomorrow. ||| life
我打算下学期选修一门编程课。 ||| I plan to take a programming course next semester. ||| life
这本书值得一读，尤其适合初学者。 ||| This book is worth reading, especially for beginners. ||| life
学习一门新语言需要长期坚持。 ||| Learning a new language requires long-term persistence. ||| life
请把作业写在笔记本上，下周一交。 ||| Please write your homework in your notebook and hand it in next Monday. ||| life
这道题我不会做，你能给我讲讲吗？ ||| I can't solve this problem. Could you explain it to me? ||| life
会议室的投影仪好像坏了。 ||| The projector in the meeting room seems to be broken. ||| life
请把空调温度调低一点。 ||| Please turn the air conditioning down a little. ||| life
打印机没有纸了，我去加一些。 ||| The printer is out of paper. I'll go get some. ||| life
这份文件需要打印三份。 ||| We need three copies of this document. ||| life
我下周要出差三天。 ||| I'm going on a three-day business trip next week. ||| life
请帮我预订一间会议室。 ||| Please book a meeting room for me. ||| life
这份表格请用黑色签字笔填写。 ||| Please fill in this form with a black pen. ||| life
央行今日宣布下调存款准备金率零点五个百分点。 ||| The central bank announced today a 0.5-percentage-point cut in the reserve requirement ratio. ||| biz
国家统计局数据显示，上月社会消费品零售总额同比增长百分之六。 ||| Data from the National Bureau of Statistics shows that total retail sales of consumer goods rose 6% year on year last month. ||| biz
多地出台新政支持新能源汽车消费。 ||| Many places have introduced new policies to support consumption of new energy vehicles. ||| biz
受台风影响，沿海多个城市发布了橙色预警。 ||| Affected by the typhoon, several coastal cities have issued orange alerts. ||| life
据悉，该公司的季度营收超出市场预期。 ||| The company's quarterly revenue reportedly beat market expectations. ||| biz
教育部要求各地中小学严格控制书面作业总量。 ||| The Ministry of Education has required primary and secondary schools across the country to strictly control the total amount of written homework. ||| life
国产大模型厂商竞相推出低价服务，行业竞争日趋激烈。 ||| Domestic large-model providers are racing to launch low-cost services, and competition in the industry is intensifying. ||| tech
新能源汽车出口连续三个月创下新高。 ||| Exports of new energy vehicles have hit record highs for three consecutive months. ||| biz
本次降雨导致部分航班取消、多条高速公路临时封闭。 ||| The rainfall caused some flights to be canceled and several expressways to be temporarily closed. ||| life
海关数据显示，上月出口同比增长百分之八点五。 ||| Customs data shows that exports rose 8.5% year on year last month. ||| biz
多家银行宣布下调存款利率。 ||| Several banks have announced cuts in deposit rates. ||| biz
该款新手机将于下月正式上市。 ||| The new phone will officially go on sale next month. ||| tech
专家认为，下半年消费市场有望继续回暖。 ||| Experts believe the consumer market is expected to continue recovering in the second half of the year. ||| biz
报告指出，人工智能正在深刻改变制造业的生产方式。 ||| The report points out that artificial intelligence is profoundly changing the way manufacturing works. ||| tech
民航局表示，将进一步提升航班准点率。 ||| The civil aviation authority says it will further improve on-time flight performance. ||| life
近日，一项新研究揭示了睡眠不足对记忆力的影响。 ||| A new study recently revealed the impact of sleep deprivation on memory. ||| life
该市计划在未来三年新建二十所中小学。 ||| The city plans to build twenty new primary and secondary schools over the next three years. ||| life
会议决定，将原定于周五举行的活动推迟到下周。 ||| The meeting decided to postpone the event originally scheduled for Friday until next week. ||| biz
据当地媒体报道，事故未造成人员伤亡。 ||| According to local media, no casualties were reported in the accident. ||| life
该公司宣布，将在未来五年投资一百亿元用于研发。 ||| The company announced that it will invest 10 billion yuan in research and development over the next five years. ||| biz
受极端天气影响，部分地区农作物减产。 ||| Crop yields have fallen in some areas due to extreme weather. ||| life
今年上半年，全国铁路发送旅客同比增长百分之十二。 ||| In the first half of this year, railway passenger traffic rose 12% year on year. ||| biz
有关部门提醒消费者警惕虚假促销信息。 ||| The relevant authorities remind consumers to be alert to false promotional information. ||| life
该平台宣布自下月起调整服务费率。 ||| The platform announced that it will adjust its service fees starting next month. ||| tech
报告显示，城市空气质量较去年同期有所改善。 ||| The report shows that urban air quality has improved compared with the same period last year. ||| life
这项新技术可以显著降低数据中心的能耗。 ||| This new technology can significantly reduce the energy consumption of data centers. ||| tech
当地政府表示，将加大对小微企业的支持力度。 ||| The local government said it would increase support for small and micro businesses. ||| biz
比赛将于本周六在市中心体育场举行。 ||| The match will be held at the city center stadium this Saturday. ||| life
目前，救援工作仍在紧张进行中。 ||| Rescue efforts are still underway. ||| life
该政策将于明年一月一日起正式实施。 ||| The policy will officially take effect on January 1 next year. ||| biz
"""

PAIRS: list[tuple[str, str, str]] = [(c[0], c[1], c[2]) for c in _rows(PAIRS_RAW)]

# ===========================================================================
# 3. Daily-routine tense family (new subjects / actions / times)
# ===========================================================================
T_SUBJ_RAW = """
我 ||| I ||| 0
你 ||| you ||| 0
他 ||| he ||| 1
她 ||| she ||| 1
我们 ||| we ||| 0
他们 ||| they ||| 0
小明 ||| Xiaoming ||| 1
我姐姐 ||| my sister ||| 1
我哥哥 ||| my brother ||| 1
我的父母 ||| my parents ||| 0
我的朋友们 ||| my friends ||| 0
那个男孩 ||| that boy ||| 1
那个女孩 ||| that girl ||| 1
老师们 ||| the teachers ||| 0
学生们 ||| the students ||| 0
我的同事 ||| my colleague ||| 1
王先生 ||| Mr. Wang ||| 1
李女士 ||| Ms. Li ||| 1
孩子们 ||| the children ||| 0
我们全家 ||| my whole family ||| 0
我的邻居 ||| my neighbor ||| 1
他的父亲 ||| his father ||| 1
她的母亲 ||| her mother ||| 1
新来的实习生 ||| the new intern ||| 1
"""
T_SUBJ = [(c[0], c[1], c[2] == "1") for c in _rows(T_SUBJ_RAW)]

T_ACT_RAW = """
去公园散步 ||| go for a walk in the park ||| went for a walk in the park ||| goes for a walk in the park
去图书馆看书 ||| read books in the library ||| read books in the library ||| reads books in the library
去学校 ||| go to school ||| went to school ||| goes to school
在家做作业 ||| do homework at home ||| did homework at home ||| does homework at home
坐公交车上班 ||| take the bus to work ||| took the bus to work ||| takes the bus to work
去超市买东西 ||| go shopping at the supermarket ||| went shopping at the supermarket ||| goes shopping at the supermarket
在厨房做饭 ||| cook in the kitchen ||| cooked in the kitchen ||| cooks in the kitchen
在操场上踢足球 ||| play football on the playground ||| played football on the playground ||| plays football on the playground
在家看电视 ||| watch TV at home ||| watched TV at home ||| watches TV at home
给朋友写信 ||| write a letter to a friend ||| wrote a letter to a friend ||| writes a letter to a friend
打扫房间 ||| clean the room ||| cleaned the room ||| cleans the room
参观博物馆 ||| visit the museum ||| visited the museum ||| visits the museum
在公园跑步 ||| run in the park ||| ran in the park ||| runs in the park
听音乐 ||| listen to music ||| listened to music ||| listens to music
做晚饭 ||| cook dinner ||| cooked dinner ||| cooks dinner
洗衣服 ||| wash clothes ||| washed clothes ||| washes clothes
看电影 ||| watch a movie ||| watched a movie ||| watches a movie
在图书馆学习英语 ||| study English in the library ||| studied English in the library ||| studies English in the library
去健身房锻炼 ||| work out at the gym ||| worked out at the gym ||| works out at the gym
骑自行车上班 ||| ride a bike to work ||| rode a bike to work ||| rides a bike to work
喂猫 ||| feed the cat ||| fed the cat ||| feeds the cat
浇花 ||| water the flowers ||| watered the flowers ||| waters the flowers
遛狗 ||| walk the dog ||| walked the dog ||| walks the dog
去菜市场买菜 ||| buy vegetables at the market ||| bought vegetables at the market ||| buys vegetables at the market
打扫办公室 ||| clean the office ||| cleaned the office ||| cleans the office
参加线上会议 ||| join an online meeting ||| joined an online meeting ||| joins an online meeting
回复电子邮件 ||| reply to emails ||| replied to emails ||| replies to emails
整理文件 ||| organize the files ||| organized the files ||| organizes the files
写周报 ||| write the weekly report ||| wrote the weekly report ||| writes the weekly report
准备早餐 ||| prepare breakfast ||| prepared breakfast ||| prepares breakfast
洗车 ||| wash the car ||| washed the car ||| washes the car
去银行办事 ||| go to the bank ||| went to the bank ||| goes to the bank
去邮局寄包裹 ||| go to the post office to mail a package ||| went to the post office to mail a package ||| goes to the post office to mail a package
去医院看望朋友 ||| visit a friend in the hospital ||| visited a friend in the hospital ||| visits a friend in the hospital
去游泳 ||| go swimming ||| went swimming ||| goes swimming
打篮球 ||| play basketball ||| played basketball ||| plays basketball
去公园野餐 ||| have a picnic in the park ||| had a picnic in the park ||| has a picnic in the park
逛商场 ||| go shopping at the mall ||| went shopping at the mall ||| goes shopping at the mall
练钢琴 ||| practice the piano ||| practiced the piano ||| practices the piano
上网课 ||| take online classes ||| took online classes ||| takes online classes
给家人打电话 ||| call family ||| called family ||| calls family
去理发 ||| get a haircut ||| got a haircut ||| gets a haircut
坐地铁回家 ||| take the subway home ||| took the subway home ||| takes the subway home
去咖啡店买咖啡 ||| buy coffee at the café ||| bought coffee at the café ||| buys coffee at the café
在阳台上喝茶 ||| drink tea on the balcony ||| drank tea on the balcony ||| drinks tea on the balcony
去公园放风筝 ||| fly a kite in the park ||| flew a kite in the park ||| flies a kite in the park
坐火车去上海 ||| take the train to Shanghai ||| took the train to Shanghai ||| takes the train to Shanghai
去机场接朋友 ||| pick up a friend at the airport ||| picked up a friend at the airport ||| picks up a friend at the airport
"""
T_ACT = [(c[0], c[1], c[2], c[3]) for c in _rows(T_ACT_RAW)]
# (zh_act, base, past, 3rd-person)

T_TIME_RAW = """
每天 ||| every day ||| pres
每周 ||| every week ||| pres
每天早上 ||| every morning ||| pres
每天晚上 ||| every evening ||| pres
周末 ||| on weekends ||| pres
每周六 ||| every Saturday ||| pres
每周两次 ||| twice a week ||| pres
昨天 ||| yesterday ||| past
上周末 ||| last weekend ||| past
昨晚 ||| last night ||| past
上周 ||| last week ||| past
前天 ||| the day before yesterday ||| past
明天 ||| tomorrow ||| fut
下周 ||| next week ||| fut
下周末 ||| next weekend ||| fut
明天早上 ||| tomorrow morning ||| fut
下周一 ||| next Monday ||| fut
"""
T_TIME = [(c[0], c[1], c[2]) for c in _rows(T_TIME_RAW)]

# ===========================================================================
# 4. Imperative / request family: zh ||| base ||| -ing form
# ===========================================================================
VP_RAW = """
在周五前提交报告 ||| submit the report by Friday ||| submitting the report by Friday
确认会议时间 ||| confirm the meeting time ||| confirming the meeting time
查看附件中的文件 ||| check the attached file ||| checking the attached file
回复我的邮件 ||| reply to my email ||| replying to my email
把修改后的方案发给我 ||| send me the revised plan ||| sending me the revised plan
提前十分钟到达会议室 ||| arrive at the meeting room ten minutes early ||| arriving at the meeting room ten minutes early
关闭电脑后再离开 ||| turn off the computer before you leave ||| turning off the computer before you leave
在提交前检查所有字段 ||| check all fields before submitting ||| checking all fields before submitting
把文件保存到共享文件夹 ||| save the file to the shared folder ||| saving the file to the shared folder
通知相关部门负责人 ||| notify the head of the relevant department ||| notifying the head of the relevant department
带上您的身份证 ||| bring your ID card ||| bringing your ID card
在发票上注明订单号 ||| write the order number on the invoice ||| writing the order number on the invoice
确认收货地址是否正确 ||| confirm whether the delivery address is correct ||| confirming whether the delivery address is correct
在下周一之前完成测试 ||| finish the test before next Monday ||| finishing the test before next Monday
把会议改到下午三点 ||| move the meeting to 3 p.m. ||| moving the meeting to 3 p.m.
将结果发送给全体成员 ||| send the results to all team members ||| sending the results to all team members
在系统里更新您的联系方式 ||| update your contact details in the system ||| updating your contact details in the system
仔细阅读用户手册 ||| read the user manual carefully ||| reading the user manual carefully
按时服药 ||| take your medicine on time ||| taking your medicine on time
保持办公室安静 ||| keep the office quiet ||| keeping the office quiet
关灯并锁好门 ||| turn off the lights and lock the door ||| turning off the lights and locking the door
在表格上签字 ||| sign the form ||| signing the form
把垃圾扔到门外 ||| take the trash outside ||| taking the trash outside
帮助新同事熟悉环境 ||| help the new colleague get familiar with the office ||| helping the new colleague get familiar with the office
在周五前反馈意见 ||| give your feedback by Friday ||| giving your feedback by Friday
提前预订会议室的投影仪 ||| book the projector for the meeting room in advance ||| booking the projector for the meeting room in advance
备份重要数据 ||| back up important data ||| backing up important data
尽快回复客户的询问 ||| reply to the customer's inquiry as soon as possible ||| replying to the customer's inquiry as soon as possible
核对发票上的金额 ||| check the amount on the invoice ||| checking the amount on the invoice
把纸质文件归档 ||| file the paper documents ||| filing the paper documents
为明天的会议准备材料 ||| prepare the materials for tomorrow's meeting ||| preparing the materials for tomorrow's meeting
参加上午十点的培训 ||| attend the training at 10 a.m. ||| attending the training at 10 a.m.
更新项目进度表 ||| update the project schedule ||| updating the project schedule
提前告知我们您的安排 ||| let us know your plans in advance ||| letting us know your plans in advance
在离开前关好窗户 ||| close the windows before you leave ||| closing the windows before you leave
把钥匙还给前台 ||| return the key to the front desk ||| returning the key to the front desk
登录系统后修改初始密码 ||| change the initial password after logging in ||| changing the initial password after logging in
把这份合同传阅给法务部 ||| circulate this contract to the legal department ||| circulating this contract to the legal department
在月底前完成报销 ||| finish the reimbursement by the end of the month ||| finishing the reimbursement by the end of the month
为访客办理登记 ||| register the visitors ||| registering the visitors
保持手机畅通 ||| keep your phone on ||| keeping your phone on
提前五分钟到达会场 ||| arrive at the venue five minutes early ||| arriving at the venue five minutes early
将您的意见填写在表格中 ||| write your comments in the form ||| writing your comments in the form
在下班前确认订单 ||| confirm the order before you leave work ||| confirming the order before you leave work
把空调调到二十六度 ||| set the air conditioner to 26 degrees ||| setting the air conditioner to 26 degrees
更新您的浏览器版本 ||| update your browser version ||| updating your browser version
"""
VP = [(c[0], c[1], c[2]) for c in _rows(VP_RAW)]

IF_CLAUSES_RAW = """
有任何问题 ||| have any questions
需要进一步的信息 ||| need further information
无法参加会议 ||| cannot attend the meeting
发现任何错误 ||| find any errors
需要帮助 ||| need any help
想修改订单 ||| want to change the order
收到包裹 ||| receive the package
需要更改时间 ||| need to change the time
对报价有疑问 ||| have questions about the quotation
遇到任何问题 ||| run into any problems
需要延长截止日期 ||| need to extend the deadline
无法按时付款 ||| cannot make the payment on time
"""
IF_CLAUSES = [(c[0], c[1]) for c in _rows(IF_CLAUSES_RAW)]
IF_RESPONSES_RAW = """
请及时与我们联系 ||| please contact us promptly
请提前告知我们 ||| please let us know in advance
请尽快回复本邮件 ||| please reply to this email as soon as possible
请随时联系我 ||| please feel free to contact me
请再次确认相关信息 ||| please double-check the relevant information
请提供更多细节 ||| please provide more details
请拨打客服电话 ||| please call our customer service hotline
请在周五前告知 ||| please let us know by Friday
"""
IF_RESPONSES = [(c[0], c[1]) for c in _rows(IF_RESPONSES_RAW)]

# ===========================================================================
# 5. Tech behaviour family: subject + 3rd-person verb + condition
#    verb rows: zh ||| en ||| category
#    cond rows: zh ||| en ||| allowed categories (comma separated)
# ===========================================================================
TECH_SUBJ_RAW = """
系统 ||| The system
API ||| The API
服务器 ||| The server
服务 ||| The service
客户端 ||| The client
数据库 ||| The database
任务 ||| The job
调度器 ||| The scheduler
缓存 ||| The cache
网关 ||| The gateway
应用 ||| The application
平台 ||| The platform
"""
TECH_SUBJ = [(c[0], c[1]) for c in _rows(TECH_SUBJ_RAW)]

TECH_VERB_RAW = """
返回 429 状态码 ||| returns a 429 status code ||| status
返回 400 错误码 ||| returns a 400 error code ||| status
返回 401 状态码 ||| returns a 401 status code ||| status
返回 403 状态码 ||| returns a 403 status code ||| status
返回 404 状态码 ||| returns a 404 status code ||| status
返回 500 状态码 ||| returns a 500 status code ||| status
返回 503 状态码 ||| returns a 503 status code ||| status
返回 504 状态码 ||| returns a 504 status code ||| status
记录错误日志 ||| logs the error ||| error
记录失败原因 ||| records the reason for the failure ||| error
拒绝该请求 ||| rejects the request ||| error
拒绝重复的请求 ||| rejects duplicate requests ||| error
校验请求参数 ||| validates the request parameters ||| data
自动重试三次 ||| retries automatically three times ||| retry
重试失败的请求 ||| retries the failed request ||| retry
把任务重新加入队列 ||| puts the job back in the queue ||| retry
将错误上报给调用方 ||| reports the error to the caller ||| retry
将结果写入缓存 ||| writes the result to the cache ||| cache
缓存查询结果 ||| caches the query result ||| cache
删除过期的缓存 ||| deletes the expired cache ||| cache
发送通知邮件 ||| sends a notification email ||| notify
触发一次告警 ||| triggers an alert ||| notify
在后台同步数据 ||| syncs the data in the background ||| data
按时间排序返回结果 ||| returns the results sorted by time ||| data
跳过无效的输入 ||| skips invalid input ||| clean
跳过重复的记录 ||| skips duplicate records ||| clean
清理过期的临时文件 ||| cleans up expired temporary files ||| clean
自动回滚到上一个稳定版本 ||| rolls back to the previous stable version ||| state
更新任务状态 ||| updates the job status ||| state
关闭当前连接 ||| closes the current connection ||| state
重新加载配置文件 ||| reloads the configuration file ||| state
开启详细日志 ||| enables verbose logging ||| state
限制请求频率 ||| limits the request rate ||| auth
拒绝没有令牌的请求 ||| rejects requests without a token ||| auth
生成临时访问令牌 ||| generates a temporary access token ||| auth
刷新访问令牌 ||| refreshes the access token ||| auth
释放占用的内存 ||| releases the occupied memory ||| clean
关闭空闲连接 ||| closes idle connections ||| state
"""
TECH_VERB = [(c[0], c[1], c[2]) for c in _rows(TECH_VERB_RAW)]

TECH_COND_RAW = """
请求超时时 ||| when the request times out ||| status,error,retry,notify
请求参数缺失时 ||| when a request parameter is missing ||| status,error,data
令牌无效时 ||| when the token is invalid ||| status,error,auth
客户端超出速率限制时 ||| when the client exceeds the rate limit ||| status,error,auth
任务完成后 ||| after the job finishes ||| notify,clean,state,data
任务失败时 ||| when the job fails ||| error,retry,notify,state
队列已满时 ||| when the queue is full ||| status,error,retry,notify
数据库连接失败时 ||| when the database connection fails ||| error,retry,notify
缓存未命中时 ||| when the cache misses ||| cache,data
磁盘空间不足时 ||| when disk space runs low ||| error,notify,clean,state
配置文件发生变化时 ||| when the configuration file changes ||| state,data
服务启动时 ||| when the service starts ||| state,clean
收到新请求时 ||| when a new request arrives ||| data,error,auth,cache
检测到异常时 ||| when an abnormality is detected ||| error,notify,state,retry
连接中断时 ||| when the connection drops ||| error,retry,state,notify
并发请求超过阈值时 ||| when concurrent requests exceed the threshold ||| status,error,retry,notify
用户点击保存按钮后 ||| after the user clicks the Save button ||| data,cache,notify
上传的文件超过限制时 ||| when the uploaded file exceeds the limit ||| status,error,notify
登录失败次数过多时 ||| when there are too many failed login attempts ||| status,error,auth,notify
响应时间超过一秒时 ||| when the response time exceeds one second ||| error,notify,state,retry
请求头缺少时间戳时 ||| when the timestamp is missing from the request header ||| status,error,auth
会话过期时 ||| when the session expires ||| auth,state,notify,error
待重试的任务超过一百个时 ||| when more than one hundred jobs are waiting to be retried ||| error,notify,state
检测到重复记录时 ||| when a duplicate record is detected ||| clean,data,error,state
用户退出登录时 ||| when the user logs out ||| clean,cache,state,auth
新版本部署完成后 ||| after the new version is deployed ||| state,clean,notify,data
任务执行时间超过十分钟时 ||| when a job runs for more than ten minutes ||| error,notify,retry,state
收到取消指令时 ||| when a cancel command is received ||| state,retry,notify,clean
"""
TECH_COND = [(c[0], c[1], set(c[2].split(","))) for c in _rows(TECH_COND_RAW)]

# ===========================================================================
# 6. Contract obligation family
# ===========================================================================
CON_ACTION_RAW = """
支付发票金额 ||| pay the invoice amount
交付货物 ||| deliver the goods
完成整改 ||| complete the rectification
退还货款 ||| refund the payment
提供相关证明材料 ||| provide the relevant supporting documents
提交书面报告 ||| submit a written report
书面回复 ||| respond in writing
赔偿全部损失 ||| compensate for all losses
办理保险手续 ||| complete the insurance procedures
移交相关文件 ||| hand over the relevant documents
完成项目验收 ||| complete the project acceptance
支付违约金 ||| pay liquidated damages
通知另一方 ||| notify the other party
履行合同义务 ||| perform its obligations under this Contract
开具发票 ||| issue an invoice
完成交付 ||| complete the delivery
确定交付日期 ||| confirm the delivery date
提供技术支持 ||| provide technical support
归还设备 ||| return the equipment
结清全部费用 ||| settle all fees
提供培训服务 ||| provide training services
完成维修 ||| complete the repair
补足差额 ||| make up the difference
"""
CON_ACTION = [(c[0], c[1]) for c in _rows(CON_ACTION_RAW)]

CON_TIME_RAW = """
收到书面通知后 ||| after receiving written notice
收到付款后 ||| after receiving payment
收到发票后 ||| after receiving the invoice
收到货物后 ||| after receiving the goods
收到报告后 ||| after receiving the report
签署本合同后 ||| after signing this Contract
"""
CON_TIME = [(c[0], c[1]) for c in _rows(CON_TIME_RAW)]
CON_DUR = [
    ("3", "三", "three"), ("5", "五", "five"), ("7", "七", "seven"),
    ("10", "十", "ten"), ("15", "十五", "fifteen"), ("30", "三十", "thirty"),
]
CON_UNIT = [("工作日", "business days"), ("日", "days"), ("自然日", "calendar days")]

# ===========================================================================
# 7. Meeting / schedule family
# ===========================================================================
EVENT_RAW = """
会议 ||| meeting
产品评审会 ||| product review meeting
项目周会 ||| weekly project meeting
客户沟通会 ||| client call
培训 ||| training session
面试 ||| interview
发布会 ||| press conference
技术分享会 ||| tech sharing session
季度总结会 ||| quarterly review meeting
供应商会议 ||| supplier meeting
"""
EVENTS = [(c[0], c[1]) for c in _rows(EVENT_RAW)]
DAYS_RAW = """
周一 ||| Monday
周二 ||| Tuesday
周三 ||| Wednesday
周四 ||| Thursday
周五 ||| Friday
本周五 ||| this Friday
本周三 ||| this Wednesday
下周一 ||| next Monday
下周二 ||| next Tuesday
下周三 ||| next Wednesday
下周四 ||| next Thursday
下周五 ||| next Friday
下周一上午 ||| next Monday morning
下周三下午 ||| next Wednesday afternoon
周五下午 ||| Friday afternoon
周四上午 ||| Thursday morning
"""
DAYS = [(c[0], c[1]) for c in _rows(DAYS_RAW)]
REASONS_RAW = """
天气原因 ||| the weather
日程冲突 ||| a scheduling conflict
场地问题 ||| a venue issue
主讲人临时有事 ||| the speaker's scheduling conflict
技术故障 ||| a technical problem
参会人数过多 ||| the large number of attendees
重要客户来访 ||| a visit from an important client
公共假期 ||| the public holiday
"""
REASONS = [(c[0], c[1]) for c in _rows(REASONS_RAW)]
TIMES_RAW = """
上午十点 ||| 10 a.m.
下午两点 ||| 2 p.m.
下午三点半 ||| 3:30 p.m.
上午九点 ||| 9 a.m.
下午四点 ||| 4 p.m.
上午十一点 ||| 11 a.m.
下午一点 ||| 1 p.m.
上午八点半 ||| 8:30 a.m.
"""
TIMES = [(c[0], c[1]) for c in _rows(TIMES_RAW)]
PLACES_RAW = """
三楼会议室 ||| the meeting room on the third floor
大礼堂 ||| the main hall
线上 ||| online
公司总部 ||| the company headquarters
第一会议室 ||| Meeting Room 1
培训中心 ||| the training center
"""
PLACES = [(c[0], c[1]) for c in _rows(PLACES_RAW)]

# ===========================================================================
# 8. News attribution family
# ===========================================================================
NEWS_SOURCE_RAW = """
国家统计局 ||| the National Bureau of Statistics ||| data
央行 ||| the central bank ||| data
教育部 ||| the Ministry of Education ||| announce
海关总署 ||| the General Administration of Customs ||| data
工信部 ||| the Ministry of Industry and Information Technology ||| announce
交通运输部 ||| the Ministry of Transport ||| announce
国家发改委 ||| the National Development and Reform Commission ||| announce
该公司的公告 ||| the company's announcement ||| data
一份行业报告 ||| an industry report ||| data
当地媒体 ||| local media ||| announce
"""
NEWS_SOURCE = [(c[0], c[1], c[2]) for c in _rows(NEWS_SOURCE_RAW)]
NEWS_CONTENT_RAW = """
上月出口同比增长百分之八点五 ||| exports rose 8.5% year on year last month ||| 1
本季度社会消费品零售总额同比增长百分之六 ||| total retail sales of consumer goods grew 6% year on year this quarter ||| 1
新能源汽车销量连续三个月创新高 ||| sales of new energy vehicles hit record highs for three consecutive months ||| 1
上半年全国居民人均可支配收入同比增长百分之五点三 ||| per capita disposable income rose 5.3% year on year in the first half of the year ||| 1
今年前三季度全国一般公共预算收入同比增长百分之八 ||| general public budget revenue grew 8% year on year in the first three quarters ||| 1
城市空气质量较去年同期有所改善 ||| urban air quality has improved compared with the same period last year ||| 1
人工智能正在深刻改变制造业的生产方式 ||| artificial intelligence is profoundly changing the way manufacturing works ||| 0
下半年消费市场有望继续回暖 ||| the consumer market is expected to continue recovering in the second half of the year ||| 0
该政策将于明年一月一日起正式实施 ||| the policy will officially take effect on January 1 next year ||| 0
全国铁路发送旅客同比增长百分之十二 ||| railway passenger traffic rose 12% year on year ||| 1
多地出台政策支持新能源汽车消费 ||| many places have introduced policies to support new energy vehicle consumption ||| 0
该平台自下月起调整服务费率 ||| the platform will adjust its service fees starting next month ||| 0
救援工作仍在紧张进行中 ||| rescue efforts are still underway ||| 0
事故未造成人员伤亡 ||| no casualties were reported in the accident ||| 0
部分航班因恶劣天气取消 ||| some flights were canceled due to severe weather ||| 0
多家银行下调存款利率 ||| several banks have cut deposit rates ||| 0
该款新手机将于下月上市 ||| the new phone will go on sale next month ||| 0
新建二十所中小学的计划已获批准 ||| the plan to build twenty new primary and secondary schools has been approved ||| 0
该项目预计明年上半年完工 ||| the project is expected to be completed in the first half of next year ||| 0
该研究揭示了睡眠不足对记忆力的影响 ||| the study revealed the impact of sleep deprivation on memory ||| 0
该技术可显著降低数据中心的能耗 ||| the technology can significantly reduce the energy consumption of data centers ||| 0
小微企业将获得更多政策支持 ||| small and micro businesses will receive more policy support ||| 0
本次降雨导致部分路段积水 ||| the rainfall caused flooding on some roads ||| 0
比赛将于本周六在市中心体育场举行 ||| the match will be held at the city center stadium this Saturday ||| 0
"""
NEWS_CONTENT = [(c[0], c[1], c[2] == "1") for c in _rows(NEWS_CONTENT_RAW)]

# ===========================================================================
# 9. Vocabulary bank: word ||| synonym ||| antonym ||| group ||| pos ||| gloss
#    Groups are semantic clusters; distractors for synonym/antonym/definition
#    MCQs never come from the same group, so no "two right answers" items.
# ===========================================================================
VOCAB_RAW = """
abundant ||| plentiful ||| scarce ||| qty ||| adj ||| existing in large amounts
scarce ||| rare ||| plentiful ||| qty ||| adj ||| available only in small amounts
ample ||| plentiful ||| insufficient ||| qty ||| adj ||| more than enough
meager ||| scanty ||| abundant ||| qty ||| adj ||| small in amount and less than expected
numerous ||| many ||| few ||| qty ||| adj ||| great in number
sparse ||| scattered ||| dense ||| qty ||| adj ||| spread out thinly
dense ||| thick ||| sparse ||| qty ||| adj ||| closely packed together
vast ||| huge ||| tiny ||| qty ||| adj ||| extremely large in size
minuscule ||| tiny ||| huge ||| qty ||| adj ||| extremely small
enormous ||| huge ||| tiny ||| qty ||| adj ||| very large in size
frequent ||| recurrent ||| occasional ||| qty ||| adj ||| happening often
occasional ||| infrequent ||| frequent ||| qty ||| adj ||| happening from time to time
significant ||| important ||| trivial ||| importance ||| adj ||| large or important enough to matter
trivial ||| unimportant ||| significant ||| importance ||| adj ||| of little importance
substantial ||| considerable ||| minor ||| importance ||| adj ||| large in amount or importance
negligible ||| trivial ||| significant ||| importance ||| adj ||| so small as to be unimportant
essential ||| necessary ||| optional ||| importance ||| adj ||| absolutely needed
necessary ||| required ||| optional ||| importance ||| adj ||| needed in order to achieve something
optional ||| voluntary ||| mandatory ||| importance ||| adj ||| not required
mandatory ||| compulsory ||| optional ||| importance ||| adj ||| required by a rule or law
compulsory ||| required ||| voluntary ||| importance ||| adj ||| required by a rule or law
crucial ||| vital ||| minor ||| importance ||| adj ||| extremely important
vital ||| essential ||| trivial ||| importance ||| adj ||| necessary for success or life
minor ||| small ||| major ||| importance ||| adj ||| small in importance or degree
major ||| principal ||| minor ||| importance ||| adj ||| very large or important
primary ||| main ||| secondary ||| importance ||| adj ||| most important
secondary ||| subordinate ||| primary ||| importance ||| adj ||| less important than something else
dominant ||| prevailing ||| subordinate ||| importance ||| adj ||| more important or powerful than others
inferior ||| worse ||| superior ||| importance ||| adj ||| lower in quality
superior ||| better ||| inferior ||| importance ||| adj ||| higher in quality
valuable ||| precious ||| worthless ||| value ||| adj ||| worth a lot
precious ||| valuable ||| worthless ||| value ||| adj ||| of great value
worthless ||| valueless ||| valuable ||| value ||| adj ||| having no value
comprehensive ||| complete ||| partial ||| complete ||| adj ||| including all or nearly all parts
complete ||| whole ||| partial ||| complete ||| adj ||| having all parts
partial ||| incomplete ||| complete ||| complete ||| adj ||| not complete
thorough ||| complete ||| superficial ||| complete ||| adj ||| careful and covering every detail
superficial ||| shallow ||| thorough ||| complete ||| adj ||| not deep or serious
entire ||| whole ||| partial ||| complete ||| adj ||| with no part left out
meticulous ||| extremely careful ||| careless ||| care ||| adj ||| very careful about details
diligent ||| hardworking ||| lazy ||| care ||| adj ||| showing steady effort
cautious ||| careful ||| reckless ||| care ||| adj ||| careful to avoid risk
careless ||| negligent ||| meticulous ||| care ||| adj ||| not paying enough attention
negligent ||| careless ||| diligent ||| care ||| adj ||| failing to take proper care
reckless ||| rash ||| cautious ||| care ||| adj ||| acting without thinking of danger
rigorous ||| strict ||| lax ||| care ||| adj ||| very careful and thorough
lax ||| negligent ||| strict ||| care ||| adj ||| not strict enough
lazy ||| idle ||| diligent ||| care ||| adj ||| unwilling to work
hardworking ||| diligent ||| lazy ||| care ||| adj ||| putting a lot of effort into work
prompt ||| punctual ||| late ||| punctual ||| adj ||| done or arriving without delay
punctual ||| on time ||| late ||| punctual ||| adj ||| arriving at the expected time
tardy ||| late ||| punctual ||| punctual ||| adj ||| arriving after the expected time
deteriorate ||| worsen ||| improve ||| change ||| verb ||| become worse
improve ||| enhance ||| worsen ||| change ||| verb ||| make or become better
worsen ||| aggravate ||| improve ||| change ||| verb ||| make or become worse
aggravate ||| worsen ||| alleviate ||| change ||| verb ||| make a bad situation worse
alleviate ||| relieve ||| aggravate ||| change ||| verb ||| make pain or a problem less severe
relieve ||| ease ||| aggravate ||| change ||| verb ||| reduce pain or distress
mitigate ||| lessen ||| aggravate ||| change ||| verb ||| reduce the seriousness of something
exacerbate ||| worsen ||| alleviate ||| change ||| verb ||| make a problem worse
enhance ||| improve ||| diminish ||| change ||| verb ||| improve the quality or value of
diminish ||| decrease ||| increase ||| change ||| verb ||| make or become smaller
expand ||| grow ||| shrink ||| change ||| verb ||| become larger
shrink ||| contract ||| expand ||| change ||| verb ||| become smaller
decline ||| decrease ||| increase ||| change ||| verb ||| become smaller or fewer
surge ||| increase ||| drop ||| change ||| verb ||| increase suddenly and strongly
escalate ||| intensify ||| de-escalate ||| change ||| verb ||| become more serious
obsolete ||| outdated ||| modern ||| modernity ||| adj ||| no longer used or useful
outdated ||| obsolete ||| current ||| modernity ||| adj ||| no longer useful or fashionable
modern ||| contemporary ||| ancient ||| modernity ||| adj ||| relating to the present time
ancient ||| old ||| modern ||| modernity ||| adj ||| belonging to the distant past
novel ||| new ||| familiar ||| modernity ||| adj ||| new and original
innovative ||| creative ||| conventional ||| modernity ||| adj ||| introducing new ideas
conventional ||| traditional ||| novel ||| modernity ||| adj ||| following what is usual
transparent ||| clear ||| opaque ||| clarity ||| adj ||| easy to see through or understand
opaque ||| unclear ||| transparent ||| clarity ||| adj ||| not able to be seen through
clear ||| obvious ||| unclear ||| clarity ||| adj ||| easy to understand
obvious ||| evident ||| unclear ||| clarity ||| adj ||| easy to see or understand
evident ||| obvious ||| hidden ||| clarity ||| adj ||| clearly seen or understood
hidden ||| concealed ||| visible ||| clarity ||| adj ||| not able to be seen
concealed ||| hidden ||| revealed ||| clarity ||| adj ||| kept out of sight
visible ||| noticeable ||| invisible ||| clarity ||| adj ||| able to be seen
invisible ||| unseen ||| visible ||| clarity ||| adj ||| not able to be seen
vague ||| unclear ||| explicit ||| clarity ||| adj ||| not clear in meaning
ambiguous ||| unclear ||| clear ||| clarity ||| adj ||| having more than one possible meaning
explicit ||| clear ||| vague ||| clarity ||| adj ||| stated clearly and in detail
coherent ||| logical ||| incoherent ||| clarity ||| adj ||| clear and well organised
candid ||| frank ||| evasive ||| truth ||| adj ||| honest and direct
frank ||| honest ||| evasive ||| truth ||| adj ||| open and honest
honest ||| truthful ||| dishonest ||| truth ||| adj ||| telling the truth
truthful ||| honest ||| dishonest ||| truth ||| adj ||| saying what is true
deceptive ||| misleading ||| honest ||| truth ||| adj ||| intended to make people believe something false
misleading ||| deceptive ||| accurate ||| truth ||| adj ||| giving a false impression
accurate ||| correct ||| inaccurate ||| truth ||| adj ||| correct and exact
erroneous ||| incorrect ||| accurate ||| truth ||| adj ||| wrong
flawed ||| imperfect ||| flawless ||| truth ||| adj ||| having a fault
flawless ||| perfect ||| flawed ||| truth ||| adj ||| without any fault
plausible ||| believable ||| implausible ||| truth ||| adj ||| seeming reasonable or likely
credible ||| believable ||| implausible ||| truth ||| adj ||| able to be believed
dubious ||| questionable ||| certain ||| truth ||| adj ||| doubtful
feasible ||| possible ||| impossible ||| feasible ||| adj ||| able to be done
impossible ||| unachievable ||| feasible ||| feasible ||| adj ||| not able to be done
viable ||| workable ||| impractical ||| feasible ||| adj ||| able to work successfully
impractical ||| unworkable ||| practical ||| feasible ||| adj ||| not sensible or possible to use
pragmatic ||| practical ||| idealistic ||| feasible ||| adj ||| dealing with problems in a practical way
practical ||| realistic ||| theoretical ||| feasible ||| adj ||| useful and sensible in real situations
theoretical ||| abstract ||| practical ||| feasible ||| adj ||| based on ideas rather than practice
idealistic ||| unrealistic ||| pragmatic ||| feasible ||| adj ||| believing in perfect ideas rather than reality
realistic ||| practical ||| unrealistic ||| feasible ||| adj ||| sensible about what is possible
benevolent ||| kind ||| cruel ||| kind ||| adj ||| kind and wishing to help others
kind ||| considerate ||| cruel ||| kind ||| adj ||| caring about others
cruel ||| heartless ||| benevolent ||| kind ||| adj ||| causing pain or suffering
generous ||| charitable ||| selfish ||| kind ||| adj ||| willing to give
selfish ||| greedy ||| generous ||| kind ||| adj ||| caring only about oneself
resilient ||| tough ||| fragile ||| strong ||| adj ||| able to recover quickly from difficulty
fragile ||| delicate ||| sturdy ||| strong ||| adj ||| easily broken
sturdy ||| robust ||| fragile ||| strong ||| adj ||| strong and not easily damaged
robust ||| strong ||| weak ||| strong ||| adj ||| strong and healthy
vulnerable ||| exposed ||| protected ||| strong ||| adj ||| easily hurt or harmed
strong ||| powerful ||| weak ||| strong ||| adj ||| having great physical power
weak ||| frail ||| strong ||| strong ||| adj ||| not physically strong
reluctant ||| unwilling ||| eager ||| willing ||| adj ||| not willing to do something
eager ||| keen ||| reluctant ||| willing ||| adj ||| very willing and interested
willing ||| ready ||| reluctant ||| willing ||| adj ||| happy to do something
unwilling ||| reluctant ||| willing ||| willing ||| adj ||| not wanting to do something
indifferent ||| unconcerned ||| interested ||| willing ||| adj ||| having no interest
enthusiastic ||| eager ||| apathetic ||| willing ||| adj ||| showing strong interest
apathetic ||| indifferent ||| enthusiastic ||| willing ||| adj ||| showing no interest
stubborn ||| obstinate ||| flexible ||| rigid ||| adj ||| refusing to change one's mind
flexible ||| adaptable ||| rigid ||| rigid ||| adj ||| able to change easily
rigid ||| strict ||| flexible ||| rigid ||| adj ||| not able to change
adaptable ||| flexible ||| rigid ||| rigid ||| adj ||| able to adjust to new conditions
blunt ||| direct ||| tactful ||| manner ||| adj ||| saying things in a very direct way
tactful ||| diplomatic ||| blunt ||| manner ||| adj ||| careful not to offend people
polite ||| courteous ||| rude ||| manner ||| adj ||| behaving in a respectful way
rude ||| impolite ||| polite ||| manner ||| adj ||| not polite
humble ||| modest ||| arrogant ||| modesty ||| adj ||| not thinking you are better than others
modest ||| humble ||| boastful ||| modesty ||| adj ||| not talking proudly about yourself
arrogant ||| haughty ||| humble ||| modesty ||| adj ||| feeling better than other people
boastful ||| bragging ||| modest ||| modesty ||| adj ||| talking with too much pride
difficult ||| challenging ||| easy ||| difficulty ||| adj ||| hard to do
challenging ||| demanding ||| simple ||| difficulty ||| adj ||| difficult in an interesting way
effortless ||| easy ||| difficult ||| difficulty ||| adj ||| needing little effort
complex ||| complicated ||| simple ||| difficulty ||| adj ||| having many parts
complicated ||| complex ||| simple ||| difficulty ||| adj ||| difficult to understand
simple ||| easy ||| complex ||| difficulty ||| adj ||| easy to understand or do
impassable ||| blocked ||| passable ||| access ||| adj ||| impossible to travel through
accessible ||| reachable ||| inaccessible ||| access ||| adj ||| easy to reach or enter
reachable ||| accessible ||| unreachable ||| access ||| adj ||| able to be reached
inevitable ||| unavoidable ||| avoidable ||| inevitable ||| adj ||| certain to happen
unavoidable ||| inevitable ||| preventable ||| inevitable ||| adj ||| impossible to prevent
temporary ||| short-lived ||| permanent ||| time ||| adj ||| lasting only a short time
permanent ||| lasting ||| temporary ||| time ||| adj ||| lasting for a long time
simultaneous ||| concurrent ||| sequential ||| time ||| adj ||| happening at the same time
gradual ||| slow ||| sudden ||| time ||| adj ||| happening slowly over time
abrupt ||| sudden ||| gradual ||| time ||| adj ||| sudden and unexpected
imminent ||| impending ||| distant ||| time ||| adj ||| about to happen very soon
scrutinize ||| examine ||| ignore ||| perception ||| verb ||| examine closely
examine ||| inspect ||| ignore ||| perception ||| verb ||| look at carefully
inspect ||| examine ||| overlook ||| perception ||| verb ||| look at closely
overlook ||| ignore ||| notice ||| perception ||| verb ||| fail to notice
notice ||| observe ||| ignore ||| perception ||| verb ||| become aware of
ignore ||| disregard ||| notice ||| perception ||| verb ||| pay no attention to
reveal ||| disclose ||| conceal ||| perception ||| verb ||| make known
conceal ||| hide ||| reveal ||| perception ||| verb ||| keep from being seen
clarify ||| explain ||| confuse ||| perception ||| verb ||| make something clear
explain ||| elucidate ||| confuse ||| perception ||| verb ||| make something clear to someone
demonstrate ||| show ||| conceal ||| perception ||| verb ||| show clearly
indicate ||| suggest ||| conceal ||| perception ||| verb ||| show or point to
imply ||| hint ||| state ||| perception ||| verb ||| suggest without saying directly
compel ||| force ||| deter ||| persuasion ||| verb ||| make someone do something
force ||| coerce ||| persuade ||| persuasion ||| verb ||| make someone do something against their will
persuade ||| convince ||| dissuade ||| persuasion ||| verb ||| make someone agree
convince ||| persuade ||| dissuade ||| persuasion ||| verb ||| make someone believe something
deter ||| discourage ||| encourage ||| persuasion ||| verb ||| make someone less likely to do something
encourage ||| support ||| discourage ||| persuasion ||| verb ||| give someone confidence to do something
prohibit ||| forbid ||| permit ||| persuasion ||| verb ||| officially do not allow
permit ||| allow ||| prohibit ||| persuasion ||| verb ||| officially allow
restrict ||| limit ||| liberate ||| persuasion ||| verb ||| keep within limits
limit ||| restrict ||| expand ||| persuasion ||| verb ||| keep below a certain amount
compelling ||| convincing ||| unconvincing ||| persuasive ||| adj ||| very convincing
convincing ||| persuasive ||| unconvincing ||| persuasive ||| adj ||| able to make someone believe something
persuasive ||| convincing ||| unconvincing ||| persuasive ||| adj ||| good at making people agree
safe ||| secure ||| dangerous ||| risk ||| adj ||| free from harm
secure ||| safe ||| insecure ||| risk ||| adj ||| free from danger
dangerous ||| hazardous ||| safe ||| risk ||| adj ||| likely to cause harm
hazardous ||| risky ||| safe ||| risk ||| adj ||| involving risk or danger
benign ||| harmless ||| harmful ||| risk ||| adj ||| not harmful
harmful ||| damaging ||| harmless ||| risk ||| adj ||| causing damage
toxic ||| poisonous ||| harmless ||| risk ||| adj ||| containing poison
stable ||| steady ||| unstable ||| stability ||| adj ||| not likely to change
unstable ||| volatile ||| stable ||| stability ||| adj ||| likely to change suddenly
volatile ||| unstable ||| steady ||| stability ||| adj ||| changing quickly and unpredictably
postpone ||| delay ||| advance ||| schedule ||| verb ||| arrange for something to happen later
"""
VOCAB = [(c[0], c[1], c[2], c[3], c[4], c[5]) for c in _rows(VOCAB_RAW)]

# "describes someone who" items: word ||| correct phrase ||| wrong1 ||| wrong2 ||| wrong3
PERSON_ADJ_RAW = """
meticulous ||| is extremely careful about details ||| is careless about details ||| avoids making decisions ||| depends on others
resilient ||| recovers quickly from difficulties ||| gives up easily ||| avoids risks ||| depends on others
candid ||| is honest and direct ||| hides the truth ||| avoids people ||| brags about money
diligent ||| works hard and carefully ||| wastes time ||| complains often ||| never finishes anything
benevolent ||| is kind and generous ||| is cruel to others ||| is very selfish ||| is strict with everyone
cautious ||| is careful to avoid risks ||| takes big risks ||| never follows rules ||| is easily angered
reluctant ||| is unwilling to do something ||| is very eager to help ||| is always cheerful ||| is quite proud
blunt ||| speaks in a direct way ||| speaks very politely ||| hides every opinion ||| talks too much
stubborn ||| refuses to change his mind ||| changes his mind easily ||| is always polite ||| is easy to persuade
generous ||| is willing to give to others ||| keeps everything for himself ||| is rude to strangers ||| is often worried
honest ||| tells the truth ||| lies to everyone ||| hides in the corner ||| is easily bored
ambitious ||| wants to achieve big goals ||| has no plans at all ||| is always relaxed ||| dislikes success
optimistic ||| expects good things to happen ||| expects the worst ||| is easily annoyed ||| avoids all decisions
punctual ||| always arrives on time ||| always arrives late ||| is often absent ||| works very slowly
frank ||| says what he really thinks ||| hides his real feelings ||| is afraid to speak ||| is never direct
enthusiastic ||| shows a lot of interest and excitement ||| shows no interest at all ||| is always nervous ||| is hard to please
persistent ||| keeps trying without giving up ||| gives up after one try ||| avoids hard work ||| changes plans daily
tactful ||| says difficult things without hurting others ||| says whatever comes to mind ||| is often rude ||| is easily upset
"""
PERSON_ADJ = [(c[0], c[1], c[2], c[3], c[4]) for c in _rows(PERSON_ADJ_RAW)]

# gap-fill items: sentence with ___ ||| correct ||| wrong1 ||| wrong2 ||| wrong3
GAP_RAW = """
She was ___ about the details of the plan. ||| meticulous ||| careless ||| reluctant ||| vague
The scientist's conclusion was ___; it ignored two key facts. ||| flawed ||| rigorous ||| excellent ||| careful
The team worked ___ to finish the project on time. ||| diligently ||| rarely ||| loudly ||| lazily
The road was ___ after the heavy snow. ||| impassable ||| invisible ||| incredible ||| impossible
He was ___ to admit his mistake. ||| reluctant ||| eager ||| happy ||| glad
The judge asked the witness to ___ the facts. ||| clarify ||| classify ||| certify ||| modify
The manager was ___ in her criticism; she pointed out every mistake. ||| blunt ||| vague ||| generous ||| cheerful
The plan was rejected because it was not ___. ||| feasible ||| fragile ||| familiar ||| famous
The committee decided to ___ the meeting until next week. ||| postpone ||| cancel ||| conduct ||| attend
The old factory was closed because its equipment was ___. ||| obsolete ||| modern ||| useful ||| popular
Her explanation was so ___ that everyone understood immediately. ||| clear ||| complex ||| vague ||| noisy
The new rules may ___ the problem instead of solving it. ||| aggravate ||| alleviate ||| improve ||| relieve
The medicine helped to ___ the pain. ||| alleviate ||| aggravate ||| worsen ||| intensify
The two events happened at the same time; they were ___. ||| simultaneous ||| gradual ||| permanent ||| temporary
The company's profits showed a ___ decline over five years. ||| gradual ||| sudden ||| abrupt ||| temporary
The report gives a ___ overview of the whole industry. ||| comprehensive ||| partial ||| brief ||| hidden
The witness gave a ___ account of what happened. ||| truthful ||| deceptive ||| vague ||| careless
The evidence was not ___ enough to convince the jury. ||| compelling ||| careless ||| obsolete ||| reluctant
The meeting was ___ to next Monday because of the storm. ||| postponed ||| expanded ||| enhanced ||| diminished
The team remained ___ despite the repeated failures. ||| resilient ||| fragile ||| careless ||| reluctant
The child was ___ to share his toys. ||| reluctant ||| eager ||| enthusiastic ||| willing
The company decided to ___ the old system with a new one. ||| replace ||| review ||| reveal ||| reject
The car's speed increased ___, and the driver lost control. ||| abruptly ||| gradually ||| cautiously ||| quietly
The evidence was so ___ that the jury had no doubt. ||| convincing ||| vague ||| fragile ||| reluctant
The manager's tone was ___; he did not try to soften his words. ||| blunt ||| polite ||| tactful ||| cheerful
The two proposals are ___; each has its own strengths. ||| distinct ||| identical ||| endless ||| fragile
The village is ___ only by a narrow mountain road. ||| accessible ||| invisible ||| negligible ||| temporary
The failure was ___; nobody could have prevented it. ||| unavoidable ||| careless ||| trivial ||| optional
The training program is ___ for all new employees. ||| mandatory ||| optional ||| obsolete ||| fragile
The effect of the change was ___, so nobody noticed it. ||| negligible ||| enormous ||| crucial ||| apparent
The manager remained ___ about the details of the merger. ||| vague ||| explicit ||| candid ||| thorough
The company's sales began to ___ after the price increase. ||| decline ||| expand ||| enhance ||| brighten
Her answer was ___ and did not really address the question. ||| evasive ||| explicit ||| thorough ||| accurate
The new evidence made his story much more ___. ||| plausible ||| fragile ||| optional ||| rigid
The old bridge is now ___, so traffic must take another route. ||| impassable ||| visible ||| durable ||| accessible
The proposal sounds good, but is it ___? ||| viable ||| fragile ||| vague ||| temporary
The product has a ___ design that is easy to use. ||| functional ||| careless ||| reluctant ||| toxic
The report was ___; it left out several important facts. ||| incomplete ||| thorough ||| lengthy ||| accurate
The costs are ___; they are not high enough to worry about. ||| negligible ||| enormous ||| substantial ||| crucial
The data is ___ with what we found in the earlier study. ||| consistent ||| hesitant ||| reluctant ||| fragile
The list is ___; it covers every item in the warehouse. ||| exhaustive ||| partial ||| vague ||| temporary
The manager's decision was ___, based on careful analysis. ||| rational ||| careless ||| reckless ||| emotional
The situation is ___; we need to act immediately. ||| urgent ||| trivial ||| optional ||| permanent
The company's approach is ___, focusing on practical results. ||| pragmatic ||| idealistic ||| theoretical ||| abstract
The old tradition is still ___ in some rural areas. ||| prevalent ||| invisible ||| temporary ||| fragile
The instructions were ___, so nobody could follow them. ||| ambiguous ||| explicit ||| detailed ||| accurate
The proposal was rejected because its cost was ___. ||| prohibitive ||| trivial ||| negligible ||| minimal
The scientist's method was ___; other researchers could repeat it. ||| rigorous ||| careless ||| vague ||| temporary
The final decision was ___; the board had no choice. ||| inevitable ||| optional ||| trivial ||| fragile
The company's growth was ___, with profits rising steadily every year. ||| consistent ||| random ||| brief ||| fragile
The two cities are ___; both have similar populations. ||| comparable ||| incompatible ||| reluctant ||| obsolete
The project was completed ahead of ___. ||| schedule ||| contract ||| review ||| invoice
The team raised a ___ objection to the new policy. ||| strong ||| temporary ||| reluctant ||| obsolete
The instructions were ___ enough for a beginner to follow. ||| simple ||| complex ||| ambiguous ||| vague
The new employee showed ___ in learning the system. ||| initiative ||| reluctance ||| fatigue ||| silence
We need to ___ the meeting to a larger room. ||| move ||| remove ||| replace ||| review
The manager asked us to ___ the figures before the meeting. ||| verify ||| simplify ||| postpone ||| ignore
The report was ___ by two independent experts. ||| reviewed ||| created ||| delayed ||| cancelled
The two systems are ___; you can use either one. ||| interchangeable ||| incompatible ||| inevitable ||| temporary
"""
GAP_ITEMS = [(c[0], c[1], c[2], c[3], c[4]) for c in _rows(GAP_RAW)]

# confused-word usage items: word ||| correct ||| wrong1 ||| wrong2 ||| wrong3
USAGE_RAW = """
affect ||| Lack of sleep can affect your concentration. ||| The loud noise had a negative affect on her mood. ||| The news had a big affect on everyone. ||| The bad weather can affect on our plans.
effect ||| The medicine had an immediate effect on the patient. ||| The medicine had an immediate affect on the patient. ||| Lack of sleep can effect your mood in many ways. ||| The new rule will effect all employees.
accept ||| She decided to accept the job offer. ||| Everyone was invited accept Tom. ||| He excepted the gift with a smile. ||| They accept to meet at noon.
except ||| Everyone was invited except Tom. ||| Everyone was invited accept Tom. ||| She excepted the job offer. ||| I like all fruit accept bananas.
principal ||| The principal reason for the delay was bad weather. ||| She is a woman of high principals. ||| The principle of the school spoke to the students. ||| We must stick to our principal.
complement ||| The new curtains complement the sofa beautifully. ||| She paid me a wonderful complement. ||| The wine compliments the meal perfectly. ||| He complement her on her success.
their ||| Their car is parked outside. ||| There car is parked outside. ||| They're car is parked outside. ||| Their going to visit us tomorrow.
than ||| She is taller than her brother. ||| She is taller then her brother. ||| We ate dinner and than went home. ||| He ran faster then anyone else.
its ||| The dog wagged its tail. ||| The dog wagged it's tail. ||| Its raining outside. ||| It's color is bright red.
lose ||| Don't lose your keys. ||| Don't loose your keys. ||| The dog got lose in the park. ||| This shirt is too lose for me.
advise ||| She advised me to take a break. ||| She adviced me to take a break. ||| Can you give me some advices? ||| He gave me a good advise.
fewer ||| There are fewer students today than yesterday. ||| There are less students today than yesterday. ||| There is fewer water in the bottle. ||| We have less chairs than we need.
adapt ||| It takes time to adapt to a new culture. ||| It takes time to adopt to a new culture. ||| The company decided to adapt a new policy. ||| They adopted to the hot weather quickly.
precede ||| The ceremony will precede the dinner. ||| Please precede with your presentation. ||| The meeting will proceed by a short break. ||| We will proceed the plan as discussed.
whose ||| The student whose essay won the prize was absent. ||| The student who's essay won the prize was absent. ||| Who's bag is this? ||| Whose going to the meeting?
your ||| Please bring your notebook to class. ||| Please bring you're notebook to class. ||| Your welcome to stay for dinner. ||| You're notebook is on the desk.
weather ||| The weather is perfect for a picnic today. ||| The whether is perfect for a picnic today. ||| I don't know weather he will come. ||| The weather is whether we go or not.
raise ||| Please raise your hand if you have a question. ||| The sun raises in the east. ||| Prices have raised sharply this year. ||| She rose her voice so everyone could hear.
quiet ||| Please keep quiet during the exam. ||| Please keep quite during the exam. ||| The room was very quite after everyone left. ||| He spoke quiet than usual.
"""
USAGE_ITEMS = [(c[0], c[1], c[2], c[3], c[4]) for c in _rows(USAGE_RAW)]

# ===========================================================================
# 10. Morphology banks (plural / past / participle / comparative)
# ===========================================================================
MORPH_RAW = """
plural ||| leaf ||| leaves
plural ||| wolf ||| wolves
plural ||| shelf ||| shelves
plural ||| knife ||| knives
plural ||| life ||| lives
plural ||| wife ||| wives
plural ||| half ||| halves
plural ||| loaf ||| loaves
plural ||| thief ||| thieves
plural ||| calf ||| calves
plural ||| potato ||| potatoes
plural ||| tomato ||| tomatoes
plural ||| hero ||| heroes
plural ||| echo ||| echoes
plural ||| photo ||| photos
plural ||| piano ||| pianos
plural ||| radio ||| radios
plural ||| zoo ||| zoos
plural ||| child ||| children
plural ||| man ||| men
plural ||| woman ||| women
plural ||| foot ||| feet
plural ||| tooth ||| teeth
plural ||| goose ||| geese
plural ||| mouse ||| mice
plural ||| ox ||| oxen
plural ||| sheep ||| sheep
plural ||| deer ||| deer
plural ||| fish ||| fish
plural ||| series ||| series
plural ||| species ||| species
plural ||| analysis ||| analyses
plural ||| crisis ||| crises
plural ||| thesis ||| theses
plural ||| basis ||| bases
plural ||| phenomenon ||| phenomena
plural ||| criterion ||| criteria
plural ||| cactus ||| cacti
plural ||| fungus ||| fungi
plural ||| medium ||| media
past ||| go ||| went
past ||| see ||| saw
past ||| eat ||| ate
past ||| write ||| wrote
past ||| take ||| took
past ||| buy ||| bought
past ||| teach ||| taught
past ||| catch ||| caught
past ||| bring ||| brought
past ||| think ||| thought
past ||| sing ||| sang
past ||| drink ||| drank
past ||| swim ||| swam
past ||| begin ||| began
past ||| run ||| ran
past ||| come ||| came
past ||| give ||| gave
past ||| know ||| knew
past ||| grow ||| grew
past ||| fly ||| flew
past ||| draw ||| drew
past ||| drive ||| drove
past ||| choose ||| chose
past ||| speak ||| spoke
past ||| break ||| broke
past ||| wear ||| wore
past ||| forget ||| forgot
past ||| fall ||| fell
past ||| feel ||| felt
past ||| keep ||| kept
past ||| sleep ||| slept
past ||| leave ||| left
past ||| meet ||| met
past ||| send ||| sent
past ||| spend ||| spent
past ||| build ||| built
past ||| lose ||| lost
past ||| find ||| found
past ||| tell ||| told
past ||| sell ||| sold
past ||| hold ||| held
past ||| stand ||| stood
past ||| win ||| won
past ||| sit ||| sat
past ||| make ||| made
past ||| have ||| had
past ||| do ||| did
past ||| say ||| said
past ||| pay ||| paid
past ||| shake ||| shook
past ||| steal ||| stole
past ||| throw ||| threw
past ||| wake ||| woke
past ||| hide ||| hid
past ||| ride ||| rode
past ||| ring ||| rang
past ||| lay ||| laid
participle ||| go ||| gone
participle ||| see ||| seen
participle ||| eat ||| eaten
participle ||| write ||| written
participle ||| take ||| taken
participle ||| do ||| done
participle ||| be ||| been
participle ||| speak ||| spoken
participle ||| break ||| broken
participle ||| choose ||| chosen
participle ||| drive ||| driven
participle ||| give ||| given
participle ||| know ||| known
participle ||| fly ||| flown
participle ||| grow ||| grown
participle ||| wear ||| worn
participle ||| forget ||| forgotten
participle ||| hide ||| hidden
participle ||| fall ||| fallen
participle ||| begin ||| begun
participle ||| drink ||| drunk
participle ||| sing ||| sung
participle ||| swim ||| swum
participle ||| run ||| run
participle ||| come ||| come
participle ||| become ||| become
participle ||| buy ||| bought
participle ||| teach ||| taught
participle ||| think ||| thought
participle ||| bring ||| brought
participle ||| catch ||| caught
participle ||| build ||| built
participle ||| send ||| sent
participle ||| keep ||| kept
participle ||| sleep ||| slept
participle ||| leave ||| left
participle ||| meet ||| met
participle ||| find ||| found
participle ||| tell ||| told
participle ||| sell ||| sold
participle ||| make ||| made
participle ||| have ||| had
participle ||| sit ||| sat
participle ||| stand ||| stood
participle ||| win ||| won
participle ||| lose ||| lost
participle ||| feel ||| felt
participle ||| spend ||| spent
participle ||| steal ||| stolen
participle ||| throw ||| thrown
participle ||| wake ||| woken
participle ||| ride ||| ridden
participle ||| ring ||| rung
participle ||| shake ||| shaken
comparative ||| big ||| bigger
comparative ||| small ||| smaller
comparative ||| happy ||| happier
comparative ||| easy ||| easier
comparative ||| busy ||| busier
comparative ||| early ||| earlier
comparative ||| heavy ||| heavier
comparative ||| pretty ||| prettier
comparative ||| friendly ||| friendlier
comparative ||| simple ||| simpler
comparative ||| narrow ||| narrower
comparative ||| clever ||| cleverer
comparative ||| quiet ||| quieter
comparative ||| thin ||| thinner
comparative ||| hot ||| hotter
comparative ||| wet ||| wetter
comparative ||| sad ||| sadder
comparative ||| good ||| better
comparative ||| bad ||| worse
comparative ||| far ||| farther
comparative ||| little ||| less
comparative ||| many ||| more
comparative ||| important ||| more important
comparative ||| beautiful ||| more beautiful
comparative ||| difficult ||| more difficult
comparative ||| interesting ||| more interesting
comparative ||| expensive ||| more expensive
comparative ||| comfortable ||| more comfortable
comparative ||| useful ||| more useful
comparative ||| careful ||| more careful
comparative ||| serious ||| more serious
comparative ||| famous ||| more famous
"""
MORPH: dict[str, list[tuple[str, str]]] = {"plural": [], "past": [], "participle": [], "comparative": []}
for _c in _rows(MORPH_RAW):
    MORPH[_c[0]].append((_c[1], _c[2]))

# ===========================================================================
# 11. Grammar banks
# ===========================================================================
G_VERBS_RAW = """
play ||| plays ||| played ||| playing ||| football
watch ||| watches ||| watched ||| watching ||| a movie
clean ||| cleans ||| cleaned ||| cleaning ||| the room
cook ||| cooks ||| cooked ||| cooking ||| dinner
visit ||| visits ||| visited ||| visiting ||| the museum
study ||| studies ||| studied ||| studying ||| English
listen ||| listens ||| listened ||| listening ||| to music
walk ||| walks ||| walked ||| walking ||| to school
wash ||| washes ||| washed ||| washing ||| the dishes
draw ||| draws ||| drew ||| drawing ||| pictures
sing ||| sings ||| sang ||| singing ||| songs
swim ||| swims ||| swam ||| swimming ||| in the pool
run ||| runs ||| ran ||| running ||| in the park
buy ||| buys ||| bought ||| buying ||| some bread
meet ||| meets ||| met ||| meeting ||| friends
ride ||| rides ||| rode ||| riding ||| a bike
fly ||| flies ||| flew ||| flying ||| kites
open ||| opens ||| opened ||| opening ||| the window
close ||| closes ||| closed ||| closing ||| the door
read ||| reads ||| read ||| reading ||| a book
write ||| writes ||| wrote ||| writing ||| a letter
eat ||| eats ||| ate ||| eating ||| breakfast
take ||| takes ||| took ||| taking ||| the bus
do ||| does ||| did ||| doing ||| homework
go ||| goes ||| went ||| going ||| to school
teach ||| teaches ||| taught ||| teaching ||| English
help ||| helps ||| helped ||| helping ||| her mother
plan ||| plans ||| planned ||| planning ||| a trip
travel ||| travels ||| traveled ||| traveling ||| to Beijing
enjoy ||| enjoys ||| enjoyed ||| enjoying ||| the party
carry ||| carries ||| carried ||| carrying ||| the box
finish ||| finishes ||| finished ||| finishing ||| the report
start ||| starts ||| started ||| starting ||| a new project
practice ||| practices ||| practiced ||| practicing ||| the piano
prepare ||| prepares ||| prepared ||| preparing ||| breakfast
invite ||| invites ||| invited ||| inviting ||| friends
"""
G_VERBS = [(c[0], c[1], c[2], c[3], c[4]) for c in _rows(G_VERBS_RAW)]

G_SUBJ_RAW = """
I ||| 0
You ||| 0
We ||| 0
They ||| 0
He ||| 1
She ||| 1
Tom ||| 1
My sister ||| 1
My parents ||| 0
The students ||| 0
The teacher ||| 1
Mr. Brown ||| 1
My friends ||| 0
His brother ||| 1
The children ||| 0
Anna ||| 1
"""
G_SUBJ = [(c[0], c[1] == "1") for c in _rows(G_SUBJ_RAW)]

G_TIME_PRES = ["every day", "every morning", "every week", "on Sundays", "every evening",
               "after school", "twice a week", "on weekends"]
G_TIME_PAST = ["yesterday", "last week", "last Sunday", "last night", "two days ago", "last month"]
G_TIME_FUT = ["tomorrow", "next week", "next month", "tomorrow morning", "next Friday"]

# fixed grammar items: prompt (with ___) ||| correct ||| wrong1 ||| wrong2 ||| wrong3
G_FIXED_RAW = """
If I ___ more time, I would travel around the world. ||| had ||| have ||| will have ||| would have
If she ___ harder, she would have passed the exam. ||| had studied ||| studied ||| has studied ||| would study
If it ___ tomorrow, we will cancel the picnic. ||| rains ||| will rain ||| rained ||| is raining
If you ___ earlier, you would catch the train. ||| left ||| leave ||| will leave ||| would leave
If he ___ the truth, he would not be in trouble now. ||| had told ||| told ||| tells ||| would tell
If I ___ you, I would accept the offer. ||| were ||| am ||| was ||| be
Unless you ___ now, you will miss the bus. ||| leave ||| will leave ||| left ||| leaving
If she ___ to the party, everyone will be happy. ||| comes ||| come ||| will come ||| came
If we ___ the code earlier, we would not have missed the deadline. ||| had reviewed ||| reviewed ||| have reviewed ||| would review
If it ___ warmer tomorrow, we will go hiking. ||| is ||| will be ||| was ||| be
If they ___ more carefully, they would not have made that mistake. ||| had driven ||| drove ||| have driven ||| would drive
I will call you if I ___ any news. ||| get ||| will get ||| got ||| getting
She has worked at this company ___ 2018. ||| since ||| for ||| from ||| at
We have lived in this neighborhood ___ 2016. ||| since ||| for ||| from ||| in
He has played the piano ___ ten years. ||| for ||| since ||| during ||| at
They have been married ___ 2010. ||| since ||| for ||| from ||| in
I haven't seen her ___ last summer. ||| since ||| for ||| from ||| at
She has worked here ___ five years. ||| for ||| since ||| during ||| at
We have known each other ___ childhood. ||| since ||| for ||| from ||| during
The meeting has been postponed ___ next Tuesday. ||| until ||| since ||| for ||| at
Have you ever ___ to Japan? ||| been ||| gone ||| went ||| go
She ___ her homework already. ||| has finished ||| have finished ||| finished ||| is finishing
I ___ this movie three times. ||| have seen ||| saw ||| have saw ||| seen
He ___ here since 2020. ||| has lived ||| lived ||| lives ||| is living
We ___ each other for ten years. ||| have known ||| knew ||| know ||| are knowing
Neither the teacher nor the students ___ ready for the trip. ||| are ||| is ||| was ||| has been
The manager, together with his assistants, ___ attending the conference. ||| is ||| are ||| were ||| have been
Each of the students ___ a new textbook. ||| has ||| have ||| are ||| were
The number of applicants ___ increased this year. ||| has ||| have ||| are ||| were
A number of students ___ absent yesterday. ||| were ||| was ||| is ||| has been
Either the manager or the employees ___ responsible for the decision. ||| are ||| is ||| was ||| has been
Neither of the proposals ___ acceptable. ||| is ||| are ||| were ||| be
The news ___ surprising to everyone. ||| is ||| are ||| were ||| be
Mathematics ___ my favorite subject. ||| is ||| are ||| were ||| be
Ten miles ___ a long walk. ||| is ||| are ||| were ||| be
Everyone ___ to attend the meeting. ||| is ||| are ||| were ||| be
Some of the water ___ spilled. ||| was ||| were ||| are ||| have been
A lot of books ___ on the shelf. ||| are ||| is ||| was ||| has been
The police ___ looking for the suspect. ||| are ||| is ||| was ||| has been
My glasses ___ on the table. ||| are ||| is ||| was ||| has been
The doctor suggested that he ___ more rest. ||| get ||| gets ||| got ||| will get
The manager insisted that the report ___ by Friday. ||| be submitted ||| is submitted ||| was submitted ||| submit
It is essential that every student ___ the form. ||| submit ||| submits ||| submitted ||| will submit
I would rather you ___ tell anyone. ||| didn't ||| don't ||| won't ||| not
She demanded that the money ___ returned immediately. ||| be ||| is ||| was ||| will be
It is important that everyone ___ on time. ||| arrive ||| arrives ||| arrived ||| will arrive
The committee recommended that the policy ___ revised. ||| be ||| is ||| was ||| will be
If I ___ rich, I would buy a house by the sea. ||| were ||| am ||| was ||| be
This is the novel ___ I told you about. ||| which ||| who ||| whom ||| whose
The man ___ is standing by the door is my uncle. ||| who ||| which ||| whom ||| whose
The student ___ won the prize is from our class. ||| who ||| which ||| whom ||| whose
The house ___ roof was damaged in the storm is being repaired. ||| whose ||| which ||| who ||| whom
The city ___ I grew up is famous for its gardens. ||| where ||| which ||| that ||| when
The reason ___ he left early was not clear. ||| why ||| which ||| what ||| when
I met a man ___ car had broken down. ||| whose ||| who ||| which ||| whom
This is the restaurant ___ we had dinner last night. ||| where ||| which ||| that ||| when
The film ___ we watched yesterday was boring. ||| that ||| who ||| where ||| when
Do you know the girl ___ is talking to Tom? ||| who ||| which ||| whom ||| whose
By the time we got to the station, the train ___. ||| had already left ||| already left ||| has already left ||| would leave
They ___ for two hours when the lights went out. ||| had been walking ||| walked ||| have been walking ||| has walked
She ___ her homework before dinner. ||| had finished ||| has finished ||| finished ||| finishes
When I called him, he ___ a shower. ||| was taking ||| took ||| has taken ||| takes
While she ___ dinner, the phone rang. ||| was cooking ||| cooked ||| has cooked ||| cooks
By next year, he ___ here for ten years. ||| will have worked ||| will work ||| has worked ||| worked
I ___ in Beijing for five years before I moved to Shanghai. ||| had lived ||| lived ||| have lived ||| was living
Look! The children ___ in the garden. ||| are playing ||| play ||| played ||| has played
The novel ___ by millions of readers. ||| was read ||| read ||| is reading ||| reads
The bridge ___ in 1990. ||| was built ||| built ||| is built ||| has built
English ___ in many countries around the world. ||| is spoken ||| speaks ||| spoke ||| is speaking
The windows ___ every Friday. ||| are cleaned ||| cleaned ||| is cleaned ||| clean
The letter ___ yesterday afternoon. ||| was sent ||| sent ||| is sent ||| has sent
This song ___ by young people all over the world. ||| is loved ||| loves ||| loved ||| is loving
The problem ___ at the meeting tomorrow. ||| will be discussed ||| will discuss ||| is discussed ||| discussed
The new hospital ___ next year. ||| will be opened ||| will open ||| opens ||| is opening
He can ___ English very well. ||| speak ||| speaks ||| spoke ||| speaking
You should ___ your homework before dinner. ||| finish ||| finishes ||| finished ||| finishing
She might ___ late because of the rain. ||| be ||| is ||| was ||| being
Students must ___ the rules. ||| follow ||| follows ||| followed ||| following
We had better ___ now, or we will be late. ||| leave ||| to leave ||| leaving ||| leaves
Could you ___ me a hand with this box? ||| give ||| gives ||| giving ||| gave
You don't have to ___ the whole report. ||| read ||| reads ||| reading ||| to read
She may ___ the answer. ||| know ||| knows ||| knew ||| knowing
She sings ___ than her sister. ||| better ||| more good ||| gooder ||| best
She is the ___ of the three sisters. ||| tallest ||| taller ||| tall ||| most tall
You should work ___ if you want to finish on time. ||| harder ||| hardest ||| more hard ||| hardly
This is the ___ book I have ever read. ||| most interesting ||| more interesting ||| interesting ||| interestingest
The weather is getting ___ day by day. ||| warmer ||| warm ||| warmest ||| more warm
She is ___ than her sister. ||| more careful ||| careful ||| most careful ||| carefuller
My new phone is ___ than the old one. ||| cheaper ||| cheap ||| cheapest ||| more cheap
That was the ___ film of the year. ||| worst ||| worse ||| bad ||| most bad
The ___ you practice, the better you become. ||| more ||| most ||| much ||| many
He is a little ___ than he was last year. ||| taller ||| tall ||| tallest ||| more tall
I saw ___ elephant at the zoo yesterday. ||| an ||| a ||| the ||| some
She is ___ honest girl. ||| an ||| a ||| the ||| one
He plays ___ piano very well. ||| the ||| a ||| an ||| some
___ sun rises in the east. ||| The ||| A ||| An ||| Some
He is ___ university student. ||| a ||| an ||| the ||| one
She is ___ engineer at a large company. ||| an ||| a ||| the ||| one
We had ___ great time at the party. ||| a ||| an ||| the ||| some
He is ___ tallest boy in our class. ||| the ||| a ||| an ||| one
My father is ___ doctor. ||| a ||| an ||| the ||| one
We waited for ___ hour. ||| an ||| a ||| the ||| one
She enjoys ___ books in her free time. ||| reading ||| read ||| to read ||| reads
He decided ___ home early. ||| to go ||| going ||| go ||| went
I look forward to ___ from you soon. ||| hearing ||| hear ||| heard ||| hears
She is interested in ___ Chinese. ||| learning ||| learn ||| to learn ||| learned
He avoided ___ the question. ||| answering ||| answer ||| to answer ||| answered
Would you mind ___ the window? ||| opening ||| open ||| to open ||| opened
They plan ___ a new factory next year. ||| to build ||| building ||| build ||| built
She kept ___ although she was tired. ||| working ||| work ||| to work ||| worked
It is important ___ enough sleep. ||| to get ||| getting ||| get ||| got
He is used to ___ up early. ||| getting ||| get ||| got ||| to get
The doctor advised him ___ more exercise. ||| to take ||| taking ||| take ||| took
I can't help ___ when I see that video. ||| laughing ||| laugh ||| to laugh ||| laughed
She suggested ___ a taxi to the airport. ||| taking ||| take ||| to take ||| took
He promised ___ me the book. ||| to lend ||| lending ||| lend ||| lent
They hope ___ the final match. ||| to win ||| winning ||| win ||| won
Remember ___ the lights when you leave. ||| to turn off ||| turning off ||| turn off ||| turned off
He finished ___ the report at midnight. ||| writing ||| write ||| to write ||| wrote
We are looking forward to ___ you again. ||| seeing ||| see ||| saw ||| sees
She asked me ___ I had finished my homework. ||| if ||| that ||| what ||| which
He said that he ___ tired after the long trip. ||| was ||| is ||| has been ||| will be
She told me she ___ the letter the day before. ||| had sent ||| sent ||| has sent ||| sends
The teacher asked us ___ we understood the question. ||| whether ||| that ||| what ||| which
He said he ___ to Beijing the next week. ||| would go ||| will go ||| goes ||| went
She said she ___ the film already. ||| had seen ||| has seen ||| saw ||| sees
I get up ___ seven o'clock every day. ||| at ||| on ||| in ||| for
She is good ___ math. ||| at ||| on ||| in ||| for
He is interested ___ music. ||| in ||| on ||| at ||| for
They arrived ___ the airport at noon. ||| at ||| in ||| on ||| with
He is afraid ___ dogs. ||| of ||| from ||| with ||| to
This novel was written ___ Lu Xun. ||| by ||| with ||| from ||| of
I am looking ___ my keys. ||| for ||| after ||| at ||| to
We agree ___ you on this point. ||| with ||| to ||| on ||| for
She is waiting ___ the bus. ||| for ||| at ||| on ||| with
He plays basketball ___ Sundays. ||| on ||| in ||| at ||| for
I go to school ___ bike. ||| by ||| on ||| in ||| with
Listen ___ the teacher carefully. ||| to ||| at ||| for ||| with
Look ___ the blackboard, please. ||| at ||| on ||| in ||| for
Please wait ___ me at the gate. ||| for ||| at ||| on ||| to
The meeting is ___ Monday morning. ||| on ||| in ||| at ||| for
We will meet ___ the morning. ||| in ||| on ||| at ||| for
She has been ill ___ three days. ||| for ||| since ||| during ||| at
He was born ___ 1995. ||| in ||| on ||| at ||| for
There ___ some milk in the fridge. ||| is ||| are ||| were ||| be
There ___ a lot of books on the desk. ||| are ||| is ||| was ||| be
How ___ sugar do you need? ||| much ||| many ||| few ||| a few
How ___ students are there in your class? ||| many ||| much ||| little ||| a little
I have ___ time this afternoon. ||| a little ||| a few ||| many ||| few
There are ___ apples left in the basket. ||| a few ||| a little ||| much ||| little
There isn't ___ water in the bottle. ||| much ||| many ||| a few ||| few
She has ___ friends in this city. ||| few ||| little ||| much ||| a little
You are a student, ___? ||| aren't you ||| don't you ||| are you ||| do you
He likes apples, ___? ||| doesn't he ||| don't he ||| does he ||| isn't he
They went home, ___? ||| didn't they ||| don't they ||| did they ||| weren't they
She can swim, ___? ||| can't she ||| doesn't she ||| can she ||| isn't she
It is cold today, ___? ||| isn't it ||| doesn't it ||| is it ||| wasn't it
You didn't tell him, ___? ||| did you ||| didn't you ||| do you ||| have you
Never ___ I seen such a beautiful sunset. ||| have ||| has ||| did ||| was
Only then ___ he realize his mistake. ||| did ||| does ||| was ||| had
Here ___ the bus. ||| comes ||| come ||| coming ||| came
Not only ___ she sing well, but she also plays the piano. ||| does ||| do ||| is ||| did
Hardly ___ I entered the room when the phone rang. ||| had ||| have ||| did ||| was
No sooner ___ he arrived than it started to rain. ||| had ||| has ||| did ||| was
"""
G_FIXED = [(c[0], c[1], c[2], c[3], c[4]) for c in _rows(G_FIXED_RAW)]

# subject-verb agreement generator: subject ||| is/are ||| has/have ||| does/do ||| was/were
SVA_SUBJ_RAW = """
The number of applicants ||| is ||| has ||| does ||| was
A number of students ||| are ||| have ||| do ||| were
Each of the students ||| is ||| has ||| does ||| was
Every one of the rooms ||| is ||| has ||| does ||| was
Neither of the answers ||| is ||| has ||| does ||| was
Either of the options ||| is ||| has ||| does ||| was
Both of my brothers ||| are ||| have ||| do ||| were
Some of the water ||| is ||| has ||| does ||| was
A lot of books ||| are ||| have ||| do ||| were
The news ||| is ||| has ||| does ||| was
Mathematics ||| is ||| has ||| does ||| was
Physics ||| is ||| has ||| does ||| was
The police ||| are ||| have ||| do ||| were
My glasses ||| are ||| have ||| do ||| were
The trousers ||| are ||| have ||| do ||| were
Ten miles ||| is ||| has ||| does ||| was
Five hundred dollars ||| is ||| has ||| does ||| was
Everyone ||| is ||| has ||| does ||| was
Someone ||| is ||| has ||| does ||| was
Nobody ||| is ||| has ||| does ||| was
The manager, together with his assistants ||| is ||| has ||| does ||| was
The teachers, as well as the principal ||| are ||| have ||| do ||| were
Neither the teacher nor the students ||| are ||| have ||| do ||| were
Either the students or the teacher ||| is ||| has ||| does ||| was
The company ||| is ||| has ||| does ||| was
The students in our school ||| are ||| have ||| do ||| were
One of my friends ||| is ||| has ||| does ||| was
The list of names ||| is ||| has ||| does ||| was
The books on the shelf ||| are ||| have ||| do ||| were
A pair of shoes ||| is ||| has ||| does ||| was
The number of cars ||| is ||| has ||| does ||| was
"""
SVA_SUBJ = [(c[0], c[1], c[2], c[3], c[4]) for c in _rows(SVA_SUBJ_RAW)]
SVA_COMP = {
    "be": ["ready for the trip", "responsible for the delay", "on the table", "very important to us"],
    "have": ["already finished the task", "a lot of experience in this field", "enough time to finish"],
    "do": ["not need any help", "not know the answer", "not agree with the proposal"],
    "past": ["absent from class yesterday", "late for the meeting yesterday"],
}

# "Choose the correct sentence" items: correct ||| wrong1 ||| wrong2 ||| wrong3
G_CORRECT_RAW = """
She doesn't eat meat. ||| She don't eat meat. ||| She doesn't eats meat. ||| She not eat meat.
He didn't come to the party. ||| He didn't came to the party. ||| He doesn't came to the party. ||| He not come to the party.
I met her at the station yesterday. ||| I seen her at the station yesterday. ||| I have saw her at the station yesterday. ||| I seeing her at the station yesterday.
She can play the violin. ||| She can plays the violin. ||| She can played the violin. ||| She cans play the violin.
She goes to school by bus. ||| She go to school by bus. ||| She going to school by bus. ||| She is go to school by bus.
They are watching TV now. ||| They is watching TV now. ||| They watching TV now. ||| They was watching TV now.
He has lived here for ten years. ||| He have lived here for ten years. ||| He has live here for ten years. ||| He has living here for ten years.
She was born in 2000. ||| She were born in 2000. ||| She is born in 2000. ||| She born in 2000.
These books are mine. ||| These books is mine. ||| This books are mine. ||| These book are mine.
He is taller than his father. ||| He is more tall than his father. ||| He is taller then his father. ||| He is tallest than his father.
This is the most interesting book I have ever read. ||| This is the most interesting book I ever have read. ||| This is the more interesting book I have ever read. ||| This is the most interesting book I have ever readed.
If I were you, I would apologize. ||| If I was you, I will apologize. ||| If I am you, I would apologize. ||| If I were you, I will apologize.
I have never been to Paris. ||| I have ever been to Paris. ||| I never have been to Paris. ||| I have never went to Paris.
She suggested that we take a break. ||| She suggested that we took a break. ||| She suggested us to take a break. ||| She suggested that we takes a break.
He is interested in learning English. ||| He is interested in learn English. ||| He is interesting in learning English. ||| He is interested to learning English.
The letter was written by Tom. ||| The letter wrote by Tom. ||| The letter was wrote by Tom. ||| The letter were written by Tom.
There are many books on the desk. ||| There is many books on the desk. ||| There have many books on the desk. ||| There are much books on the desk.
My parents always encourage me to study hard. ||| My parents always encourage me study hard. ||| My parents always encourages me to study hard. ||| My parents always encourage me for studying hard.
She asked me where I was living. ||| She asked me where did I live. ||| She asked me where do I live. ||| She asked me where I living.
I look forward to hearing from you. ||| I look forward to hear from you. ||| I look forward to heard from you. ||| I looking forward to hearing from you.
He has been working here since 2015. ||| He has been working here for 2015. ||| He is working here since 2015. ||| He has working here since 2015.
We had finished the project before the deadline. ||| We had finish the project before the deadline. ||| We had finishing the project before the deadline. ||| We has finished the project before the deadline.
The children are playing in the garden. ||| The children is playing in the garden. ||| The children are play in the garden. ||| The children was playing in the garden.
My sister and I attend the same school. ||| My sister and I attends the same school. ||| My sister and me attend the same school. ||| My sister and I attending the same school.
He plays the piano very well. ||| He play the piano very well. ||| He plays the piano very good. ||| He is play the piano very well.
She is the tallest girl in our class. ||| She is the taller girl in our class. ||| She is the most tall girl in our class. ||| She is tallest girl in our class.
I would rather stay at home tonight. ||| I would rather to stay at home tonight. ||| I would rather staying at home tonight. ||| I would rather stayed at home tonight.
It is important to get enough sleep. ||| It is important getting enough sleep. ||| It is important get enough sleep. ||| It is important to getting enough sleep.
She has two brothers and one sister. ||| She have two brothers and one sister. ||| She has two brother and one sister. ||| She have two brother and one sister.
The meeting will start at nine o'clock. ||| The meeting will starts at nine o'clock. ||| The meeting will starting at nine o'clock. ||| The meeting will started at nine o'clock.
He gave me a book yesterday. ||| He gave a book me yesterday. ||| He gived me a book yesterday. ||| He was gave me a book yesterday.
She has a lot of friends. ||| She have a lot of friends. ||| She has lot of friends. ||| She has a lot of friend.
I am used to getting up early. ||| I am used to get up early. ||| I am use to getting up early. ||| I am used to got up early.
They were watching TV when I came in. ||| They was watching TV when I came in. ||| They were watch TV when I came in. ||| They are watching TV when I came in.
This is the house where I was born. ||| This is the house which I was born. ||| This is the house where I born. ||| This is the house whose I was born.
He has been to London twice. ||| He have been to London twice. ||| He has being to London twice. ||| He has been to London two time.
We will meet at the station at six. ||| We will meet in the station at six. ||| We will meet at the station in six. ||| We will meet at station at six.
She is good at playing tennis. ||| She is good in playing tennis. ||| She is good at play tennis. ||| She is well at playing tennis.
The book was so interesting that I read it twice. ||| The book was so interesting that I readed it twice. ||| The book was such interesting that I read it twice. ||| The book was so interesting that I reading it twice.
My father has worked in this company since 2010. ||| My father has worked in this company for 2010. ||| My father is working in this company since 2010. ||| My father has work in this company since 2010.
I don't have any money with me. ||| I don't have some money with me. ||| I not have any money with me. ||| I don't has any money with me.
She is not interested in the offer. ||| She is not interesting in the offer. ||| She not interested in the offer. ||| She is not interested on the offer.
He is the man whose car was stolen. ||| He is the man who car was stolen. ||| He is the man whose car stolen. ||| He is the man which car was stolen.
If it rains tomorrow, we will stay at home. ||| If it rain tomorrow, we will stay at home. ||| If it will rain tomorrow, we will stay at home. ||| If it rains tomorrow, we will stayed at home.
She told me she had finished the report. ||| She told me she had finish the report. ||| She told me she have finished the report. ||| She told me she had finishing the report.
The students are required to wear uniforms. ||| The students are require to wear uniforms. ||| The students are required wearing uniforms. ||| The students is required to wear uniforms.
I have been waiting for you for two hours. ||| I have been waiting for you since two hours. ||| I am waiting for you for two hours. ||| I have waiting for you for two hours.
The cake was eaten by the children. ||| The cake was ate by the children. ||| The cake ate by the children. ||| The cake were eaten by the children.
He runs faster than I do. ||| He runs faster than me do. ||| He runs faster then I do. ||| He run faster than I do.
It is the first time I have been here. ||| It is the first time I was here. ||| It is the first time I am here. ||| It is the first time I have being here.
She is used to working late. ||| She is used to work late. ||| She used to working late. ||| She is use to working late.
Everyone in our class likes the new teacher. ||| Everyone in our class like the new teacher. ||| Everyone in our class are liking the new teacher. ||| Everyone in our class liking the new teacher.
The shop opens at eight every morning. ||| The shop open at eight every morning. ||| The shop opens at eight every mornings. ||| The shop opening at eight every morning.
He made me laugh. ||| He made me to laugh. ||| He made me laughing. ||| He make me laugh.
"""
G_CORRECT = [(c[0], c[1], c[2], c[3]) for c in _rows(G_CORRECT_RAW)]

# extra subject-verb agreement sentences (fixed, semantically compatible pairs)
G_FIXED_EXTRA_RAW = """
The number of visitors ___ increased sharply this year. ||| has ||| have ||| are ||| were
A number of students ___ volunteered to help. ||| have ||| has ||| is ||| was
Each of the rooms ___ a private bathroom. ||| has ||| have ||| are ||| were
Every one of the answers ___ checked twice. ||| was ||| were ||| are ||| have been
Neither of the two proposals ___ acceptable to the board. ||| is ||| are ||| were ||| have been
Either of the plans ___ workable. ||| is ||| are ||| were ||| have been
Both of my sisters ___ in London. ||| live ||| lives ||| living ||| is living
Some of the water ___ been spilled on the floor. ||| has ||| have ||| are ||| were
A lot of people ___ waiting outside. ||| are ||| is ||| was ||| has been
The news about the merger ___ surprising. ||| is ||| are ||| were ||| be
Physics ___ my favorite subject at school. ||| was ||| were ||| are ||| have been
Ten kilometres ___ a long way to walk. ||| is ||| are ||| were ||| have been
Five hundred dollars ___ too much for this phone. ||| is ||| are ||| were ||| have been
Everyone in the office ___ invited to the party. ||| was ||| were ||| are ||| have been
Nobody in our class ___ the answer. ||| knows ||| know ||| knowing ||| is know
The manager, together with his assistants, ___ visiting the factory today. ||| is ||| are ||| were ||| have been
The teachers, as well as the principal, ___ attending the ceremony. ||| are ||| is ||| was ||| has been
Neither the driver nor the passengers ___ hurt in the accident. ||| were ||| was ||| is ||| has been
Either the students or the teacher ___ responsible for the mess. ||| is ||| are ||| were ||| have been
The company ___ opened a new branch in Shanghai. ||| has ||| have ||| are ||| were
The students in our school ___ required to wear uniforms. ||| are ||| is ||| was ||| has been
One of my friends ___ a doctor in this hospital. ||| is ||| are ||| were ||| have been
The list of names ___ on the desk. ||| is ||| are ||| were ||| have been
The books on the shelf ___ covered in dust. ||| are ||| is ||| was ||| has been
A pair of shoes ___ not enough for the trip. ||| is ||| are ||| were ||| have been
The number of cars on the road ___ rising every year. ||| is ||| are ||| were ||| have been
My glasses ___ broken again. ||| are ||| is ||| was ||| has been
The trousers ___ too long for me. ||| are ||| is ||| was ||| has been
The police ___ searching the area for clues. ||| are ||| is ||| was ||| has been
The equipment in the lab ___ very expensive. ||| is ||| are ||| were ||| have been
The information you sent ___ very helpful. ||| was ||| were ||| are ||| have been
All the furniture in the room ___ new. ||| is ||| are ||| were ||| have been
The police ___ arrested two suspects. ||| have ||| has ||| is ||| was
Some of the students ___ already left. ||| have ||| has ||| is ||| was
Most of the water ___ polluted. ||| is ||| are ||| were ||| have been
Half of the apples ___ rotten. ||| are ||| is ||| was ||| has been
The rest of the money ___ missing. ||| is ||| are ||| were ||| have been
Each of the boys ___ given a prize. ||| was ||| were ||| are ||| have been
Every student ___ required to bring a pencil. ||| is ||| are ||| were ||| have been
There ___ a lot of people in the hall. ||| are ||| is ||| was ||| has been
There ___ several reasons for the delay. ||| are ||| is ||| was ||| has been
There ___ little time left before the deadline. ||| is ||| are ||| were ||| have been
A variety of activities ___ offered at the summer camp. ||| are ||| is ||| was ||| has been
The majority of the students ___ in favor of the change. ||| are ||| is ||| was ||| has been
The percentage of smokers ___ decreased in recent years. ||| has ||| have ||| are ||| were
"""
G_FIXED_EXTRA = [(c[0], c[1], c[2], c[3], c[4]) for c in _rows(G_FIXED_EXTRA_RAW)]

# second vocabulary block (V31 scale-up): word ||| syn ||| ant ||| group ||| pos ||| gloss
VOCAB_EXTRA_RAW = """
calm ||| peaceful ||| nervous ||| calm ||| adj ||| relaxed and not worried
peaceful ||| calm ||| violent ||| calm ||| adj ||| quiet and without trouble
nervous ||| anxious ||| calm ||| calm ||| adj ||| worried and uneasy
anxious ||| nervous ||| calm ||| calm ||| adj ||| worried about what might happen
brave ||| courageous ||| cowardly ||| brave ||| adj ||| willing to face danger
courageous ||| brave ||| cowardly ||| brave ||| adj ||| showing courage
cowardly ||| timid ||| brave ||| brave ||| adj ||| easily frightened
timid ||| shy ||| brave ||| brave ||| adj ||| not confident or brave
clever ||| intelligent ||| foolish ||| clever ||| adj ||| quick to understand
intelligent ||| smart ||| foolish ||| clever ||| adj ||| able to learn and understand well
foolish ||| unwise ||| wise ||| clever ||| adj ||| not sensible
wise ||| sensible ||| foolish ||| clever ||| adj ||| able to make good judgments
smart ||| clever ||| stupid ||| clever ||| adj ||| quick-witted
stupid ||| foolish ||| smart ||| clever ||| adj ||| showing a lack of good sense
wealthy ||| rich ||| poor ||| wealth ||| adj ||| having a lot of money
rich ||| wealthy ||| poor ||| wealth ||| adj ||| having much money or property
poor ||| impoverished ||| wealthy ||| wealth ||| adj ||| having little money
impoverished ||| poor ||| wealthy ||| wealth ||| adj ||| very poor
noisy ||| loud ||| quiet ||| sound ||| adj ||| making a lot of noise
loud ||| noisy ||| quiet ||| sound ||| adj ||| producing a lot of sound
quiet ||| silent ||| noisy ||| sound ||| adj ||| making little or no noise
silent ||| quiet ||| noisy ||| sound ||| adj ||| completely quiet
hot ||| warm ||| cold ||| temperature ||| adj ||| having a high temperature
cold ||| chilly ||| hot ||| temperature ||| adj ||| having a low temperature
chilly ||| cold ||| warm ||| temperature ||| adj ||| rather cold
warm ||| cozy ||| cool ||| temperature ||| adj ||| slightly hot in a pleasant way
cool ||| chilly ||| warm ||| temperature ||| adj ||| slightly cold
wet ||| damp ||| dry ||| wetdry ||| adj ||| covered or soaked with water
dry ||| arid ||| wet ||| wetdry ||| adj ||| without water or moisture
damp ||| wet ||| dry ||| wetdry ||| adj ||| slightly wet
arid ||| dry ||| wet ||| wetdry ||| adj ||| very dry and without rain
cheap ||| inexpensive ||| expensive ||| price ||| adj ||| costing little money
expensive ||| costly ||| cheap ||| price ||| adj ||| costing a lot of money
inexpensive ||| cheap ||| costly ||| price ||| adj ||| not costing much
costly ||| expensive ||| cheap ||| price ||| adj ||| costing a lot
heavy ||| weighty ||| light ||| weight ||| adj ||| having a lot of weight
light ||| lightweight ||| heavy ||| weight ||| adj ||| not heavy
weighty ||| heavy ||| light ||| weight ||| adj ||| weighing a lot
lightweight ||| light ||| heavy ||| weight ||| adj ||| not heavy to carry
narrow ||| tight ||| wide ||| width ||| adj ||| small in width
wide ||| broad ||| narrow ||| width ||| adj ||| large in width
broad ||| wide ||| narrow ||| width ||| adj ||| large in distance from side to side
empty ||| vacant ||| full ||| emptyfull ||| adj ||| containing nothing
vacant ||| empty ||| occupied ||| emptyfull ||| adj ||| not being used
full ||| filled ||| empty ||| emptyfull ||| adj ||| containing as much as possible
occupied ||| busy ||| vacant ||| emptyfull ||| adj ||| being used by someone
young ||| youthful ||| old ||| modernity ||| adj ||| having lived for only a short time
old ||| aged ||| young ||| modernity ||| adj ||| having lived for a long time
elderly ||| aged ||| young ||| modernity ||| adj ||| old in age
aged ||| old ||| young ||| modernity ||| adj ||| very old
interesting ||| fascinating ||| boring ||| interest ||| adj ||| holding one's attention
fascinating ||| interesting ||| boring ||| interest ||| adj ||| extremely interesting
boring ||| dull ||| interesting ||| interest ||| adj ||| not interesting
dull ||| boring ||| interesting ||| interest ||| adj ||| not exciting or interesting
special ||| unique ||| ordinary ||| special ||| adj ||| different from what is usual
unique ||| unusual ||| common ||| special ||| adj ||| being the only one of its kind
ordinary ||| common ||| special ||| special ||| adj ||| not unusual
unusual ||| uncommon ||| ordinary ||| special ||| adj ||| not happening often
common ||| ordinary ||| unusual ||| special ||| adj ||| happening often or seen often
love ||| adore ||| hate ||| love ||| verb ||| care about someone very much
adore ||| love ||| hate ||| love ||| verb ||| love someone very much
hate ||| despise ||| love ||| love ||| verb ||| dislike someone or something very much
despise ||| hate ||| love ||| love ||| verb ||| feel strong dislike for
fast ||| rapid ||| slow ||| speed ||| adj ||| moving or happening quickly
rapid ||| quick ||| slow ||| speed ||| adj ||| happening or moving very fast
slow ||| sluggish ||| fast ||| speed ||| adj ||| not moving or happening quickly
quick ||| rapid ||| slow ||| speed ||| adj ||| done in a short time
sluggish ||| slow ||| fast ||| speed ||| adj ||| moving or reacting more slowly than normal
remember ||| recall ||| forget ||| memory ||| verb ||| bring something back to mind
recall ||| remember ||| forget ||| memory ||| verb ||| remember something from the past
repair ||| fix ||| break ||| repair ||| verb ||| mend something broken
fix ||| repair ||| damage ||| repair ||| verb ||| repair something
damage ||| harm ||| repair ||| repair ||| verb ||| cause harm to something
break ||| smash ||| repair ||| repair ||| verb ||| damage something so that it no longer works
smash ||| break ||| repair ||| repair ||| verb ||| break something violently
harm ||| damage ||| benefit ||| repair ||| verb ||| hurt or damage someone or something
buy ||| purchase ||| sell ||| trade ||| verb ||| get something by paying money
purchase ||| buy ||| sell ||| trade ||| verb ||| buy something
sell ||| vend ||| buy ||| trade ||| verb ||| give something in exchange for money
begin ||| start ||| end ||| start ||| verb ||| start doing something
start ||| begin ||| end ||| start ||| verb ||| begin to do something
end ||| conclude ||| begin ||| start ||| verb ||| finish or stop
conclude ||| end ||| begin ||| start ||| verb ||| bring something to an end
"""
VOCAB = VOCAB + [(c[0], c[1], c[2], c[3], c[4], c[5]) for c in _rows(VOCAB_EXTRA_RAW)]

# ===========================================================================
# 12. Short-answer QA banks (English answers, mostly one short sentence)
# ===========================================================================
CAPITALS_RAW = """
France ||| Paris
Italy ||| Rome
Spain ||| Madrid
Germany ||| Berlin
Japan ||| Tokyo
China ||| Beijing
Russia ||| Moscow
Egypt ||| Cairo
Canada ||| Ottawa
Australia ||| Canberra
India ||| New Delhi
Mexico ||| Mexico City
Greece ||| Athens
Portugal ||| Lisbon
Sweden ||| Stockholm
Norway ||| Oslo
Finland ||| Helsinki
Poland ||| Warsaw
Austria ||| Vienna
Turkey ||| Ankara
Argentina ||| Buenos Aires
South Korea ||| Seoul
Thailand ||| Bangkok
Vietnam ||| Hanoi
Indonesia ||| Jakarta
Switzerland ||| Bern
Netherlands ||| Amsterdam
Belgium ||| Brussels
Denmark ||| Copenhagen
Ireland ||| Dublin
Cuba ||| Havana
Kenya ||| Nairobi
Morocco ||| Rabat
Peru ||| Lima
New Zealand ||| Wellington
United Kingdom ||| London
United States ||| Washington, D.C.
Hungary ||| Budapest
Czech Republic ||| Prague
Romania ||| Bucharest
Bulgaria ||| Sofia
Croatia ||| Zagreb
Serbia ||| Belgrade
Ukraine ||| Kyiv
Chile ||| Santiago
Colombia ||| Bogota
Venezuela ||| Caracas
Ecuador ||| Quito
Uruguay ||| Montevideo
Paraguay ||| Asuncion
Bolivia ||| La Paz
Nigeria ||| Abuja
South Africa ||| Pretoria
Ethiopia ||| Addis Ababa
Ghana ||| Accra
Tanzania ||| Dodoma
Saudi Arabia ||| Riyadh
Iran ||| Tehran
Iraq ||| Baghdad
Israel ||| Jerusalem
Jordan ||| Amman
Lebanon ||| Beirut
Pakistan ||| Islamabad
Bangladesh ||| Dhaka
Nepal ||| Kathmandu
Malaysia ||| Kuala Lumpur
Singapore ||| Singapore
Philippines ||| Manila
Cambodia ||| Phnom Penh
Laos ||| Vientiane
Mongolia ||| Ulaanbaatar
Kazakhstan ||| Astana
Uzbekistan ||| Tashkent
Georgia ||| Tbilisi
Armenia ||| Yerevan
Azerbaijan ||| Baku
Belarus ||| Minsk
Latvia ||| Riga
Lithuania ||| Vilnius
Estonia ||| Tallinn
Iceland ||| Reykjavik
Luxembourg ||| Luxembourg
Malta ||| Valletta
Cyprus ||| Nicosia
Albania ||| Tirana
Slovenia ||| Ljubljana
Slovakia ||| Bratislava
Bosnia and Herzegovina ||| Sarajevo
Moldova ||| Chisinau
Afghanistan ||| Kabul
Syria ||| Damascus
Yemen ||| Sanaa
Sudan ||| Khartoum
Tunisia ||| Tunis
Algeria ||| Algiers
Libya ||| Tripoli
Uganda ||| Kampala
Zimbabwe ||| Harare
Zambia ||| Lusaka
Mozambique ||| Maputo
Angola ||| Luanda
Senegal ||| Dakar
"""
CAPITALS = [(c[0], c[1]) for c in _rows(CAPITALS_RAW)]

ACRONYMS_RAW = """
CPU ||| Central Processing Unit
GPU ||| Graphics Processing Unit
RAM ||| Random Access Memory
ROM ||| Read-Only Memory
USB ||| Universal Serial Bus
HTTP ||| HyperText Transfer Protocol
HTTPS ||| HyperText Transfer Protocol Secure
HTML ||| HyperText Markup Language
CSS ||| Cascading Style Sheets
JSON ||| JavaScript Object Notation
XML ||| Extensible Markup Language
SQL ||| Structured Query Language
API ||| Application Programming Interface
URL ||| Uniform Resource Locator
DNS ||| Domain Name System
FTP ||| File Transfer Protocol
SSH ||| Secure Shell
VPN ||| Virtual Private Network
LAN ||| Local Area Network
WAN ||| Wide Area Network
AI ||| Artificial Intelligence
ML ||| Machine Learning
NLP ||| Natural Language Processing
PDF ||| Portable Document Format
PNG ||| Portable Network Graphics
JPEG ||| Joint Photographic Experts Group
CEO ||| Chief Executive Officer
CFO ||| Chief Financial Officer
CTO ||| Chief Technology Officer
IPO ||| Initial Public Offering
VAT ||| Value Added Tax
GDP ||| Gross Domestic Product
GNP ||| Gross National Product
NATO ||| North Atlantic Treaty Organization
UN ||| United Nations
WHO ||| World Health Organization
IMF ||| International Monetary Fund
WTO ||| World Trade Organization
EU ||| European Union
FAQ ||| Frequently Asked Questions
GPS ||| Global Positioning System
LED ||| Light-Emitting Diode
LCD ||| Liquid Crystal Display
ISBN ||| International Standard Book Number
PIN ||| Personal Identification Number
OTP ||| One-Time Password
SLA ||| Service Level Agreement
KPI ||| Key Performance Indicator
ROI ||| Return on Investment
CRM ||| Customer Relationship Management
ERP ||| Enterprise Resource Planning
SaaS ||| Software as a Service
IoT ||| Internet of Things
TCP ||| Transmission Control Protocol
UDP ||| User Datagram Protocol
IP ||| Internet Protocol
SMTP ||| Simple Mail Transfer Protocol
IMAP ||| Internet Message Access Protocol
HR ||| Human Resources
PR ||| Public Relations
R&D ||| Research and Development
ASAP ||| As Soon As Possible
FYI ||| For Your Information
ETA ||| Estimated Time of Arrival
TBD ||| To Be Determined
DOB ||| Date of Birth
CV ||| Curriculum Vitae
IT ||| Information Technology
OS ||| Operating System
UI ||| User Interface
UX ||| User Experience
QA ||| Quality Assurance
"""
ACRONYMS = [(c[0], c[1]) for c in _rows(ACRONYMS_RAW)]

CURRENCIES_RAW = """
United States ||| the US dollar
Japan ||| the yen
United Kingdom ||| the British pound
China ||| the yuan
Eurozone ||| the euro
India ||| the rupee
Russia ||| the ruble
South Korea ||| the won
Canada ||| the Canadian dollar
Australia ||| the Australian dollar
Switzerland ||| the Swiss franc
Sweden ||| the Swedish krona
Norway ||| the Norwegian krone
Denmark ||| the Danish krone
Poland ||| the zloty
Czech Republic ||| the Czech koruna
Hungary ||| the forint
Turkey ||| the Turkish lira
Brazil ||| the real
Mexico ||| the peso
Argentina ||| the peso
South Africa ||| the rand
Egypt ||| the Egyptian pound
Nigeria ||| the naira
Kenya ||| the shilling
Thailand ||| the baht
Vietnam ||| the dong
Indonesia ||| the rupiah
Malaysia ||| the ringgit
Philippines ||| the peso
Singapore ||| the Singapore dollar
New Zealand ||| the New Zealand dollar
Saudi Arabia ||| the riyal
Israel ||| the shekel
United Arab Emirates ||| the dirham
Pakistan ||| the rupee
Bangladesh ||| the taka
Iran ||| the rial
Iraq ||| the dinar
Kuwait ||| the dinar
Morocco ||| the dirham
Ukraine ||| the hryvnia
Iceland ||| the krona
"""
CURRENCIES = [(c[0], c[1]) for c in _rows(CURRENCIES_RAW)]

SCIENCE_QA_RAW = """
Which planet orbits closest to the Sun? ||| Mercury.
Which planet is the hottest in our solar system? ||| Venus.
Which planet is known as the Red Planet? ||| Mars.
Which is the largest planet in our solar system? ||| Jupiter.
Which planet is famous for its bright rings? ||| Saturn.
Which planet is farthest from the Sun? ||| Neptune.
How many planets are there in our solar system? ||| Eight.
What is the largest mammal on Earth? ||| The blue whale.
Which is the fastest land animal? ||| The cheetah.
Which is the tallest animal in the world? ||| The giraffe.
What do bees make? ||| Honey.
How many legs does a spider have? ||| Eight.
How many legs does an insect have? ||| Six.
Which animal is known as the king of the jungle? ||| The lion.
What do caterpillars turn into? ||| Butterflies.
What do tadpoles turn into? ||| Frogs.
Which bird cannot fly but can run very fast? ||| The ostrich.
Which bird can hover in the air and fly backwards? ||| The hummingbird.
What is the largest bird in the world? ||| The ostrich.
What is the largest fish in the world? ||| The whale shark.
How many hearts does an octopus have? ||| Three.
What do plants need to make their own food? ||| Sunlight, water, and carbon dioxide.
What gas do plants take in from the air for photosynthesis? ||| Carbon dioxide.
Which gas do humans need to breathe? ||| Oxygen.
What is the chemical formula for water? ||| H2O.
What is the chemical formula for carbon dioxide? ||| CO2.
Which element has the chemical symbol 'Au'? ||| Gold.
Which element has the chemical symbol 'Ag'? ||| Silver.
Which element has the chemical symbol 'Fe'? ||| Iron.
Which element has the chemical symbol 'Cu'? ||| Copper.
Which element has the chemical symbol 'Na'? ||| Sodium.
Which element has the chemical symbol 'K'? ||| Potassium.
Which element has the chemical symbol 'O'? ||| Oxygen.
Which element has the chemical symbol 'H'? ||| Hydrogen.
Which element has the chemical symbol 'He'? ||| Helium.
Which element has the chemical symbol 'Hg'? ||| Mercury.
Which element has the chemical symbol 'Pb'? ||| Lead.
Which element has the chemical symbol 'Ca'? ||| Calcium.
Which element has the chemical symbol 'Zn'? ||| Zinc.
Which element has the chemical symbol 'Cl'? ||| Chlorine.
What is the hardest natural substance on Earth? ||| Diamond.
What is the center of an atom called? ||| The nucleus.
Which particles carry a negative charge? ||| Electrons.
Which particles carry a positive charge? ||| Protons.
Which particles have no electric charge? ||| Neutrons.
What force keeps the planets in orbit around the Sun? ||| Gravity.
What is the unit of electric current? ||| The ampere.
What is the unit of force? ||| The newton.
What is the unit of energy? ||| The joule.
What is the unit of power? ||| The watt.
What is the unit of frequency? ||| The hertz.
What is the SI unit of length? ||| The metre.
What is the SI unit of mass? ||| The kilogram.
What is the approximate speed of light in a vacuum? ||| About 300,000 kilometres per second.
At what temperature does water boil at sea level in Celsius? ||| 100 degrees Celsius.
At what temperature does water freeze at sea level in Celsius? ||| 0 degrees Celsius.
At what temperature does water boil at sea level in Fahrenheit? ||| 212 degrees Fahrenheit.
At what temperature does water freeze at sea level in Fahrenheit? ||| 32 degrees Fahrenheit.
What are the three states of matter? ||| Solid, liquid, and gas.
Which organ pumps blood around the human body? ||| The heart.
How many chambers does the human heart have? ||| Four.
What is the largest organ of the human body? ||| The skin.
What is the longest bone in the human body? ||| The femur.
How many bones are there in an adult human body? ||| 206.
How many teeth does an adult human usually have? ||| 32.
Which blood cells carry oxygen around the body? ||| Red blood cells.
Which vitamin does the skin produce when exposed to sunlight? ||| Vitamin D.
What is the largest organ inside the human body? ||| The liver.
How many chromosomes do humans have? ||| 46, or 23 pairs.
What is the powerhouse of the cell? ||| The mitochondria.
What is the process by which plants make their own food called? ||| Photosynthesis.
What is the study of living things called? ||| Biology.
What is the study of stars and planets called? ||| Astronomy.
What is the study of the Earth's structure called? ||| Geology.
What is the main gas in the Earth's atmosphere? ||| Nitrogen.
What is the second most abundant gas in the Earth's atmosphere? ||| Oxygen.
What is the largest ocean on Earth? ||| The Pacific Ocean.
What is the deepest ocean trench in the world? ||| The Mariana Trench.
What is the largest hot desert in the world? ||| The Sahara.
What is the highest mountain in the world? ||| Mount Everest.
What is the longest river in Africa? ||| The Nile.
What is the largest continent? ||| Asia.
How many continents are there on Earth? ||| Seven.
What is the name of our galaxy? ||| The Milky Way.
What is the natural satellite of the Earth called? ||| The Moon.
How many days are there in a leap year? ||| 366.
What is the approximate age of the Earth? ||| About 4.5 billion years.
Which instrument is used to measure temperature? ||| A thermometer.
Which instrument is used to measure atmospheric pressure? ||| A barometer.
Which instrument is used to measure electric current? ||| An ammeter.
What type of animal is a whale? ||| A mammal.
How many sides does a hexagon have? ||| Six.
What is absolute zero in degrees Celsius? ||| About minus 273 degrees Celsius.
What is the boiling point of water in kelvin? ||| 373 kelvin.
Which planet is often called Earth's twin? ||| Venus.
How many wings does a butterfly have? ||| Four.
Which continent is the largest cold desert on Earth? ||| Antarctica.
What is the study of weather called? ||| Meteorology.
What is the process of water changing from liquid to gas called? ||| Evaporation.
What is the process of gas changing into liquid called? ||| Condensation.
Which organ is mainly responsible for breathing? ||| The lungs.
Which organ filters waste from the blood? ||| The kidneys.
"""
SCIENCE_QA = [(c[0], c[1]) for c in _rows(SCIENCE_QA_RAW)]

HISTORY_QA_RAW = """
In which year did the Second World War come to an end? ||| 1945.
In which year did World War I begin? ||| 1914.
In which year did World War I end? ||| 1918.
In which year did the United States declare independence? ||| 1776.
In which year did the French Revolution begin? ||| 1789.
In which year did humans first land on the Moon? ||| 1969.
Who was the first person to walk on the Moon? ||| Neil Armstrong.
In which year did the Titanic sink? ||| 1912.
In which year did the Berlin Wall fall? ||| 1989.
In which year did the Soviet Union dissolve? ||| 1991.
Who was the first president of the United States? ||| George Washington.
Who is the author of 'Pride and Prejudice'? ||| Jane Austen.
Who is the author of 'Romeo and Juliet'? ||| William Shakespeare.
Who wrote 'Hamlet'? ||| William Shakespeare.
Who is the author of 'The Origin of Species'? ||| Charles Darwin.
Who wrote the novel '1984'? ||| George Orwell.
Who is the author of 'Animal Farm'? ||| George Orwell.
Who wrote the 'Harry Potter' series? ||| J. K. Rowling.
Who wrote 'The Great Gatsby'? ||| F. Scott Fitzgerald.
Who is the author of 'War and Peace'? ||| Leo Tolstoy.
Who painted the 'Mona Lisa'? ||| Leonardo da Vinci.
Who painted 'The Starry Night'? ||| Vincent van Gogh.
In which country can you find the Great Wall? ||| China.
In which city is the Eiffel Tower? ||| Paris, France.
In which city is the Colosseum? ||| Rome, Italy.
In which city is the Statue of Liberty? ||| New York City.
In which country are the Pyramids of Giza? ||| Egypt.
In which country is the Taj Mahal? ||| India.
In which country is Machu Picchu? ||| Peru.
In which country is the Great Barrier Reef? ||| Australia.
On which continent is the Sahara Desert? ||| Africa.
On which continent is the Amazon River? ||| South America.
In which year was the People's Republic of China founded? ||| 1949.
In which year did China begin its reform and opening-up policy? ||| 1978.
In which year did the Qing dynasty end? ||| 1912.
Who was the first emperor of a unified China? ||| Qin Shi Huang.
During which dynasty was the Great Wall largely rebuilt? ||| The Ming dynasty.
In which year did the May Fourth Movement take place? ||| 1919.
Which ancient civilization built the pyramids of Giza? ||| Ancient Egypt.
Which ship carried the Pilgrims to America in 1620? ||| The Mayflower.
Who was the leader of the Chinese revolution that ended the Qing dynasty? ||| Sun Yat-sen.
In which year was the United States Constitution signed? ||| 1787.
In which year was the Magna Carta signed? ||| 1215.
What was the name of the first artificial satellite? ||| Sputnik 1.
Who was the first woman to win a Nobel Prize? ||| Marie Curie.
Which scientist proposed the theory of general relativity? ||| Albert Einstein.
Who formulated the laws of motion? ||| Isaac Newton.
In which country did the Renaissance begin? ||| Italy.
"""
HISTORY_QA = [(c[0], c[1]) for c in _rows(HISTORY_QA_RAW)]

TECH_QA_RAW = """
What does a 404 response mean? ||| Not Found.
What does a 500 response mean? ||| Internal Server Error.
What does a 403 response mean? ||| Forbidden.
What does a 401 response mean? ||| Unauthorized.
What does a 200 response mean? ||| OK.
What does a 301 response mean? ||| Moved Permanently.
Which HTTP status code means 'Not Found'? ||| 404.
Which HTTP status code means 'OK'? ||| 200.
Which protocol is used to send email? ||| SMTP.
Which protocol translates domain names into IP addresses? ||| DNS.
Which protocol provides encrypted web traffic? ||| HTTPS.
What is the main purpose of a hash function? ||| It maps data of any size to a fixed-size value.
How many steps does binary search take on an array of n items, in big-O notation? ||| O(log n).
What is the purpose of JOIN in SQL? ||| It combines rows from two tables based on a related column.
Which data structure removes the first item added first? ||| A queue.
What is a stack? ||| A data structure that follows last in, first out.
What is a queue? ||| A data structure that follows first in, first out.
What is an algorithm? ||| A step-by-step procedure for solving a problem.
What is a variable in programming? ||| A named storage location that holds a value.
What is a function in programming? ||| A reusable block of code that performs a specific task.
What is an API? ||| An application programming interface that lets software components communicate.
How does TCP differ from UDP? ||| TCP is reliable and ordered, while UDP is faster and connectionless.
How many layers does the OSI model have? ||| Seven.
What does the OSI model describe? ||| It describes network communication in seven layers.
What does OSI stand for? ||| Open Systems Interconnection.
In statistics, what does a p-value measure? ||| The probability of the observed result under the null hypothesis.
What is inflation? ||| Inflation is a general rise in prices over time.
What is a database index? ||| A data structure that speeds up lookups in a table.
What is a cache? ||| A fast temporary store for frequently used data.
What does a CPU do? ||| It executes instructions and performs calculations.
What is RAM used for? ||| Temporary storage of data and instructions currently in use.
What is an operating system? ||| Software that manages hardware and software resources.
What is a compiler? ||| A program that translates source code into machine code.
What is a bug in software? ||| An error or defect that causes incorrect behaviour.
What is version control? ||| A system that tracks changes to code over time.
What is a pull request? ||| A request to review and merge code changes.
What is an API endpoint? ||| A specific URL where an API can be accessed.
What is JSON? ||| A lightweight text format for storing and exchanging data.
What is a query? ||| A request for data from a database.
What is machine learning? ||| A field of AI where systems learn patterns from data.
What is a neural network? ||| A computing model inspired by the structure of the brain.
What is a large language model? ||| A model trained on large amounts of text to generate and understand language.
What is cloud computing? ||| The delivery of computing services over the internet.
What is open source? ||| Software whose source code is publicly available.
What is encryption? ||| The process of encoding data so only authorised parties can read it.
What is two-factor authentication? ||| A security method that requires two different forms of verification.
What is a firewall? ||| A system that monitors and controls network traffic.
What is bandwidth? ||| The maximum amount of data that can be transferred per unit of time.
What is latency? ||| The time it takes for data to travel from one point to another.
What is a server? ||| A computer or program that provides services to clients.
What is the difference between a compiler and an interpreter? ||| A compiler translates all code before execution; an interpreter executes code line by line.
What is the purpose of unit testing? ||| To check that individual parts of a program work as expected.
How many bits are in a byte? ||| Eight.
What is binary? ||| A number system that uses only 0 and 1.
What is a database? ||| An organised collection of data that can be searched and updated.
What is an IP address? ||| A numerical label assigned to a device on a network.
What is a thread? ||| A single sequence of instructions that a program can execute.
What is a deadlock? ||| A situation where two or more processes wait for each other forever.
What is a race condition? ||| A bug where the result depends on the timing of concurrent operations.
What is refactoring? ||| Restructuring existing code without changing its behaviour.
What is a merge conflict? ||| A situation where two sets of changes cannot be combined automatically.
"""
TECH_QA = [(c[0], c[1]) for c in _rows(TECH_QA_RAW)]

MISC_QA_RAW = """
Why is regular exercise good for you? ||| It strengthens the heart and improves overall health.
What is a decimal number? ||| A number that uses a decimal point to show tenths, hundredths, and so on.
Name the three branches of the United States government. ||| Legislative, executive, and judicial.
What is one health benefit of drinking enough water? ||| It helps the body stay hydrated and function properly.
Why should people eat vegetables? ||| They provide vitamins and fibre.
What is a healthy amount of sleep for most adults? ||| Seven to nine hours per night.
Why is handwashing important? ||| It helps prevent the spread of germs.
What should you do if you feel tired while driving? ||| Stop and rest before continuing.
What is the meaning of the idiom 'break the ice'? ||| To start a conversation in an awkward situation.
What does the idiom 'hit the books' mean? ||| To study hard.
What does the phrase 'a piece of cake' mean? ||| Something very easy to do.
What does 'once in a blue moon' mean? ||| Very rarely.
What does it mean to be 'under the weather'? ||| To feel ill or unwell.
What does 'cost an arm and a leg' mean? ||| To be very expensive.
What does 'spill the beans' mean? ||| To reveal a secret.
What does 'on cloud nine' mean? ||| Extremely happy.
What does 'get cold feet' mean? ||| To suddenly feel nervous about doing something.
What does 'call it a day' mean? ||| To stop working for the day.
What does 'in the same boat' mean? ||| In the same difficult situation as others.
What does 'pull someone's leg' mean? ||| To joke with someone.
What does 'keep an eye on' mean? ||| To watch something carefully.
What does 'a blessing in disguise' mean? ||| Something that seems bad but turns out to be good.
What is the capital of France? ||| Paris.
Why is it important to get enough sleep? ||| It helps the brain and body recover and function well.
What is a healthy way to manage stress? ||| Regular exercise, enough sleep, and talking to someone you trust.
Why is breakfast often called the most important meal of the day? ||| It gives the body energy after a night without food.
What is one benefit of reading every day? ||| It improves vocabulary and knowledge.
Why is teamwork important at work? ||| It helps people combine their skills and finish tasks faster.
What is the purpose of a meeting agenda? ||| To list the topics and order of a meeting.
Why should you back up important files? ||| To recover them if the original copies are lost or damaged.
"""
MISC_QA = [(c[0], c[1]) for c in _rows(MISC_QA_RAW)]

REWRITE_RAW = """
She goes to school by bus. ||| She went to school by bus.
He walks to work every day. ||| He walked to work every day.
They play football on Saturdays. ||| They played football on Saturdays.
My sister studies English in the evening. ||| My sister studied English in the evening.
The children clean the classroom after school. ||| The children cleaned the classroom after school.
We visit our grandparents every weekend. ||| We visited our grandparents every weekend.
Tom watches a movie on Friday. ||| Tom watched a movie on Friday.
The teacher writes a letter to the parents. ||| The teacher wrote a letter to the parents.
I take the subway to the office. ||| I took the subway to the office.
She buys bread at the corner shop. ||| She bought bread at the corner shop.
He runs in the park every morning. ||| He ran in the park every morning.
They swim in the pool every Sunday. ||| They swam in the pool every Sunday.
We meet at the library after class. ||| We met at the library after class.
My brother draws pictures in his free time. ||| My brother drew pictures in his free time.
The bus leaves at seven o'clock. ||| The bus left at seven o'clock.
She reads a book before bed. ||| She read a book before bed.
I eat breakfast at home. ||| I ate breakfast at home.
He writes a report every Friday. ||| He wrote a report every Friday.
The dog sleeps under the table. ||| The dog slept under the table.
We go to the gym after work. ||| We went to the gym after work.
My parents cook dinner together. ||| My parents cooked dinner together.
She sings in the school choir. ||| She sang in the school choir.
The children play in the garden. ||| The children played in the garden.
I send an email to my manager. ||| I sent an email to my manager.
He finishes work at six. ||| He finished work at six.
"""
REWRITE = [(c[0], c[1]) for c in _rows(REWRITE_RAW)]
