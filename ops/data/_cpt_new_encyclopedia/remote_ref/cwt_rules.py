# -*- coding: utf-8 -*-
"""CWT2.0-HQ cleaning rules (draft -> final) used by pass1 & QA."""
import re
import audit_lib as A

STOCK = re.compile(r"股民福利|十大金股|金股|掘金|黄金坑|牛股|涨停|主力资金|资金流向|资金净流出|资金净流入|换手率|游资|散户|机构调研|建议关注|加仓|减仓|抄底|建仓|目标价|买入评级|推荐评级|龙虎榜|北向资金|两市成交额|创业板指|沪指|深成指|三大股指|个股|题材股|概念股|A股|股票|股价|大盘|券商|牛市|熊市|操盘")
BOILER = re.compile(r"点击查看|责任编辑|编辑[:：]|来源[:：]|原标题|本文转自|本文来自|转载自|免责声明|版权声明|郑重声明|推荐阅读|相关阅读|猜你喜欢|版权所有|如有侵权|侵删|更多精彩|关注我们|关注公众号|长按二维码|扫码关注|点击进入|点击下载|阅读原文|查看详情|上一篇|下一篇|当前位置|您所在的位置|首页\s*>|首页\s*＞")
AD = re.compile(r"立即领取|免费领取|限时|特价|优惠|折扣|领取|抢购|秒杀|低至|仅需|立即购买|咨询热线|订购热线|客服热线|招商|加盟|代理|诚招|加微信|加我微信|微信号|QQ号|二维码|扫一扫|扫码|长按识别|欢迎来电|欢迎咨询|联系我们|我司|本公司|厂家直销|厂家供应|价格优惠|品质保证|旗舰店|正品保证|假一赔十|包邮|电话咨询|竭诚欢迎|光临洽谈")
URL = re.compile(r"https?://|www\.[a-z0-9-]+\.|\.com\b|\.cn\b|\.net\b|\.org\b", re.I)
PHONE = re.compile(r"(?<!\d)(?:1[3-9]\d{9}|0\d{2,3}[-— ]?\d{7,8}|\d{3,4}-\d{7,8})(?!\d)")
QQ = re.compile(r"(?:QQ|qq|Q群|qq群|扣扣)\s*(?:群|号)?\s*[:：]?\s*\d{5,12}|微信\s*[:：]\s*[A-Za-z0-9_\-]{4,20}")
WX_STRONG = re.compile(r"加微信|加我微信|微信号|微信搜索|扫一扫|二维码|扫码|长按识别|关注公众号|公众号[:：]")
TEMPLATE = re.compile(r"lorem ipsum|\bplaceholder\b|TODO|待补充|暂无内容|请稍后|此处填写|敬请期待|未完待续|（未完）|\(未完\)")
SEO2 = re.compile(r"相关文章|相关推荐|热门文章|热门标签|关键词|标签[:：]|为你推荐|推荐阅读|精彩推荐|最新发布|最新更新|排行榜|十大品牌|排名|哪家好|哪个好|怎么样|多少钱|价格是多少|报价|价格表|收费标准|官网价格|厂家直销|厂家供应|厂家批发|上门服务|正规机构|专业鉴定|快速办理|在哪里|是什么|有哪些|方法有哪些|怎么治|如何治疗|怎么办|好不好|有哪些品牌|图集|图片大全|高清图片|视频大全|在线观看|免费观看|全集在线|下载地址|网盘|百度云|资源下载|破解版|免费下载|完整版|最新版|手机版|官方版|app下载|APP下载|下载安装|正版下载|软件下载|游戏下载")

Q_MIN = 0.91
MIN_TOKENS = 150


def _distinct(pat, text):
    return len(set(m.group(0) for m in pat.finditer(text)))


def classify(text, q, dom, n_tokens):
    """Return (reason or None, features dict). n_tokens = len(ids)+1 incl EOS."""
    ns = sum(1 for c in text if not c.isspace())
    cjk = len(A.CJK_RE.findall(text))
    cr = cjk / max(1, ns)
    f = {"cjk_ratio": round(cr, 4)}
    if q < Q_MIN:
        return "Q_quality", f
    if ("\ufffd" in text) or any(0xE000 <= ord(c) <= 0xF8FF for c in text) or \
       any((ord(c) < 32 and c not in "\n\t\r") or 0x7f <= ord(c) <= 0x9f for c in text) or \
       A.KW["mojibake_gbk"].search(text) or A.KW["mojibake_latin"].search(text):
        return "G_garble", f
    if cr < 0.5:
        return "N_nonzh", f
    if n_tokens < MIN_TOKENS:
        return "S_short", f
    if A.KW["spun"].search(text) or A.KW["ai_template"].search(text) or TEMPLATE.search(text) or \
       A.KW["gamble"].search(text) or A.KW["adult"].search(text) or A.KW["drug"].search(text) or A.KW["cult"].search(text):
        return "T_spun_template", f
    if PHONE.search(text) or QQ.search(text) or URL.search(text) or WX_STRONG.search(text):
        return "C_contact", f
    if dom == "dialogue":
        return "D_dialogue", f
    ad_d = _distinct(A.KW["ad"], text) + _distinct(AD, text)
    seo_d = _distinct(A.KW["seo"], text) + _distinct(SEO2, text)
    boi_d = _distinct(BOILER, text)
    stk_d = _distinct(STOCK, text)
    score = (ad_d >= 2) + (ad_d >= 3) + (seo_d >= 2) + (seo_d >= 3) + (boi_d >= 2) + (boi_d >= 3) + (stk_d >= 2) + (stk_d >= 3)
    f.update({"ad_d": ad_d, "seo_d": seo_d, "boiler_d": boi_d, "stock_d": stk_d, "dirt_score": int(score)})
    if score >= 2:
        return "D_seo_ad_stock", f
    return None, f
