# -*- coding: utf-8 -*-
"""Chinese fineweb edu v2 cleaner + quality gates (2026-12-21)."""
from __future__ import annotations

import html
import re
from collections import Counter

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
LAT_RE = re.compile(r"[A-Za-z]")
WS_RE = re.compile(r"[ \t\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]+")
ZERO_WIDTH = "\u200b\u200c\u200d\ufeff\u2060"
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
MOJI_RE = re.compile(
    r"\ufffd|锟斤拷|烫烫烫|屯屯屯|Ã[\x80-\xbfA-Za-z]|â€|ï»¿|ä¸|å[\x80-\xbf]|æ[\x80-\xbf]|"
    r"锛|鐨|鈥|銆|璁|闂|瀹|寮|鍚|鎴|涓|銆傚|鐨勬|锛屾|涓€")
URL_RE = re.compile(r"https?://[^\s<>\"'）)】\]]+|www\.[A-Za-z0-9.-]+")
MD_IMG_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
MD_LINK_RE = re.compile(r"\[([^\[\]\n]{1,120})\]\([^)\n]*\)")
MD_BOLD_RE = re.compile(r"\*\*([^*\n]{1,80})\*\*")
MD_HEAD_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.M)
HTML_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9]{0,12}(?:\s[^<>]{0,300})?/?>")
HTML_ENTITY_NUM = re.compile(r"&#(x?[0-9a-fA-F]{1,6});")

# ---- weighted keyword sets -------------------------------------------------
AD3 = re.compile(
    r"立即购买|抢购|限时特惠|限时优惠|限时折扣|免费领取|领取优惠|咨询热线|订购热线|客服热线|"
    r"加微信|加我微信|加微信号|长按识别|点击领取|点击下载|下载APP|下载App|APP下载|"
    r"旗舰店|正品保证|假一赔十|假一赔|包邮|欢迎来电|竭诚欢迎|光临洽谈|厂家直销|厂家供应|厂家批发|"
    r"日赚|月入过万|导师带|回血|六合彩|时时彩|百家乐|娱乐城|棋牌|博彩|赌球|买球|下注|投注|"
    r"澳门威尼斯人|葡京|约炮|成人视频|裸聊|招嫖|代考|论文代写|代写论文|刷单|刷量|代刷|"
    r"破解版|百度云|网盘|资源下载|在线观看|免费观看|全集在线|会员免费|充值优惠|首充|"
    r"微信咨询|QQ咨询|客服微信|添加微信|立即咨询|点击咨询|"
    r"低价出售|高价回收|专业办理|包过|保过|内部资料|绝密押题|押题密卷|"
    r"立即报名|火热报名|报名咨询|免费试听|名师一对一")
AD2 = re.compile(
    r"优惠|折扣|特价|低至|仅需|招商|加盟|诚招|代理|微商|二维码|旗舰|正品|品质保证|价格优惠|"
    r"厂家|直销|免费下载|报名|培训班|辅导班|补习|一对一|提分|押题|真题|答案|扫码|扫一扫|"
    r"客户端下载|点击进入|点击查看|立即查看|马上领取|限时|特惠|促销|办证|返利|免费咨询|"
    r"在线咨询|电话咨询|精品课程|秒杀")
NAV3 = re.compile(
    r"返回首页|当前位置|您的位置|网站地图|免责声明|广告服务|意见反馈|友情链接|上一篇|下一篇|"
    r"相关阅读|相关推荐|热门推荐|猜你喜欢|延伸阅读|往期回顾|点击排行|推荐文章|更多精彩|阅读原文|"
    r"查看原文|责任编辑|本文转自|转载自|转载于|文章来源|侵删|如有侵权|联系删除|阅读量|"
    r"分享到|关闭窗口|用户中心|会员中心|ICP备|公网安备|禁止转载|转载请注明|"
    r"更多>>|点击进入|版权所有|All Rights Reserved|Copyright ©|copyright ©|返回顶部|字体：|"
    r"打印本页|关闭本页|投稿邮箱|扫描二维码|关注我们|关注公众号|加入收藏|设为首页|在线留言|"
    r"新闻中心|产品中心|网站首页")
NAV2 = re.compile(
    r"首页|关于我们|联系我们|版权声明|原标题|本文来自|来源：|来源:|作者：|作者:|发布时间|更新时间|"
    r"发布于|浏览次数|人气：|上一篇：|下一篇：")
SEO3 = re.compile(
    r"相关文章|相关推荐|热门文章|热门标签|为你推荐|推荐阅读|精彩推荐|最新发布|最新更新|"
    r"十大品牌|哪家好|哪个好|多少钱|价格是多少|官网价格|上门服务|正规机构|"
    r"专业鉴定|图片大全|高清图片|视频大全|下载地址|手机版|官方版|免费下载安装|正版下载|"
    r"软件下载|游戏下载|十大排名|品牌排行榜|口碑怎么样|效果好不好|值得买吗|在哪里买|地址在哪里|"
    r"联系电话|联系方式|服务热线|免费热线|在线客服|QQ在线")
SEO1 = re.compile(
    r"是什么|有哪些|有什么区别|怎么办|怎么治|如何治疗|好不好|方法有哪些|有哪些方法|怎么办理|"
    r"怎么申请|如何申请|需要什么条件|有哪些条件|哪里好|怎么选|怎么挑")
TMPL = re.compile(
    r"满意请采纳|赶快收藏|欢迎收藏|希望对大家有所帮助|小编提醒|小编推荐|"
    r"小编为您|下面是小编为大家|如有用请|码字不易|点赞\+关注|一键三连|欢迎转发|转发收藏|"
    r"欢迎大家转发|欢迎点赞|点个赞|关注公众号|长按二维码|扫描二维码|更多精彩内容|每日更新|"
    r"吐血整理|超级实用|建议收藏|建议转发|赶紧收藏|记得收藏|别忘了点赞|关注不迷路|"
    r"小编整理|小编为大家|本文由.{0,12}(?:整理|编辑|原创)|本站(?:整理|编辑)|本网(?:整理|编辑)|"
    r"今日推荐|相关专题|专题推荐|欢迎分享|欢迎转载|请注明出处|点击蓝字|"
    r"点击上方|置顶公众号|欢迎关注|扫描关注|点击关注|识别二维码|回复关键词|后台回复|"
    r"领取资料|免费资料|加群|进群")
LIST_PREFIX_RE = re.compile(r"^\s*[*#;\-•·●■◆▶►→]+\s*")


def preclean(t: str) -> tuple[str, dict]:
    """Light textual normalization (HTML/markdown/whitespace/control chars)."""
    info = {}
    if not isinstance(t, str):
        return "", {"raw_len": 0}
    info["raw_len"] = len(t)
    x = t.replace("\r\n", "\n").replace("\r", "\n")
    for z in ZERO_WIDTH:
        x = x.replace(z, "")
    x = CTRL_RE.sub("", x)
    x = HTML_TAG_RE.sub(" ", x)
    x = html.unescape(x)
    x = MD_IMG_RE.sub(" ", x)
    x = MD_LINK_RE.sub(r"\1", x)
    x = MD_BOLD_RE.sub(r"\1", x)
    x = MD_HEAD_RE.sub("", x)
    x = x.replace("__", " ").replace("**", " ")
    # lines
    out = []
    for ln in x.split("\n"):
        ln = WS_RE.sub(" ", ln.replace("\u00a0", " ")).strip()
        if not ln:
            continue
        if re.fullmatch(r"[-—_=~*#·•\.。,，、;；:：\s]+", ln):
            continue
        if re.fullmatch(r"(?:!\[\]|[|+\-=: ]{3,}|<[^>]+>|&[a-z]+;)", ln, re.I):
            continue
        # markdown table rows: drop lines that are mostly pipes
        if ln.count("|") >= 4 and ln.count("|") > len(ln) * 0.2:
            continue
        # leading list markers kept as plain text
        ln = re.sub(r"^\s{0,2}(?:[-*+•·●■◆▶►→]|\d{1,2}[.、)）]|[（(]\d{1,2}[)）])\s+", "", ln)
        out.append(ln)
    x = "\n".join(out)
    x = re.sub(r"[ \t]{2,}", " ", x)
    x = re.sub(r"\n{3,}", "\n\n", x).strip()
    info["clean_len"] = len(x)
    return x, info


def analyze(t: str):
    """Compute features on the precleaned text; return (reason, feats)."""
    f = {}
    L = len(t)
    cjk = len(CJK_RE.findall(t))
    latin = len(LAT_RE.findall(t))
    nonspace = sum(1 for c in t if not c.isspace()) or 1
    f.update(len=L, cjk=cjk, cjk_latin_ratio=round(cjk / max(cjk + latin, 1), 4),
             cjk_nonws=round(cjk / nonspace, 4),
             digits=sum(1 for c in t if c.isdigit()))
    f["digit_ratio"] = round(f["digits"] / nonspace, 4)
    f["ad3"] = len(AD3.findall(t)); f["ad2"] = len(AD2.findall(t))
    f["nav3"] = len(NAV3.findall(t)); f["nav2"] = len(NAV2.findall(t))
    f["seo3"] = len(SEO3.findall(t)); f["seo1"] = len(SEO1.findall(t))
    f["tmpl"] = len(TMPL.findall(t))
    f["moji"] = len(MOJI_RE.findall(t)); f["fffd"] = t.count("\ufffd")
    f["urls"] = len(URL_RE.findall(t))
    lines = [x.strip() for x in t.split("\n") if x.strip()]
    ne = len(lines)
    f["lines"] = ne
    f["short_line_ratio"] = round(sum(1 for x in lines if len(x) < 12) / max(ne, 1), 4)
    ll = [x for x in lines if len(x) >= 12]
    f["dup_line_ratio"] = round((len(ll) - len(set(ll))) / max(len(ll), 1), 4) if len(ll) >= 4 else 0.0
    f["toc_line_ratio"] = round(sum(1 for x in lines if re.search(r"\.{3,}\s*\d{1,4}\s*$", x) or re.fullmatch(r"[\d\.\-、（）()\s]+", x)) / max(ne, 1), 4)
    f["digit_line_ratio"] = round(sum(1 for x in lines if re.fullmatch(r"[\d\.\-、（）()\s]+", x)) / max(ne, 1), 4)
    s = re.sub(r"\s+", "", t)
    if len(s) >= 100:
        g = [s[i:i + 8] for i in range(0, len(s) - 7, 3)]
        f["char8_uniq"] = round(len(set(g)) / max(len(g), 1), 4)
    else:
        f["char8_uniq"] = 1.0
    # duplicate sentence ratio
    sents = [x.strip() for x in re.split(r"[。！？!?\n]+", t) if len(x.strip()) >= 12]
    if len(sents) >= 4:
        c = Counter(sents)
        f["dup_sent_ratio"] = round(sum(v - 1 for v in c.values() if v > 1) / len(sents), 4)
    else:
        f["dup_sent_ratio"] = 0.0
    return f


# ---- thresholds ------------------------------------------------------------
MIN_CHARS = 300
MAX_CHARS = 120_000
MIN_CJK = 100
MIN_CJK_RATIO = 0.45
MIN_CJK_NONWS = 0.25
MAX_DIGIT_RATIO = 0.30


def gate(f: dict):
    """Return drop reason (str) or None to keep."""
    if f["len"] < MIN_CHARS:
        return "short"
    if f["len"] > MAX_CHARS:
        return "too_long"
    if f["cjk"] < MIN_CJK or f["cjk_latin_ratio"] < MIN_CJK_RATIO:
        return "low_chinese"
    if f["cjk_nonws"] < MIN_CJK_NONWS or f["digit_ratio"] > MAX_DIGIT_RATIO:
        return "low_info_digits"
    if f["fffd"] >= 2 or f["moji"] >= 2 or f.get("ctrl", 0) > 0:
        return "garble_moji"
    # ads / promotion (high precision: strong CTA phrases only; weak words counted 0)
    if f["ad3"] >= 2 or (f["ad3"] >= 1 and f["len"] < 1200):
        return "ad_seo"
    # navigation / boilerplate chrome
    if f["nav3"] >= 3 or (f["nav3"] >= 2 and f["len"] < 1500):
        return "nav_boilerplate"
    # SEO question farms: strong SEO chrome + question spam
    if f["seo3"] >= 3 or (f["seo3"] >= 2 and f["len"] < 1500) or (f["seo3"] >= 1 and f["seo1"] >= 8):
        return "seo_farm"
    # content-farm / AI templates
    if f["tmpl"] >= 2 or (f["tmpl"] >= 1 and f["len"] < 1200):
        return "template_farm"
    # repetition / garbled
    if f["dup_line_ratio"] >= 0.30 or f["dup_sent_ratio"] >= 0.35:
        return "duplicate_internal"
    if f["char8_uniq"] < 0.35:
        return "low_entropy"
    if f["toc_line_ratio"] >= 0.5 and f["lines"] >= 8:
        return "toc_dump"
    return None


if __name__ == "__main__":
    print("module ok")
