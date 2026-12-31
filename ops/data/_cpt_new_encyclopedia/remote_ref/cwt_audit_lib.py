# -*- coding: utf-8 -*-
"""Feature extraction + rule hit counters for the cpt800m mixed-profile audit.

All functions are pure (text, token ids) -> dict.  Thresholds are applied in
analyze_mixed.py so the raw features can be re-sliced without re-decoding.
"""
import re

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
CJK_EXT_RE = re.compile(r"[\U00020000-\U0002a6df\U0002a700-\U0002ebef\U00030000-\U0003134f]")
WORD_RE = re.compile(r"[A-Za-z]+")
FFFD = "\ufffd"


def q(a, p):
    if not a:
        return None
    s = sorted(a)
    return s[min(len(s) - 1, int(p * (len(s) - 1)))]


# --------------------------------------------------------------------------- #
# keyword / pattern sets
# --------------------------------------------------------------------------- #
def R(p):
    return re.compile(p, re.I | re.M)


KW = {
    # ads / promotion / lead-gen
    "ad": R(r"广告|推广|优惠|折扣|领取|免费领取|限时|特惠|促销|抢购|秒杀|低至|仅需|立即购买|咨询热线|订购热线|客服热线|招商|加盟|代理|诚招|微商|加微信|加我微信|微信号|QQ号|二维码|扫一扫|扫码|长按识别|点击领取|点击查看|点击下载|下载APP|下载App|APP下载|应用下载|官网|旗舰店|正品保证|假一赔十|包邮|特价|电话咨询|欢迎来电|欢迎咨询|联系我们|竭诚欢迎|光临洽谈|我司|本公司|本公司主要|厂家直销|厂家供应|价格优惠|品质保证|信誉第一|质量第一|服务周到"),
    # site navigation / chrome / legal boilerplate
    "nav": R(r"首页|返回首页|当前位置|您的位置|您现在的位置|网站地图|关于我们|联系我们|版权声明|免责声明|广告服务|意见反馈|友情链接|上一篇|下一篇|相关阅读|相关推荐|热门推荐|猜你喜欢|延伸阅读|往期回顾|点击排行|推荐文章|更多精彩|更多>>|阅读原文|查看原文|来源：|作者：|责任编辑|编辑：|原标题|本文来自|本文转自|转载自|转载于|文章来源|文章来源于|版权归|侵删|如有侵权|联系删除|发布者|浏览：|阅读量|分享到|字体：|大 中 小|打印|关闭窗口|登录|注册|退出登录|用户中心|会员中心|上一篇：|下一篇："),
    # SEO / question-farm / download-farm
    "seo": R(r"相关文章|相关推荐|热门文章|热门标签|关键词|标签：|TAG|tags|为你推荐|推荐阅读|精彩推荐|最新发布|最新更新|排行榜|十大品牌|十大|排名|哪家好|哪个好|怎么样|多少钱|价格是多少|报价|价格表|收费标准|官网价格|厂家直销|厂家供应|厂家批发|上门服务|正规机构|专业鉴定|快速办理|在哪里|是什么|有哪些|方法有哪些|怎么治|如何治疗|怎么办|好不好|有哪些品牌|图集|图片大全|高清图片|视频大全|在线观看|免费观看|全集在线|下载地址|网盘|百度云|资源下载|破解版|免费下载|完整版|最新版|手机版|官方版|app下载|APP下载|免费下载安装|正版下载|软件下载|游戏下载"),
    # exam / Q&A-with-answer leakage
    "qa": R(r"【答案】|参考答案|正确答案|答案：|答案:|【解析】|解析[:：]|故选|因此选|本题选|中公解析|华图解析|试题答案|参考答案及解析|标准答案|答案解析|【例\d|例题|单选题|多选题|判断题|填空题|选择题|简答题|论述题|问答题|材料分析题|阅读理解|完形填空|听力理解|作文题|高考|中考|考研|公考|公务员考试|事业单位|教师资格|试卷|真题|模拟题|押题|冲刺卷|得分|满分|考点|知识点|练习题|课后习题|习题|期末|期中|月考|单元测试|课后作业|作业答案|解析:|参考答案:"),
    # "名人名言拼贴" AI content-farm template (observed in zh_replay)
    "ai_template": R(r"说过这样一句名言|说过一句富有哲理的话|在不经意间这样说过|曾经提到过|曾经说过|这句话把我们带到了一个新的维度|带着这句话|带着这些问题|我们还要更加慎重的审视这个问题|这启发了我接下来如何发展|这对于我们来说有着重要的意义|所谓[^。！？]{0,30}关键是|世界不是劳动的艺术品吗|没有劳动就没有世界|这句话虽然很短|但令我浮想联翩|这是不可避免的|它既有有利的一面，也有不利的一面|到底应该如何实现|仍然代表了一定的意义|这不禁令人深思|是[^。！？]{0,20}决定了[^。！？]{0,20}的发展|引发了无数的思考|每个人都不得不面对这些问题|面对这些问题|这种事实对本人来说意义重大|经过上述讨论|总结的来说|那么，我认为"),
    # auto-spun / synonym-replaced garbage (伪原创)
    "spun": R(r"质地搜检|质地监视|质地保障|搜检差异|占定合|分娩班组|分娩资料|理会、留样|质素|融化掉了|冷螫|孙昌慜|不以|未熟再行冷|滥用用作|有限于|拒之门外|不雅地|攻讦|泯灭大年夜量|所荷权|法式实行|担任和|暗。成为了|的排名老是正在转化|原本车间主任们|充栋|叹为观止|不得不|不能不说"),
    # machine-translation-ish / broken Chinese (weak marker, manual precision check needed)
    "mt": R(r"这可以让|会让您|您可以|您的|请参阅|请参见|如下所示|以下示例|它是一个|它是一种|它是一个|将会是|将会被|被认为是|被称为|作为一个|这是一个|这是一种|其中之一|在这种情况下|在这种情况下|在很大程度上|在很大程度上|在一定程度上|在这种情况下|进行了一个|进行了一次|进行了详细|表现出|展示出|提供了|为您|通过使用|使用户|使得用户|这是一个非常|这是由于|这是因为|此外，它|此外它|同时，它|然而，它|因此，它|但是，它|当您|如果您|他们可以|它们可以|我们可以看到|我们可以看到|正如我们所知|众所周知"),
    # garbled / mojibake markers
    "mojibake_gbk": R(r"锛|鐨|鈥|銆|浜�|鏄|涓€|缂|鏂囧|鍏|鐢|鍙|閲|鏈夋|璁|闂|瀹|寮€|鍚|鎴|涓€|銆傚|鐨勬|锛屾|鐨勶|鏄|浜庢|杩欎|娌℃|鏄|鍜屾|鍦ㄨ|涓嶆|鍚楋|涔堬|鎴戜|浠栦|浣犲|浣犲ソ|杩欓噷|涓嶆槸|鐨勮|浜嗭|鍟婂|鍙|閲屻€|鐨勪|鏄|鏄|鐨勭|鍜|浜嗐€|銆€"),
    "mojibake_latin": R(r"[ÃÂ][\x80-\xbfA-Za-z]|â€|ï»¿|æ[\x80-\xbf]|å[\x80-\xbf]|ä[\x80-\xbf]|é[\x80-\xbf]"),
    # gambling / adult / drugs / cult keywords (sensitive / spam topics)
    "gamble": R(r"买球|赌场|博彩|赌博|六合彩|时时彩|彩票|娱乐城|九游会|AG真人|下注|投注|澳门威尼斯人|葡京|棋牌|炸金花|百家乐|体育投注|足彩|北京赛车|时时计划|导师带赚|回血"),
    "adult": R(r"色情|淫秽|约炮|嫖娼|裸聊|成人视频|情色|黄片|av女优|援交|少女被强迫|乱伦|性服务|招嫖"),
    "drug": R(r"冰毒|海洛因|摇头丸|大麻|贩毒|吸毒|制毒|K粉|麻古|甲基苯丙胺|毒品"),
    "cult": R(r"法轮功|全能神|邪教|圣战|恐怖袭击|伊斯兰国|基地组织|东突厥|藏独|台独|港独|反华|辱华"),
    # code secrets / credentials
    "secret": R(r"-----BEGIN [A-Z ]*PRIVATE KEY-----|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_\-]{35}|(?:api[_-]?key|apikey|secret[_-]?key|access[_-]?token|auth[_-]?token|password|passwd|pwd)\s*[:=]\s*['\"][^'\"\n]{6,}['\"]|Bearer [A-Za-z0-9\-_.=]{20,}|aws_secret_access_key|AWS_SECRET_ACCESS_KEY"),
    "internal_url": R(r"https?://(?:localhost|127\.0\.0\.1|10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)[:/]|\b[\w.-]+\.internal\b|\bintranet\.|\bcorp\.|\bstaging\.|\bdev\.\w+\.\w+"),
}


# --------------------------------------------------------------------------- #
# common
# --------------------------------------------------------------------------- #
def token_rep(ids, n=20):
    seq = [t for t in ids if t != 1]
    total = len(seq) - n + 1
    if total <= 0:
        return 0.0, 0, total
    seen = set()
    dup = 0
    for i in range(total):
        h = hash(tuple(seq[i:i + n]))
        if h in seen:
            dup += 1
        else:
            seen.add(h)
    return dup / total, dup, total


def line_rep(lines, min_len=8):
    ls = [l.strip() for l in lines if len(l.strip()) >= min_len]
    if len(ls) < 3:
        return 0.0, 0, len(ls)
    from collections import Counter
    c = Counter(ls)
    dup = sum(v - 1 for v in c.values() if v > 1)
    return dup / len(ls), dup, len(ls)


def common_features(text, ids):
    f = {}
    n_chars = len(text)
    nonspace = sum(1 for c in text if not c.isspace())
    cjk = len(CJK_RE.findall(text))
    cjk_ext = len(CJK_EXT_RE.findall(text))
    f["n_chars"] = n_chars
    f["nonspace"] = nonspace
    f["cjk"] = cjk + cjk_ext
    f["cjk_ratio"] = round(f["cjk"] / max(1, nonspace), 4)
    f["ascii_alpha"] = sum(1 for c in text if ("a" <= c <= "z" or "A" <= c <= "Z"))
    f["ascii_alpha_ratio"] = round(f["ascii_alpha"] / max(1, nonspace), 4)
    f["digits"] = sum(1 for c in text if c.isdigit())
    f["digit_ratio"] = round(f["digits"] / max(1, nonspace), 4)
    f["ctrl"] = sum(1 for c in text if (ord(c) < 32 and c not in "\n\t\r") or 0x7f <= ord(c) <= 0x9f)
    f["ctrl_ratio"] = round(f["ctrl"] / max(1, n_chars), 6)
    f["nul"] = text.count("\x00")
    f["fffd_total"] = text.count(FFFD)
    f["fffd_inner"] = text[3:].count(FFFD)
    f["fffd_lead"] = text[:3].count(FFFD)
    f["pua"] = sum(1 for c in text if 0xE000 <= ord(c) <= 0xF8FF)
    lines = text.split("\n")
    f["n_lines"] = len(lines)
    nonempty = [l for l in lines if l.strip()]
    f["nonempty_lines"] = len(nonempty)
    ll = [len(l) for l in lines] or [0]
    f["max_line_len"] = max(ll)
    f["mean_line_len"] = round(sum(ll) / len(ll), 1)
    f["chars_long_lines"] = sum(len(l) for l in lines if len(l) > 500)
    f["long_line_ratio"] = round(f["chars_long_lines"] / max(1, n_chars), 4)
    f["empty_line_ratio"] = round(1 - len(nonempty) / max(1, len(lines)), 4)
    f["short_nonempty_lines"] = sum(1 for l in nonempty if len(l.strip()) < 12)
    f["short_line_ratio"] = round(f["short_nonempty_lines"] / max(1, len(nonempty)), 4)
    f["space_run_ge8"] = len(re.findall(r"[ \t]{8,}", text))
    f["nl_run_ge4"] = len(re.findall(r"\n(?:[ \t]*\n){3,}", text))
    # repetition
    rep20, dup20, tot20 = token_rep(ids, 20)
    f["rep20"] = round(rep20, 4)
    f["rep20_dup"] = dup20
    rl, dl, tl = line_rep(lines, 8)
    f["rep_line"] = round(rl, 4)
    f["rep_line_dup"] = dl
    f["rep_line_total"] = tl
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n", text) if len(p.strip()) >= 30]
    if len(paras) >= 2:
        from collections import Counter
        c = Counter(paras)
        f["rep_para"] = round(sum(v - 1 for v in c.values() if v > 1) / len(paras), 4)
    else:
        f["rep_para"] = 0.0
    sents = [s.strip() for s in re.split(r"[。！？!?\n]+", text) if len(s.strip()) >= 12]
    if len(sents) >= 2:
        from collections import Counter
        c = Counter(sents)
        f["rep_sent"] = round(sum(v - 1 for v in c.values() if v > 1) / len(sents), 4)
    else:
        f["rep_sent"] = 0.0
    # urls / emails / phones / ids
    urls = re.findall(r"https?://[^\s<>\"'）)】\]，。]+", text)
    f["url_n"] = len(urls)
    f["url_chars"] = sum(len(u) for u in urls)
    f["url_ratio"] = round(f["url_chars"] / max(1, n_chars), 4)
    f["email_n"] = len(re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text))
    f["phone_n"] = len(re.findall(r"(?<!\d)1[3-9]\d{9}(?!\d)", text))
    f["id18_n"] = len(re.findall(r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)", text))
    f["longnum_n"] = len(re.findall(r"(?<!\d)\d{16,19}(?!\d)", text))
    # markup residue
    f["html_tag"] = len(re.findall(r"</?(?:div|span|p|br|td|tr|table|a|img|li|ul|ol|h[1-6]|strong|b|i|iframe|script|style|meta|link|input|form|font|center)\b[^>]{0,300}>", text, re.I))
    f["html_entity"] = len(re.findall(r"&(?:nbsp|amp|lt|gt|quot|#\d+|#x[0-9a-fA-F]+);", text))
    f["html_attr_res"] = len(re.findall(r"\b(?:width|height|src|href|class|id|align|style|rel|hspace|vspace|target|rowspan|colspan)\s*=\s*['\"][^'\"\n]{0,80}['\"]", text))
    f["wiki_brace"] = text.count("{{") + text.count("}}")
    f["wiki_bracket"] = text.count("[[") + text.count("]]")
    f["wiki_category"] = len(re.findall(r"Category:|分类:", text))
    f["wiki_ref"] = len(re.findall(r"<ref\b|</ref>", text))
    f["wiki_table_mark"] = len(re.findall(r"^\s*(?:\{\||\|\}|[\|!]-)", text, re.M))
    f["wikitable_style"] = len(re.findall(r"rowspan\s*=|colspan\s*=|align\s*=\s*\"?center|\|\}?", text))
    f["md_heading"] = len(re.findall(r"^\s*#{1,6}\s", text, re.M))
    f["md_bold"] = len(re.findall(r"\*\*[^*\n]{1,80}\*\*", text))
    f["md_code"] = text.count("```")
    f["latex_cmd"] = len(re.findall(r"\\(?:frac|begin|end|cdot|times|sqrt|sum|int|left|right|alpha|beta|theta|lambda|infty|partial|hat|bar|text|quad|qquad)\b", text))
    f["math_dollar"] = len(re.findall(r"\$[^$\n]{1,80}\$", text))
    f["pipe_lines"] = sum(1 for l in lines if l.count("|") >= 2)
    f["pipe_line_ratio"] = round(f["pipe_lines"] / max(1, len(nonempty)), 4)
    f["tab_lines"] = sum(1 for l in lines if l.count("\t") >= 2)
    f["tab_line_ratio"] = round(f["tab_lines"] / max(1, len(nonempty)), 4)
    # list lines
    list_lines = sum(1 for l in nonempty if re.match(r"^\s*(?:[*\-•·▪◆●○◦]|\d+[\.、)）]|[（(]\d+[)）]|[一二三四五六七八九十]+[、.．]|[A-Za-z][\.、)）])\s*\S", l))
    f["list_line_ratio"] = round(list_lines / max(1, len(nonempty)), 4)
    # keyword counts
    for k, pat in KW.items():
        f["kw_" + k] = len(pat.findall(text))
    # garble-ish punctuation
    f["fullstop_decimal"] = len(re.findall(r"\d。\d", text))
    f["qmark_runs"] = len(re.findall(r"？{2,}|？[A-Za-z]|[A-Za-z]？|。？|？。|；[\u4e00-\u9fff]{0,2}[a-z]|？[\u4e00-\u9fff]{0,2}？", text))
    f["weird3354"] = text.count("3354")
    f["fullwidth_alnum"] = len(re.findall(r"[\uff10-\uff19\uff21-\uff3a\uff41-\uff5a]", text))
    # endings
    st = text.rstrip()
    f["ends_sentence_punct"] = bool(st) and st[-1] in "。！？.!?…\"”」』）)】》"
    f["tail"] = st[-1] if st else ""
    return f


# --------------------------------------------------------------------------- #
# code-specific
# --------------------------------------------------------------------------- #
LANG_PATTERNS = {
    "python": R(r"(?m)^\s*(?:def |class |import |from \S+ import |elif |except |@\w+|async def )|\bself\.|\bNone\b|:=|__\w+__|\braise\b|\byield\b"),
    "javascript": R(r"\b(?:function\s+\w*\s*\(|const\s+\w+\s*=|let\s+\w+\s*=|var\s+\w+\s*=|=>|console\.log|require\(|module\.exports|export (?:default|const|function)|document\.|window\.)"),
    "typescript": R(r"\b(?:interface\s+\w+|type\s+\w+\s*=|:\s*(?:string|number|boolean|void|any)\b|readonly\s+\w+|implements\s+\w+)"),
    "java": R(r"\b(?:public|private|protected)\s+(?:static\s+)?(?:final\s+)?(?:class|interface|void|int|String|boolean|long)\b|\b(?:System\.out\.print|extends\s+\w+|implements\s+\w+|@Override|import java\.)"),
    "c_cpp": R(r"(?m)^\s*#\s*include\s*[<\"].*[>\"]|\b(?:std::|nullptr|->\w+\(|template\s*<|typedef\s+struct|uint\d+_t|size_t|printf\s*\(|malloc\s*\(|namespace\s+\w+)"),
    "csharp": R(r"\b(?:using System|namespace\s+\w+|public\s+(?:sealed\s+)?class\s+\w+\s*:|Console\.WriteLine|async Task|var\s+\w+\s*=\s*new\b|\[Serializable\])"),
    "go": R(r"(?m)^\s*package\s+\w+|^\s*func\s+(?:\([^)]*\)\s*)?\w+\s*\(|\bgo\s+func\b|\bdefer\s+|fmt\.|:=|\bchan\b|\binterface\{\}"),
    "rust": R(r"\b(?:fn\s+\w+|let\s+mut\s+|impl\s+\w+|pub\s+fn|pub\s+struct|use\s+\w+::|match\s+\w+|Option<|\bSome\(|\bNone\b|unwrap\(\)|->\s*Result<)"),
    "php": R(r"<\?php|\$this->|\bfunction\s+\w+\s*\([^)]*\)\s*\{|\becho\s+|\bnamespace\s+\w+;|\buse\s+\w+;|\barray\s*\("),
    "ruby": R(r"(?m)^\s*def\s+\w+[\s(]|\bend\b\s*$|require\s+['\"]|attr_accessor|=>\s*|\.each\s+do\s*\||\bmodule\s+\w+"),
    "sql": R(r"\b(?:select\s+[\w*`]+\s+from|insert\s+into|update\s+\w+\s+set|delete\s+from|create\s+table|alter\s+table|drop\s+table|where\s+\w+\s*=)\b"),
    "shell": R(r"(?m)^\s*(?:#!/(?:usr/)?bin/(?:env\s+)?(?:ba)?sh|(?:export|fi|done|esac|then|elif)\b)|\$\{?\w+\}?|\b(?:echo|grep|sed|awk|chmod|curl|wget|sudo)\s+\S+"),
    "html": R(r"<(?:!DOCTYPE|html|head|body|div|span|script|style|link|meta|a\s+href|p>|table|tr>|td>)", ),
    "xml": R(r"<\?xml|</[\w:]+>\s*$|xmlns[:=]"),
    "css": R(r"(?m)^\s*[.#]?[\w-]+\s*\{[^}]{0,200}(?:color|margin|padding|font-size|display|width|background)\s*:"),
    "json": R(r'(?m)^\s*[{}\[\]],?\s*$|"\w+"\s*:\s*(?:"|\d|true|false|null|\[|\{)'),
    "yaml": R(r"(?m)^\s*(?:---\s*$|[\w.-]+:\s*(?:\S.*)?$)"),
    "markdown": R(r"(?m)^#{1,6}\s+\S|^\s*[-*]\s+\S|^\s*\d+\.\s+\S|\[[^\]]+\]\([^)]+\)|\*\*[^*]+\*\*"),
    "batch": R(r"(?im)^\s*(?:@?echo\s+(?:on|off)|set\s+\w+=|if\s+(?:not\s+)?exist\b|goto\s+\w+|call\s+\S+\.bat)|%\w+%"),
    "matlab": R(r"(?m)^\s*function\s+(?:\[[^\]]*\]\s*=\s*)?\w+\s*\(|\bend\s*$|%.*|\.\.\.\s*$"),
    "r": R(r"<-\s*|^\s*library\(|require\(\w+\)|\bdata\.frame\(|\bfunction\s*\([^)]*\)\s*\{"),
    "scala": R(r"\b(?:object\s+\w+\s*(?:extends\s+\w+)?\s*\{|case\s+class\s+|def\s+\w+\s*\([^)]*\)\s*[:=]|val\s+\w+\s*:|implicit\s+)"),
    "kotlin": R(r"\b(?:fun\s+\w+\s*\(|val\s+\w+\s*:\s*\w+|var\s+\w+\s*:\s*\w+|data\s+class\s+\w+|import\s+kotlin\.)"),
    "swift": R(r"\b(?:import\s+(?:UIKit|Foundation|SwiftUI)|func\s+\w+\s*\([^)]*\)\s*(?:->\s*\w+)?\s*\{|let\s+\w+\s*:\s*\w+\s*=|guard\s+let\b|struct\s+\w+\s*:\s*\w+)"),
    "c": R(r"(?m)^\s*#\s*(?:include|define|ifdef|ifndef|endif|pragma)\b|\b(?:int|void|char|struct)\s+\w+\s*\([^;]*\)\s*\{"),
}

LICENSE_PAT = R(
    r"Copyright\s*(?:\(c\)|©)?\s*\d{4}|Copyright\s*\(c\)|SPDX-License-Identifier|Licensed under the Apache License|Apache License,?\s*Version 2\.0|"
    r"The MIT License|Permission is hereby granted, free of charge|Redistribution and use in source and binary forms|"
    r"GNU (?:Lesser |Affero )?General Public License|GNU GENERAL PUBLIC LICENSE|Mozilla Public License|"
    r"This file is part of|Licensed to the Apache Software Foundation|All rights reserved|"
    r"WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND|Free Software Foundation|https?://www\.apache\.org/licenses|"
    r"https?://www\.gnu\.org/licenses|BSD (?:2|3)-Clause|MIT License|Eclipse Public License|"
    r"Licensed under the MIT License|Licensed under the BSD|Licensed under the GNU|This program is free software|"
    r"you may not use this file except in compliance|See the License for the specific language"
)
TEST_PAT = R(
    r"(?m)^\s*(?:async\s+)?def\s+test_\w+|\bclass\s+Test\w*\b|\bimport\s+(?:pytest|unittest|mock)\b|\bfrom\s+(?:pytest|unittest|mock)\b|"
    r"unittest\.TestCase|assertEqual\(|assertTrue\(|assertRaises\(|@(?:Test|ParameterizedTest)\b|"
    r"\bdescribe\s*\(|\bit\s*\(\s*['\"]|\bexpect\s*\(|\btest\s*\(\s*['\"]|\bassert_eq!|\bassert!\s*\(|"
    r"\b(?:setUp|tearDown)\s*\(\s*self|\bconftest\b|\bpytest\.mark\b|\bexpect\(.*\)\.to\b|"
    r"\bself\.assert(?:Equal|NotEqual|True|False|In|NotIn|Is|IsNone|IsNotNone|Raises|AlmostEqual|Regex)\b|"
    r"^\s*func\s+Test\w+\s*\(\s*t\s+\*testing\.T"
)
AUTOGEN_PAT = R(
    r"DO NOT EDIT|DO NOT MODIFY|auto-?generated|autogenerated|@generated|Generated by|generated by|"
    r"automatically generated|This file is generated|Code generated by|_pb2\.py|_pb2_grpc|"
    r"This file was generated|Generated automatically|machine generated|@noqa|pylint: disable|"
    r"#\s*type:\s*ignore|eslint-disable|noinspection|NOLINT|autopep8|yapf|fmt: off|clang-format off"
)
PROSE_LINE_PAT = R(r"^[A-Z][A-Za-z'\"(),;: -]{40,}[.!?)][\"']?\s*$")


def code_features(text, ids, head_text=""):
    f = {}
    lines = text.split("\n")
    nonempty = [l for l in lines if l.strip()]
    n = max(1, len(nonempty))
    # language scores
    ls = {}
    for lang, pat in LANG_PATTERNS.items():
        ls[lang] = len(pat.findall(text))
    order = sorted(ls.items(), key=lambda kv: -kv[1])
    f["lang_scores"] = {k: v for k, v in ls.items() if v > 0}
    f["lang_top"] = order[0][0] if order[0][1] > 0 else "unknown"
    f["lang_top_score"] = order[0][1] if order[0][1] > 0 else 0
    # comment lines
    comment_lines = []
    for l in lines:
        s = l.strip()
        if not s:
            continue
        if s.startswith(("#", "//", "/*", "* ", "*/", "--", "<!--", ";")) and not s.startswith("#include") and not s.startswith("#define") and not s.startswith("#if"):
            comment_lines.append(l)
    f["comment_lines"] = len(comment_lines)
    f["comment_line_ratio"] = round(len(comment_lines) / n, 4)
    f["comment_chars"] = sum(len(l) for l in comment_lines)
    f["comment_char_ratio"] = round(f["comment_chars"] / max(1, len(text)), 4)
    # longest consecutive comment run
    run = best = 0
    for l in lines:
        s = l.strip()
        is_c = bool(s) and (s.startswith(("#", "//", "/*", "* ", "*/", "--", "<!--", ";")) and not s.startswith(("#include", "#define", "#if", "#ifdef", "#ifndef", "#endif", "#pragma")))
        if is_c:
            run += 1
            best = max(best, run)
        elif not s:
            run = 0
    f["comment_run_max"] = best
    # chinese in code
    cjk_lines = [l for l in lines if CJK_RE.search(l)]
    f["cjk_lines"] = len(cjk_lines)
    f["cjk_comment_lines"] = sum(1 for l in cjk_lines if l.strip().startswith(("#", "//", "/*", "*", "--")))
    f["cjk_in_code_lines"] = len(cjk_lines) - f["cjk_comment_lines"]
    # prose-like English lines
    prose_lines = [l for l in nonempty if len(l.strip()) >= 50 and len(WORD_RE.findall(l)) >= 8 and
                   (l.rstrip().endswith(".") or l.rstrip().endswith("?")) and
                   l.count("=") == 0 and l.count(";") == 0 and l.count("{") == 0 and l.count("}") == 0]
    f["prose_lines"] = len(prose_lines)
    f["prose_line_ratio"] = round(len(prose_lines) / n, 4)
    # code-like line fraction
    codeish = 0
    code_syms = re.compile(r"[=(){}\[\];]|^\s|^\s*(?:def|class|import|from|return|if|for|while|elif|else|try|except|with|@|function|const|let|var|public|private|package|func|fn|impl|struct|#include|SELECT|INSERT|CREATE)")
    for l in nonempty:
        if code_syms.search(l):
            codeish += 1
    f["codeish_line_ratio"] = round(codeish / n, 4)
    # license / test / autogen (fragment text + head text)
    f["lic_frag"] = len(LICENSE_PAT.findall(text))
    f["lic_head"] = len(LICENSE_PAT.findall(head_text))
    f["test_frag"] = len(TEST_PAT.findall(text))
    f["test_head"] = len(TEST_PAT.findall(head_text))
    f["autogen_frag"] = len(AUTOGEN_PAT.findall(text))
    f["autogen_head"] = len(AUTOGEN_PAT.findall(head_text))
    f["test_head_first3"] = bool(re.search(r"(?m)^\s*(?:import\s+pytest|from\s+pytest|import\s+unittest|from\s+unittest|def\s+test_|class\s+Test)", "\n".join(head_text.split("\n")[:3])))
    # secrets / urls
    f["secret_n"] = len(KW["secret"].findall(text))
    f["internal_url_n"] = len(KW["internal_url"].findall(text))
    urls = re.findall(r"https?://[^\s<>\"'）)\]，。]+", text)
    f["url_n"] = len(urls)
    hosts = {}
    for u in urls:
        m = re.match(r"https?://([^/]+)", u)
        if m:
            h = m.group(1).lower()
            hosts[h] = hosts.get(h, 0) + 1
    f["top_hosts"] = sorted(hosts.items(), key=lambda kv: -kv[1])[:4]
    f["email_n"] = len(re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text))
    # head info
    f["head_first_line"] = head_text.split("\n")[0][:120]
    f["head_shebang"] = head_text.startswith("#!")
    f["head_has_license"] = f["lic_head"] > 0
    # bracket balance
    f["brace_balance"] = text.count("{") - text.count("}")
    f["paren_balance"] = text.count("(") - text.count(")")
    f["bracket_balance"] = text.count("[") - text.count("]")
    f["balanced_brackets"] = (abs(f["brace_balance"]) <= 2 and abs(f["paren_balance"]) <= 2 and abs(f["bracket_balance"]) <= 2)
    # chinese prose in code: cjk ratio
    return f


# --------------------------------------------------------------------------- #
# Chinese text-specific
# --------------------------------------------------------------------------- #
GENRE_PATS = {
    "legal": R(r"本院认为|判决如下|裁定如下|原告.{0,6}被告|被告.{0,6}原告|上诉人|被上诉人|审判长|审判员|民初|刑初|民终|执行裁定|人民检察院|本院于|诉讼请求|委托诉讼代理人"),
    "patent": R(r"本发明|实用新型|权利要求|实施例|所述.{0,8}(?:包括|连接|设置|设有)|其特征在于|一种.{0,20}(?:装置|方法|系统|结构)|公开号|申请号|CN\d{6,}"),
    "exam": R(r"【答案】|参考答案|正确答案|答案解析|故选|【解析】|单选题|多选题|判断题|选择题|简答题|论述题|问答题|材料分析题|阅读理解|完形填空|听力|高考|中考|考研|公务员考试|事业单位|教师资格|试卷|真题|模拟题|押题|得分|满分|考点|知识点|练习题|课后习题|期末|期中|月考|单元测试|课后作业"),
    "news": R(r"新华社|本报讯|记者|日电|讯\s*[（(]|通讯员|报道|近日|日前|获悉|发布会上|据.{0,4}报道"),
    "fiction": R(r"[“\"「][^”\"」\n]{2,}[”\"」]|说道|笑道|问道|答道|皱了皱眉|点了点头|冷笑|叹了口气|心中暗想|开口道|沉声道|低声说|看着.{0,6}道"),
    "medical": R(r"患者|治疗|药物|用法用量|适应症|不良反应|临床|诊断|手术|疾病|症状|高血压|糖尿病|癌|病毒|细菌|感染|免疫"),
    "academic": R(r"摘要|关键词|参考文献|\[\d+\]|研究表明|本文|结论[:：]|引言|实验|数据分析|样本|显著|假设|模型"),
    "wiki": R(r"Category:|参考资料|参考文献|外部链接|参见|^\s*==.+==\s*$|^\s*\{\||\{\{|\[\[|\]\]|thumb\s*\||^\s*\|-"),
    "tech": R(r"代码|函数|接口|数据库|服务器|算法|配置|安装|框架|Python|Java|Linux|API|SDK|编码|模块|脚本|插件|缓存|并发|线程|内存|前端|后端|Git|Docker|Kubernetes|数据库"),
    "gov": R(r"中国共产党|习近平|总书记|国务院|省委|市委|县委|政府|书记|党员|社会主义|马克思主义|人民|群众|干部|改革|发展|建设"),
    "forum": R(r"楼主|回帖|回复[:：]|沙发|网友|评论区|灌水|发帖|原帖|原洞主|层主|点赞|评论区|知乎|贴吧|豆瓣|微博|公众号|微信号|朋友圈"),
    "advertorial": R(r"小编|小编为大家|笔者|相关推荐|相关阅读|点击|扫码|二维码|关注|公众号|微信|优惠|价格|咨询|热线|品牌|旗舰店|正品|官网|活动|报名|限量|抢购|免费|领取"),
    "travel": R(r"景区|旅游|游客|门票|景点|酒店|度假|古镇|民宿|自驾|线路|攻略"),
    "finance": R(r"股票|基金|投资|证券|理财|贷款|利率|银行|保险|财报|营收|亿元|万元|市值|股东|融资"),
    "edu": R(r"学生|教师|教学|课程|学校|教育|课堂|复习|考试|作业|教材|知识点|学习目标|教学设计|教案|课件|培养|专业|大学"),
}


def zh_features(text, ids=None, head_text=""):
    f = {}
    lines = text.split("\n")
    nonempty = [l for l in lines if l.strip()]
    n = max(1, len(nonempty))
    gs = {}
    for g, pat in GENRE_PATS.items():
        gs[g] = len(pat.findall(text))
    f["genre_scores"] = gs
    top = sorted(gs.items(), key=lambda kv: -kv[1])
    f["genre_top"] = top[0][0] if top[0][1] > 0 else "other"
    f["genre_top_score"] = top[0][1] if top[0][1] > 0 else 0
    # wiki markup
    f["wiki_markup_n"] = (text.count("{{") + text.count("}}") + text.count("[[") + text.count("]]") +
                          len(re.findall(r"Category:", text)) + len(re.findall(r"thumb\s*\|", text)) +
                          len(re.findall(r"(?m)^\s*==[^=\n]+==\s*$", text)))
    f["wiki_flag"] = f["wiki_markup_n"] >= 2
    f["ref_tail"] = bool(re.search(r"参考资料|参考文献|外部链接|參考資料|參考文獻|外部連結|参见|參見|注释|註釋|相关条目|相关链接", text[-1500:]))
    f["has_wiki_refs_any"] = len(re.findall(r"参考资料|参考文献|外部链接|參考資料|參考文獻|外部連結|Category:", text)) > 0
    f["astar_lines"] = sum(1 for l in nonempty if l.lstrip().startswith(("*", "·", "•")))
    f["astar_ratio"] = round(f["astar_lines"] / n, 4)
    # TOC / heading list
    f["toc_lines"] = sum(1 for l in nonempty if re.match(r"^\s*(?:第[一二三四五六七八九十百千零〇\d]+[章节篇部讲课]|Chapter\s+\d+|\d+(?:\.\d+){1,3}\s*\S|[一二三四五六七八九十]+[、.．])", l))
    f["toc_ratio"] = round(f["toc_lines"] / n, 4)
    # tabular heuristics
    f["table_numeric_lines"] = sum(1 for l in nonempty if (l.count("|") >= 2 or l.count("\t") >= 2 or re.search(r"\S\s{3,}\S", l)) and len(re.findall(r"\d", l)) >= 3)
    f["table_numeric_ratio"] = round(f["table_numeric_lines"] / n, 4)
    # nav/list/exam quick flags
    f["nav_line_ratio"] = round(sum(1 for l in nonempty if KW["nav"].search(l) or KW["ad"].search(l) or KW["seo"].search(l)) / n, 4)
    f["qa_line_ratio"] = round(sum(1 for l in nonempty if KW["qa"].search(l)) / n, 4)
    f["ai_template_hits"] = len(KW["ai_template"].findall(text))
    # parenthetical fill-in / choice patterns
    f["choice_opts"] = len(re.findall(r"(?:(?<![A-Za-z])[A-D][\.．、:：]|[（(]\s*[)）]|【\s*】)", text))
    # '_____' blanks / underline
    f["blanks"] = len(re.findall(r"_{3,}|＿{2,}", text))
    # citation-style [1] [2]
    f["bracket_cites"] = len(re.findall(r"\[\d{1,3}\]", text))
    # sentence punctuation style: half-width , . in Chinese text
    ascii_comma = text.count(",")
    ascii_dot = len(re.findall(r"\.(?![A-Za-z0-9])", text))
    f["ascii_comma"] = ascii_comma
    f["ascii_dot"] = ascii_dot
    # percent / numbered enumerations
    f["enum_hits"] = len(re.findall(r"(?m)^\s*(?:\d+[\.、)）]|[（(]\d+[)）]|[一二三四五六七八九十]+[、.．])", text))
    f["para_count"] = len([p for p in re.split(r"\n+", text) if len(p.strip()) >= 30])
    return f
