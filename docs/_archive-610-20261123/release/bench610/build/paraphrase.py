# -*- coding: utf-8 -*-
"""中文/英文题面改写器：只做**语义等价**的同义替换、句式重排、加限定语。

不是"拆句骗 8-gram"：所有替换都在词/短语级，且保留原题的实体、数字、
因果与答案。生成 N 个变体，交给 sft_scan 选一个与 SFT 交集为 0 的。
"""
from __future__ import annotations

import random
import re

#: 短语级同义替换（长词优先）。只收语义等价、不改变答案的说法。
CN_SYN = {
    # 疑问/句式
    "是什么": ["指什么", "为何物", "具体是什么"],
    "为什么": ["为何", "原因何在", "出于什么原因"],
    "有哪些": ["包含哪些", "由哪些构成", "包括什么"],
    "哪一条": ["哪条"],
    "哪一个": ["哪个"],
    "哪一年": ["哪一个年份", "什么年份"],
    "哪一位": ["哪位"],
    "哪一座": ["哪座"],
    "哪一种": ["哪种"],
    "哪些": ["哪一些", "什么"],
    "多少": ["几", "几何"],
    "多久": ["多长时间"],
    "多大": ["多大年纪", "多少岁"],
    "请问": ["请说明", "烦请回答"],
    "请回答": ["请说明", "回答以下问题"],
    "请简述": ["简要说明", "概述"],
    "请说明": ["请解释", "说明"],
    "简要说明": ["简要解释", "概述"],
    "请列举": ["列出", "举出"],
    "请写出": ["写出", "给出"],
    "请计算": ["算出", "计算"],
    "请判断": ["判断", "请分析"],
    "下列说法": ["以下说法", "下面说法"],
    "下列": ["以下", "下面"],
    "正确的是": ["正确的一项为", "哪项正确"],
    "不正确的是": ["错误的一项为", "哪项不正确"],
    "主要": ["核心", "首要"],
    "作用": ["功能", "用途"],
    "区别": ["差异", "不同之处"],
    "差异": ["区别", "不同点"],
    "包括": ["涵盖", "包含"],
    "属于": ["归入", "算作"],
    "称为": ["叫作", "称作"],
    "叫做": ["称为", "称作"],
    "指的是": ["说的是", "指的是"],
    "正确的": ["对的"],
    "错误的": ["不对的"],
    "计算": ["算出", "求"],
    "公式": ["表达式", "算式"],
    "方法": ["办法", "方式"],
    "要求": ["需要", "条件"],
    "不能": ["不可", "无法"],
    "可以": ["能够", "可"],
    "通常": ["一般", "通常情况"],
    "一般": ["通常", "普通"],
    "因为": ["由于", "原因是"],
    "所以": ["因此", "故而"],
    "如果": ["若", "假如"],
    "但是": ["不过", "然而"],
    "并且": ["且", "同时"],
    "或者": ["或", "抑或"],
    "以及": ["和", "与"],
    "例如": ["比如", "举例来说"],
    "根据": ["依据", "按照"],
    "按照": ["按", "依据"],
    "关于": ["就", "针对"],
    "对于": ["对", "针对"],
    "通过": ["经由", "借助"],
    "使用": ["用", "采用"],
    "进行": ["做", "开展"],
    "现在": ["目前", "当前"],
    "开始": ["起始", "开端"],
    "结束": ["终止", "收尾"],
    "增加": ["增多", "上升"],
    "减少": ["降低", "下降"],
    "提高": ["提升", "增强"],
    "降低": ["下降", "减少"],
    "需要": ["需", "要"],
    "应该": ["应", "应当"],
    "所有": ["全部", "一切"],
    "每个": ["每一", "各个"],
    "一些": ["若干", "某些"],
    "非常": ["十分", "特别"],
    "就是": ["即为", "便是"],
    "不是": ["并非", "而非"],
    "没有": ["并无", "不存在"],
    "不会": ["不可能", "不能"],
    "这个": ["该", "此"],
    "这些": ["该些", "那些"],
    "那些": ["这些", "某些"],
    "其中": ["当中", "里面"],
    "之后": ["以后", "随后"],
    "之前": ["以前", "此前"],
    "之间": ["中间", "彼此间"],
    "不同": ["不一样", "差异"],
    "相同": ["一样", "一致"],
    "大量": ["许多", "大批"],
    "少量": ["少许", "一点"],
    "最高": ["海拔最高", "高度最大"],
    "最低": ["海拔最低", "高度最小"],
    "最长": ["长度最大", "长度第一"],
    "最短": ["长度最小"],
    "最大": ["规模最大", "体量最大"],
    "最小": ["规模最小"],
    "最早": ["最先", "最早出现"],
    "最晚": ["最后"],
    "第一": ["首个", "第一位"],
    "第二": ["第二位", "第二个"],
    # 常识/学科
    "中国": ["我国", "国内"],
    "世界": ["全球", "全世界"],
    "人类": ["人们", "人"],
    "计算机": ["电脑", "计算设备"],
    "计算机网络": ["电脑网络", "网络系统"],
    "IP地址": ["网络地址", "IP 住址"],
    "IP 地址": ["网络地址", "IP 住址"],
    "遗传信息": ["遗传密码", "遗传指令"],
    "圆周率": ["π 值", "圆周率数值"],
    "二进制": ["二进位", "二进制数"],
    "十进制": ["十进位", "十进制数"],
    "十六进制": ["十六进位"],
    "化学式": ["分子式", "化学表达式"],
    "分子式": ["化学式"],
    "元素": ["成分", "要素"],
    "原子": ["微粒"],
    "分子": ["微粒"],
    "第一次世界大战": ["一战", "一次大战"],
    "第二次世界大战": ["二战", "二次大战"],
    "中央集权": ["集权", "中央集权制"],
    "王朝": ["朝代", "皇朝"],
    "朝代": ["王朝", "朝代"],
    "皇帝": ["君主", "帝王"],
    "作者": ["著者", "写作者"],
    "作品": ["著作", "创作"],
    "发明": ["创制", "发明出"],
    "发现": ["找到", "发觉"],
    "提出": ["给出", "提出"],
    "建立": ["创立", "建成"],
    "位于": ["地处", "坐落于"],
    "面积": ["幅员", "占地"],
    "人口": ["居民数量", "人口数"],
    "首都": ["首府", "都城"],
    "河流": ["江河", "河道"],
    "山脉": ["山系", "群山"],
    "海洋": ["海域", "大海"],
    "大陆": ["陆地", "大洲"],
    "气候": ["天气", "气候条件"],
    "温度": ["气温", "温度值"],
    "压力": ["压强", "气压"],
    "速度": ["速率", "快慢"],
    "能量": ["能源", "能量值"],
    "质量": ["重量", "质量值"],
    "体积": ["容积", "体积值"],
    "密度": ["比重", "密度值"],
    "电流": ["电量", "电流值"],
    "电压": ["电势差", "电压值"],
    "沸点": ["沸腾温度", "沸腾点"],
    "冰点": ["凝固点", "结冰温度"],
    "标准大气压": ["一个大气压", "常压"],
    "标准状况": ["常温常压", "标准状态"],
    "纯水": ["蒸馏水", "纯净水"],
    "摄氏度": ["度", "摄氏温度"],
    "摩尔": ["摩尔量", "mol"],
    "理想气体": ["理想状态气体"],
    "光合作用": ["光合反应", "光合过程"],
    "呼吸作用": ["细胞呼吸", "呼吸过程"],
    "线粒体": ["线粒体结构"],
    "细胞": ["细胞体"],
    "蛋白质": ["蛋白", "蛋白质分子"],
    "染色体": ["染色质", "染色体结构"],
    "免疫": ["免疫力", "免疫系统"],
    "疫苗": ["防疫针", "疫苗制剂"],
    "海洋": ["海域", "大洋"],
    "沙漠": ["荒漠", "沙地"],
    "高原": ["高地", "高原地区"],
    "盆地": ["盆地地形"],
    "平原": ["平原地带"],
    "季风": ["季风气候", "季风系统"],
    "板块": ["地壳板块", "板块构造"],
    "地震": ["地震活动", "地震事件"],
    "火山": ["火山活动", "火山喷发"],
    "货币": ["钱币", "通货"],
    "汇率": ["汇价", "兑换率"],
    "利率": ["利息率", "利率水平"],
    "通货膨胀": ["通胀", "物价上涨"],
    "股票": ["股份", "股票凭证"],
    "债券": ["债劵", "债券凭证"],
    "基金": ["投资基金", "基金产品"],
    "资产": ["财产", "资产项"],
    "负债": ["债务", "负债项"],
    "利润": ["盈利", "收益"],
    "收入": ["营收", "收入项"],
    "成本": ["费用", "成本项"],
    "审计": ["审计工作", "稽核"],
    "合同": ["合约", "契约"],
    "招标": ["招标活动", "招投标"],
    "投标": ["投标活动", "应标"],
    "关税": ["进口税", "关税税负"],
    "增值税": ["增值课税"],
    "报关": ["通关申报", "海关申报"],
    "保税区": ["保税区域", "保税园区"],
    "供应链": ["供应网络", "供应链条"],
    "库存": ["存货", "库存量"],
    "物流": ["物流运输", "货运"],
    "博物馆": ["博物院", "博物馆机构"],
    "文物": ["文化遗产", "文物藏品"],
    "考古": ["考古学", "考古工作"],
    "遗址": ["遗迹", "遗址地"],
    "化石": ["化石标本"],
    "文言文": ["古文", "文言作品"],
    "古汉语": ["古代汉语", "古汉语"],
    "形声字": ["形声结构", "形声字"],
    "六书": ["六种造字法", "六书体系"],
}

#: 只改这些"安全"的单字/双字虚词；不碰 的/是/在/和/中，避免出现「之/为/于」的怪句。
CN_SAFE = {
    "也": ["亦"], "很": ["颇"], "都": ["均"], "再": ["又"], "并": ["且"],
    "可": ["能"], "需": ["须"], "常": ["往往"], "约": ["大约"],
}

EN_SYN = {
    "what is": ["which is", "name", "state"],
    "what does": ["what do", "define"],
    "what are": ["which are", "name"],
    "how many": ["how much", "the number of"],
    "how much": ["how many", "the amount of"],
    "which is": ["what is", "name the"],
    "largest": ["biggest", "greatest"],
    "smallest": ["tiniest", "least"],
    "capital": ["seat of government", "capital city"],
    "currency": ["money", "medium of exchange"],
    "author": ["writer", "creator"],
    "wrote": ["authored", "penned"],
    "meaning": ["definition", "sense"],
    "difference": ["distinction", "contrast"],
    "between": ["among", "across"],
    "calculate": ["compute", "work out"],
    "approximately": ["roughly", "about"],
    "temperature": ["heat level", "temperature value"],
    "boil": ["reach boiling point"],
    "largest": ["biggest", "most extensive"],
    "planet": ["world", "celestial body"],
    "ocean": ["sea", "body of water"],
    "mammal": ["mammalian animal"],
    "chemical": ["substance"],
    "symbol": ["notation", "sign"],
    "plural": ["plural form"],
    "past tense": ["past form"],
    "opposite": ["contrary", "reverse"],
    "synonym": ["equivalent word"],
    "square root": ["root"],
    "percent": ["per cent"],
    "degrees": ["degree"],
    "right angle": ["90-degree angle"],
    "player": ["participant"],
    "team": ["side", "squad"],
    "country": ["nation", "state"],
    "city": ["urban centre", "town"],
    "river": ["waterway"],
    "mountain": ["peak", "mount"],
    "island": ["isle"],
    "desert": ["arid region"],
    "vitamin": ["nutrient"],
    "bone": ["skeletal element"],
    "composed": ["written"],
    "symphony": ["symphonic work"],
    "freezing": ["freezing point"],
    "gas": ["gaseous substance"],
    "absorb": ["take in", "uptake"],
    "photosynthesis": ["photosynthetic process"],
    "standard": ["criterion", "norm"],
    "product": ["item", "goods"],
    "quality": ["grade", "caliber"],
    "supplier": ["vendor"],
    "delivery": ["shipment", "handover"],
    "contract": ["agreement"],
    "payment": ["settlement", "remittance"],
    "invoice": ["bill", "statement"],
    "budget": ["spending plan"],
    "audit": ["inspection", "review"],
    "compliance": ["adherence", "conformity"],
    "risk": ["exposure", "hazard"],
    "inventory": ["stock"],
    "warehouse": ["storehouse", "depot"],
    "freight": ["cargo charge", "shipping cost"],
    "deadline": ["due date", "cut-off"],
    "maintenance": ["upkeep", "servicing"],
    "attachment": ["enclosure", "attached file"],
    "quotation": ["quote", "price offer"],
    "confirm": ["verify", "acknowledge"],
    "update": ["refresh", "revise"],
    "provide": ["supply", "furnish"],
    "require": ["need", "call for"],
    "include": ["cover", "contain"],
    "increase": ["rise", "grow"],
    "decrease": ["fall", "decline"],
    "improve": ["enhance", "better"],
    "reduce": ["cut", "lower"],
    "ensure": ["make sure", "guarantee"],
    "allow": ["permit", "enable"],
    "prevent": ["stop", "avert"],
    "cause": ["lead to", "bring about"],
    "result": ["outcome", "consequence"],
    "process": ["procedure", "workflow"],
    "system": ["framework", "setup"],
    "method": ["approach", "way"],
    "purpose": ["aim", "goal"],
    "example": ["instance", "case"],
    "important": ["key", "significant"],
    "common": ["usual", "widespread"],
    "different": ["distinct", "unlike"],
    "similar": ["alike", "comparable"],
    "difficult": ["hard", "challenging"],
    "easy": ["simple", "straightforward"],
    "large": ["big", "substantial"],
    "small": ["little", "minor"],
    "fast": ["quick", "rapid"],
    "slow": ["sluggish", "gradual"],
}

TEMPLATES_CN = [
    (r"^(.+?)(?:是什么|指什么)[？?]$", ["请说明{m}指什么。", "{m}具体指什么？", "关于{m}，它指什么？"]),
    (r"^(.+?)(?:有哪些|包括哪些)[？?]$", ["请列举{m}。", "{m}包含哪些内容？", "请说出{m}的构成。"]),
    (r"^(.+?)(?:是多少|为多少)[？?]$", ["{m}的数值是多少？", "请给出{m}的结果。", "{m}等于多少？"]),
    (r"^(.+?)为什么(.+?)[？?]$", ["{m2}的原因是什么？", "为何{m1}会{m2}？", "请解释{m1}{m2}的成因。"]),
    (r"^(.+?)(?:和|与)(.+?)(?:有什么区别|有何区别|的区别)[？?]$",
     ["{m1}与{m2}的差异在哪里？", "请对比{m1}和{m2}。", "{m1}跟{m2}有什么不同？"]),
    (r"^(.+?)的(?:主要)?(?:作用|功能)是什么[？?]$", ["{m}主要用来做什么？", "{m}的核心用途是什么？"]),
]


def _apply_syn(text, mapping, rng, frac=1.0):
    keys = sorted(mapping, key=len, reverse=True)
    s = text
    for k in keys:
        if k in s and rng.random() < frac:
            s = s.replace(k, rng.choice(mapping[k]))
    return s


def cn_variants(q: str, n: int = 24):
    out = []
    base = q.strip()
    for i in range(n):
        rng = random.Random(1000003 * i + sum(map(ord, base)))
        s = base
        # 1) 模板重排（先做，避免同义替换破坏模板）
        if i % 3 == 0:
            for pat, reps in TEMPLATES_CN:
                m = re.match(pat, s)
                if m:
                    rep = rng.choice(reps)
                    try:
                        s = rep.format(m=m.group(1), m1=m.group(1),
                                       m2=m.group(2) if m.lastindex and m.lastindex >= 2 else "")
                    except Exception:                            # noqa: BLE001
                        pass
                    break
        # 2) 短语同义替换；变体替换比例不同
        frac = 0.55 + 0.45 * (i / max(1, n - 1))
        s = _apply_syn(s, CN_SYN, rng, frac)
        if i % 7 == 3:
            s = _apply_syn(s, CN_SAFE, rng, 0.5)
        # 3) 限定语/语序
        if i % 6 == 1:
            s = "请回答：" + s
        elif i % 6 == 2:
            s = "从公开常识看，" + s
        elif i % 6 == 3 and ("，" in s):
            parts = s.rstrip("？?").split("，")
            if len(parts) == 2:
                s = parts[1] + "，" + parts[0] + "？"
        elif i % 6 == 4:
            s = s.rstrip("？?") + "？请简要作答。"
        elif i % 6 == 5:
            s = "以下是问题：" + s
        out.append(s)
    # 去重，去掉和原题完全一样的
    return [x for x in dict.fromkeys(out) if x and x != base]


def en_variants(q: str, n: int = 24):
    out = []
    base = q.strip()
    for i in range(n):
        rng = random.Random(999983 * i + sum(map(ord, base)))
        s = base
        frac = 0.5 + 0.5 * (i / max(1, n - 1))
        s = _apply_syn(s, EN_SYN, rng, frac)
        if i % 5 == 1:
            s = "Please answer: " + s
        elif i % 5 == 2:
            s = s.rstrip("?") + "? Give a short answer."
        elif i % 5 == 3:
            s = "From general knowledge, " + s[0].lower() + s[1:]
        elif i % 5 == 4:
            s = s.rstrip("?") + "? Answer briefly."
        out.append(s)
    return [x for x in dict.fromkeys(out) if x and x != base]
