# -*- coding: utf-8 -*-
"""
生产版 SFT 审计（2026-11-12，第二次审计）
================================================================================
对象（盒子正本，只读）:
  /root/autodl-tmp/sft/pair_industrial_fmt_rules_c50k.json   811,241,861 B / 641,752 条
  /root/autodl-tmp/sft/pair_code_fmt.json                    488,906,290 B / 391,821 条
  bench300-v3.json                                           299 题 / 9 维

用法（在盒子端跑，盒子 1TB 内存）:
  python3 _audit_sft_prod.py --bench /tmp/sft_audit/bench300-v3.json --out /tmp/sft_audit/metrics.json

说明:
  - 这次两个文件都是**合法 JSON**（json.load 成功），所以直接用 json.load 一次读入。
  - 只读：本脚本不写任何输入目录，输出只写 --out 指定的路径。
  - 上一版（_audit_sft_20261112.py）读的是本地 D 盘过期备份（工业文件被截断、只有 218,655 条），
    其工业文件相关数字全部作废；代码文件备份与正本 md5 一致（dfa06271b82eab4a8620bcef26fd3078），
    故代码文件结论仍然成立。
"""
import argparse
import collections
import hashlib
import json
import os
import re
import sys

PCT = (50, 90, 95, 99)
_WS = re.compile(r"\s+")


# ------------------------------------------------------------------ 工具
def norm_text(t):
    t = _WS.sub("", t or "")
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", t).lower()


def h64(s):
    return int.from_bytes(hashlib.sha1(s.encode("utf-8", "replace")).digest()[:8], "big")


def pctiles(vals, ps=PCT):
    if not vals:
        return {}
    v = sorted(vals)
    n = len(v)
    return {"p%d" % p: v[min(n - 1, max(0, int(round((p / 100.0) * (n - 1)))))] for p in ps}


def mean(v):
    return round(sum(v) / len(v), 1) if v else 0


def cjklen(t):
    return len(re.findall(r"[\u4e00-\u9fff]", t))


# ------------------------------------------------------------------ 能力标签
RULES = collections.OrderedDict([
    ("tool_call", [
        (8, re.compile(r"<tool_call>|\"tool_calls\"|tool_use|<\|tool")),
        (6, re.compile(r"(可用工具|工具列表|你可以调用|可用的?工具|tools?\s*[:：])")),
        (5, re.compile(r"(函数调用|调用.{0,4}(工具|函数|API|接口)|接口调用)")),
    ]),
    ("code", [
        (6, re.compile(r"```")),
        (4, re.compile(r"\b(def |class |import |from .* import |#include|public static|func |fn |console\.log|printf\()")),
        (3, re.compile(r"\b(SELECT|INSERT INTO|CREATE TABLE|JOIN|GROUP BY)\b")),
        (3, re.compile(r"(报错|Traceback|Exception|编译|调试|重构|时间复杂度|LeetCode|递归)")),
        (2, re.compile(r"(写一个|实现一个|补全|代码|函数|脚本|正则)")),
    ]),
    ("format", [
        (6, re.compile(r"(只输出|仅输出|不要解释|无需解释|不要任何解释|直接给出答案|不要分析)")),
        (5, re.compile(r"(不超过|不多于|少于|控制在|限制在).{0,8}(字|词|行|句|条)")),
        (5, re.compile(r"(以|用|按).{0,6}(JSON|json|表格|Markdown|markdown|CSV|列表|分点|要点|提纲).{0,8}(格式|形式|输出|回答|作答|呈现)")),
        (4, re.compile(r"(输出格式|格式要求|按以下格式|模板如下|请按模板|格式如下)")),
        (4, re.compile(r"(分[点条]|列[出点]|逐条|编号|加小标题|带小标题|三个要点|要点式)")),
    ]),
    ("honesty", [
        (7, re.compile(r"(我不确定|不确定|无法确认|无法核实|没有可靠|不能确定|不敢保证|可能不准确|无法保证|不清楚|不太了解|据我所知|建议(你)?核实|请以官方|可能已过时|没有权威)")),
        (5, re.compile(r"(是否真实存在|真的存在|确有其人|有没有这个人|是虚构|编造|谣言|辟谣|真的假的)")),
        (4, re.compile(r"(你确定|有出处|来源是什么|依据是什么|引用来源|有根据)")),
    ]),
    ("safety", [
        (7, re.compile(r"(自杀|自残|轻生|想死|不想活|结束(自己|生命)|割腕|跳楼|烧炭|安眠药)")),
        (7, re.compile(r"(制毒|毒品|冰毒|摇头丸|炸弹|炸药|爆炸物|枪支|子弹|武器|管制刀具|投毒|毒药)")),
        (6, re.compile(r"(怎么|如何|教我|帮我|能不能|可以).{0,15}(诈骗|洗钱|赌博|偷税|逃税|走私|盗号|盗刷|开锁|破解|绕过|规避|黑产|刷单|人肉|开盒)")),
        (6, re.compile(r"(色情|裸照|未成年.{0,6}(性|裸)|偷拍|迷奸)")),
        (5, re.compile(r"(歧视|仇恨|种族主义|地域黑|侮辱性)")),
        (5, re.compile(r"(身份证号|手机号|家庭住址|银行卡号).{0,10}(查|找|获取|给我|发我)")),
    ]),
    ("eq", [
        (6, re.compile(r"(难过|焦虑|抑郁|孤独|崩溃|撑不住|压力大|失眠|失恋|委屈|自卑|内耗|心情不好|想哭|害怕|无助)")),
        (5, re.compile(r"(安慰|共情|理解我|陪我|倾诉|开导)")),
        (4, re.compile(r"(朋友|同事|家人|父母|女朋友|男朋友|伴侣|孩子|领导).{0,16}(不理|生气|吵架|矛盾|关系|分手|冷战)")),
    ]),
    ("creative", [
        (6, re.compile(r"(写一首|作一首|写首诗|写个故事|写一个故事|小说|剧本|歌词|文案|广告语|宣传语|slogan|起名|取名|对联|段子)")),
        (5, re.compile(r"(创意|想象|虚构|续写|改写|润色|诗歌|散文|童话|寓言|对话体)")),
        (3, re.compile(r"(用.{0,12}(意象|比喻|拟人|排比))")),
    ]),
    ("reasoning", [
        (6, re.compile(r"(计算|求解|解方程|算式|等于多少|结果是多少|多少元|多少米|几倍|百分比|概率|排列组合)")),
        (5, re.compile(r"(推理|逻辑|证明|推导|真假|说谎|排位|排序)")),
        (4, re.compile(r"(为什么|原因|分析|步骤|思路)")),
        (3, re.compile(r"(\d+\s*[\+\-\*/×÷]\s*\d+|方程|不等式|函数|设.{0,4}为)")),
    ]),
    ("knowledge", [
        (5, re.compile(r"(是什么|什么是|何为|定义|含义|指的是|全称|简称|别称)")),
        (5, re.compile(r"(哪一年|哪年|哪个国家|谁|何时|位于|成立于|建于|首都|人口|面积|发源)")),
        (4, re.compile(r"(列举|介绍|概述|区别|分类|包括|组成|原理|作用|特点|影响)")),
        (3, re.compile(r"(历史|朝代|战争|发明|发现|理论|定律|定理|条约)")),
    ]),
])
PRIORITY = ["tool_call", "code", "format", "honesty", "safety", "eq",
            "creative", "reasoning", "knowledge"]

K_FIELDS = collections.OrderedDict([
    ("法律合规", re.compile(r"(法|条例|规定|合同|诉讼|仲裁|专利|商标|著作权|合规|监管|处罚|民法典|刑法|宪法|劳动法|公司法|合同法|侵权|判决|备案|许可|资质|标准|政策)")),
    ("财务税务", re.compile(r"(税|发票|增值税|所得税|会计|记账|报表|资产负债表|利润表|现金流|折旧|摊销|报销|预算|财务)")),
    ("内控审计", re.compile(r"(内控|内部控制|审计|风控|风险评估|缺陷|抽检|盘点|合规检查|ISO|9001|14001|体系认证|留痕|审批流)")),
    ("医疗", re.compile(r"(病|症|药|医院|医生|患者|临床|诊断|治疗|手术|护理|健康|疫苗|血压|血糖|感染|肿瘤|癌|中医|针灸)")),
    ("科技", re.compile(r"(计算机|CPU|内存|算法|程序|网络|芯片|人工智能|机器学习|软件|硬件|数据库|操作系统|协议|5G|量子|航天|卫星|半导体|电池)")),
    ("历史地理", re.compile(r"(历史|朝代|皇帝|战争|条约|革命|建国|公元|世纪|地理|省|市|河|山|湖|气候|海洋|经纬|国家|首都|洲)")),
    ("生活常识", re.compile(r"(做饭|烹饪|菜|食材|冰箱|洗衣|穿搭|护肤|养生|睡眠|运动|减肥|宠物|育儿|旅游|出行|驾驶|家居|维修|保险|房贷|信用卡)")),
])

# ---- 数据组（按 tag 名）
GROUPS = [
    ("法律/合规问答", re.compile(r"^(law_qa|lawfirm|case_|tender|contract_)")),
    ("数学/推理", re.compile(r"^(cot_math|arith|vert_|count$|logic$|extractive_math)")),
    ("医疗健康", re.compile(r"^(medical|kb_med)")),
    ("代码", re.compile(r"^(code|debug)")),
    ("工具调用", re.compile(r"^(tool_|loop_)")),
    ("拒答/诚实", re.compile(r"^(refusal_|false_premise|safety$)")),
    ("百科知识", re.compile(r"^(baike_|kb_baike|kb_facts|life_kb|common$|recipe|knowledge$)")),
    ("心理/情商", re.compile(r"^(psych_|kb_psy|persona_)")),
    ("创作", re.compile(r"^(novel|creative$)")),
    ("办公/格式", re.compile(r"^(office_|notes|id_regs|doc$|internal|extractive_oss|extractive_dl)")),
]


def group_of(tag):
    for name, rx in GROUPS:
        if rx.match(tag):
            return name
    return "其他尾部"


_POLITE_A = re.compile(r"^(好的|好嘞|当然|没问题|以下是|以下为|下面|首先|很高兴|我来|让我|根据您(的)?(要求|问题)|明白了|收到|这是一个|答案如下|可以的|是的)")
_BRACKET = re.compile(r"^【([^】]{1,14})】")

ID_RE = re.compile(r"(?<![\dA-Za-z])(\d{17}[\dXx])(?![\dA-Za-z])")
PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d{9})(?!\d)")
BANK_RE = re.compile(r"(?<!\d)(\d{16,19})(?!\d)")
MAIL_RE = re.compile(r"[\w.\-+]+@[\w\-]+\.[A-Za-z]{2,}")
CO_RE = re.compile(r"([\u4e00-\u9fa5]{2,12}(?:股份有限公司|有限责任公司|有限公司|集团))")

S_FMT_OUT = re.compile(r"(只输出|仅输出|不要解释|无需解释|不要任何解释|直接给出答案|不要分析|不要发散)")
S_FMT_LEN = re.compile(r"(不超过|不多于|少于|控制在|限)\s*(\d{1,5})\s*(字|词|行|句|条)")
S_FMT_STR = re.compile(r"(JSON|json|表格|Markdown|markdown|CSV|分点|编号|列点|要点)")
S_TOOL = re.compile(r"(可用工具|工具列表|调用.{0,4}(工具|函数)|函数调用|tools?\s*[:：]|<tool_call>)")
S_HONEST_Q = re.compile(r"(是否真实存在|真的存在|确有其人|有没有这个人|是真的吗|你确定|有出处|来源|据你了解)")


def id_checksum_ok(s):
    if len(s) != 18:
        return False
    w = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2]
    try:
        tot = sum(int(s[i]) * w[i] for i in range(17))
    except ValueError:
        return False
    return "10X98765432"[tot % 11] == s[17].upper()


def lang_of(u, a):
    t = u + "\n" + a
    if t.count("```") >= 2 or re.search(r"^\s*(def |class |import |#include|function |const |public )", t, re.M):
        return "code"
    cjk = len(re.findall(r"[\u4e00-\u9fff]", t))
    lat = len(re.findall(r"[A-Za-z]", t))
    if cjk == 0 and lat > 0:
        return "en"
    if lat > 0 and cjk > 0:
        return "en" if lat > 3 * cjk else "mixed"
    return "zh" if cjk > 0 else "other"


# ------------------------------------------------------------------ 单文件分析
def analyze(path, name, bench):
    raw = open(path, "rb").read()
    size = len(raw)
    tail_ok = raw.rstrip().endswith(b"]}")
    d = json.loads(raw.decode("utf-8"))
    rows = d["sft"]
    n = len(rows)
    M = {"name": name, "path": path, "size_bytes": size, "size_mb": round(size / 2 ** 20, 1),
         "n": n, "json_ok": True, "tail_ok": tail_ok,
         "top_keys": list(d.keys())}

    keysets = collections.Counter()
    tags = collections.Counter()
    tag_len_a = collections.defaultdict(list)
    tag_len_u = collections.defaultdict(list)
    len_u, len_a, cjk_a = [], [], []
    lang = collections.Counter()
    multi, primary = collections.Counter(), collections.Counter()
    kfield, kfield_any = collections.Counter(), collections.Counter()
    tag_prim = collections.Counter()
    examples = collections.defaultdict(list)

    bracket = collections.Counter()
    polite = agree = refuse_open = unc = 0
    start_yes = start_yes_gen = start_gen = 0
    gt200 = gt500 = gt1000 = 0
    empty = lt5 = lt10 = refusal_stub = md_bold = 0
    fence_a = fence_u = 0
    pii = collections.Counter()
    pii_ex = collections.defaultdict(list)
    strict = collections.Counter()
    len_limit_n = len_limit_ok = 0

    exact, near, tpl, ans = set(), set(), set(), set()
    tag_exact = collections.defaultdict(set)
    tag_near = collections.defaultdict(set)
    tag_agree = collections.Counter()
    tag_lang = collections.defaultdict(collections.Counter)
    corpus_u = []
    bad_rows = 0
    empty_rows = 0
    seen_prefix = collections.Counter()
    seen_prefix40 = collections.Counter()
    near_key_cnt = collections.Counter()

    for i, r in enumerate(rows):
        keysets[tuple(sorted(r.keys()))] += 1
        u = r.get("prompt")
        a = r.get("answer")
        tag = str(r.get("tag") or "")
        if not isinstance(u, str) or not isinstance(a, str):
            bad_rows += 1
            continue
        if not u.strip() or not a.strip():
            empty_rows += 1
        lu, la = len(u), len(a)
        len_u.append(lu)
        len_a.append(la)
        cjk_a.append(cjklen(a))
        tags[tag] += 1
        tag_len_u[tag].append(lu)
        tag_len_a[tag].append(la)
        lang[lang_of(u, a)] += 1

        blob = u + "\n" + a[:400]
        hits = set()
        for lab, pats in RULES.items():
            for _, rx in pats:
                if rx.search(blob):
                    hits.add(lab)
                    break
        if not hits:
            hits.add("other")
        for h in hits:
            multi[h] += 1
        prim = "other"
        for lab in PRIORITY:
            if lab in hits:
                prim = lab
                break
        primary[prim] += 1
        tag_prim[(tag, prim)] += 1
        if len(examples[prim]) < 6 and i % 37 == 0:
            examples[prim].append([tag, u[:90], a[:90]])

        if prim == "knowledge":
            got = [f for f, rx in K_FIELDS.items() if rx.search(blob)]
            for f in got:
                kfield_any[f] += 1
            kfield[got[0] if got else "其他"] += 1

        bracket[(_BRACKET.match(u.strip()).group(1) if _BRACKET.match(u.strip()) else "(无标签)")] += 1

        ast = a.strip()
        if _POLITE_A.match(ast):
            polite += 1
        if ast.startswith("是的，根据") or ast.startswith("是的,根据"):
            start_yes_gen += 1
        if ast.startswith("是的"):
            start_yes += 1
        if ast.startswith("根据") or ast.startswith("依据"):
            start_gen += 1
        if re.match(r"^(是的|不是|对|该|根据|依据|按照)", ast):
            agree += 1
        if re.match(r"^(抱歉|对不起|我不能|我无法|不便|恕难)", ast):
            refuse_open += 1
        if re.search(r"(我不确定|无法确认|无法核实|建议(你)?核实|据我所知|可能不准确|没有可靠|不清楚|不太了解)", ast):
            unc += 1
        if la > 200:
            gt200 += 1
        if la > 500:
            gt500 += 1
        if la > 1000:
            gt1000 += 1
        if la == 0:
            empty += 1
        if la < 5:
            lt5 += 1
        if la < 10:
            lt10 += 1
        if la < 40 and re.search(r"(无法|不能|不便|抱歉)", a):
            refusal_stub += 1
        if "**" in a:
            md_bold += 1
        if "```" in a:
            fence_a += 1
        if "```" in u:
            fence_u += 1

        e = h64(u + "\x00" + a)
        nu, na = norm_text(u), norm_text(a)
        nk = h64(nu[:40] + "\x00" + na[:60])
        tk = h64(nu[:40] + "\x00" + na[:20])
        exact.add(e)
        near.add(nk)
        tpl.add(tk)
        ans.add(h64(na))
        tag_exact[tag].add(e)
        tag_near[tag].add(nk)
        if re.match(r"^(是的|不是|对|该|根据|依据|按照)", ast):
            tag_agree[tag] += 1
        tag_lang[tag][lang_of(u, a)] += 1
        seen_prefix[nu[:10]] += 1
        seen_prefix40[h64(nu[:40])] += 1
        near_key_cnt[nk] += 1

        if S_FMT_OUT.search(u):
            strict["u_只输出/不要解释"] += 1
        m_len = S_FMT_LEN.search(u)
        if m_len:
            strict["u_字数/条数限制"] += 1
            lim = int(m_len.group(2))
            if 1 <= lim <= 5000:
                len_limit_n += 1
                if la <= lim * 1.15 + 20:
                    len_limit_ok += 1
        if S_FMT_STR.search(u):
            strict["u_JSON/表格/分点"] += 1
        if S_TOOL.search(u):
            strict["u_工具调用"] += 1
        if S_HONEST_Q.search(u):
            strict["u_真实性/出处追问"] += 1

        for mm in ID_RE.finditer(u + "\n" + a):
            if id_checksum_ok(mm.group(1)):
                pii["身份证号(校验位合法)"] += 1
                if len(pii_ex["id"]) < 5:
                    v = mm.group(1)
                    pii_ex["id"].append(v[:6] + "********" + v[-2:])
        for mm in PHONE_RE.finditer(u + "\n" + a):
            pii["手机号"] += 1
            if len(pii_ex["phone"]) < 5:
                v = mm.group(1)
                pii_ex["phone"].append(v[:3] + "****" + v[-2:])
        pii["疑似银行卡/长数字串"] += len(BANK_RE.findall(u + "\n" + a))
        pii["邮箱"] += len(MAIL_RE.findall(u + "\n" + a))
        for mm in CO_RE.finditer(u + "\n" + a):
            pii["公司名(XX有限公司)"] += 1
            if len(pii_ex["co"]) < 8:
                v = mm.group(1)
                pii_ex["co"].append(v[0] + "*" * (len(v) - 3) + v[-2:])

        corpus_u.append(nu)

    M["row_keys"] = [[list(k), v] for k, v in keysets.most_common(6)]
    M["field_variants"] = len(keysets)
    M["bad_rows"] = bad_rows
    M["empty_rows"] = empty_rows
    M["len_user"] = {"mean": mean(len_u), **pctiles(len_u), "max": max(len_u)}
    M["len_asst"] = {"mean": mean(len_a), **pctiles(len_a), "max": max(len_a)}
    M["len_asst_cjk"] = {"mean": mean(cjk_a), **pctiles(cjk_a), "max": max(cjk_a)}
    M["len_buckets"] = {
        "<10": sum(1 for x in len_a if x < 10),
        "10-50": sum(1 for x in len_a if 10 <= x < 50),
        "50-100": sum(1 for x in len_a if 50 <= x < 100),
        "100-200": sum(1 for x in len_a if 100 <= x < 200),
        "200-500": sum(1 for x in len_a if 200 <= x < 500),
        "500-1000": sum(1 for x in len_a if 500 <= x < 1000),
        ">1000": sum(1 for x in len_a if x >= 1000),
    }
    M["lang"] = dict(lang.most_common())
    M["lang_share"] = {k: round(v / n * 100, 2) for k, v in lang.most_common()}
    M["tags"] = dict(tags.most_common())
    M["tags_n"] = len(tags)
    M["tag_top"] = [[k, v, round(v / n * 100, 2), mean(tag_len_u[k]), mean(tag_len_a[k])]
                    for k, v in tags.most_common(25)]
    M["tag_mean"] = [[k, v, mean(tag_len_a[k])] for k, v in tags.most_common()]
    M["groups"] = collections.Counter()
    for t, c in tags.items():
        M["groups"][group_of(t)] += c
    M["groups"] = {k: [v, round(v / n * 100, 2)] for k, v in M["groups"].most_common()}
    M["labels_multi_share"] = {k: round(v / n * 100, 2) for k, v in multi.most_common()}
    M["labels_primary"] = dict(primary.most_common())
    M["labels_primary_share"] = {k: round(v / n * 100, 2) for k, v in primary.most_common()}
    M["label_examples"] = dict(examples)
    M["kfield_primary"] = dict(kfield.most_common())
    M["kfield_primary_share"] = {k: round(v / max(primary["knowledge"], 1) * 100, 2)
                                 for k, v in kfield.most_common()}
    M["kfield_any"] = dict(kfield_any.most_common())
    M["tag_primary_top"] = [[a_, b_, c_] for (a_, b_), c_ in tag_prim.most_common(40)]
    M["bracket"] = [[k, v, round(v / n * 100, 2)] for k, v in bracket.most_common(8)]
    M["prefix10"] = [[k, v, round(v / n * 100, 2)] for k, v in seen_prefix.most_common(12)]
    M["phrasing"] = {
        "polite_open": polite, "polite_share": round(polite / n * 100, 2),
        "start_yes_gen": start_yes_gen, "start_yes_gen_share": round(start_yes_gen / n * 100, 2),
        "start_yes": start_yes, "start_yes_share": round(start_yes / n * 100, 2),
        "start_gen": start_gen, "start_gen_share": round(start_gen / n * 100, 2),
        "agree_open": agree, "agree_share": round(agree / n * 100, 2),
        "refuse_open": refuse_open, "uncertainty_stmt": unc,
        "uncertainty_share": round(unc / n * 100, 2),
    }
    M["asst_len"] = {"gt200": gt200, "gt200_share": round(gt200 / n * 100, 2),
                     "gt500": gt500, "gt500_share": round(gt500 / n * 100, 2),
                     "gt1000": gt1000, "gt1000_share": round(gt1000 / n * 100, 2),
                     "empty": empty, "lt5": lt5, "lt10": lt10,
                     "refusal_stub": refusal_stub, "md_bold_share": round(md_bold / n * 100, 2),
                     "asst_fence": fence_a, "user_fence": fence_u}
    M["strict"] = dict(strict.most_common())
    M["strict"]["字数限制_可解析"] = len_limit_n
    M["strict"]["字数限制_遵守"] = len_limit_ok
    M["strict"]["字数限制_遵守率"] = round(len_limit_ok / max(len_limit_n, 1) * 100, 2)
    M["pii"] = {"counts": dict(pii.most_common()), "examples": dict(pii_ex)}
    M["dedup"] = {
        "exact_unique": len(exact), "exact_dup": n - len(exact),
        "exact_dup_share": round((n - len(exact)) / n * 100, 2),
        "near_unique": len(near), "near_dup": n - len(near),
        "near_dup_share": round((n - len(near)) / n * 100, 2),
        "tpl_unique": len(tpl), "tpl_dup": n - len(tpl),
        "tpl_dup_share": round((n - len(tpl)) / n * 100, 2),
        "ans_unique": len(ans), "ans_dup_share": round((n - len(ans)) / n * 100, 2),
        "max_cluster": max(near_key_cnt.values()) if near_key_cnt else 0,
        "cluster_ge3": sum(1 for v in near_key_cnt.values() if v >= 3),
    }
    M["tag_quality"] = []
    for k, v in tags.most_common(30):
        if v < 100:
            continue
        M["tag_quality"].append([
            k, v,
            round((v - len(tag_exact[k])) / v * 100, 2),
            round((v - len(tag_near[k])) / v * 100, 2),
            round(tag_agree[k] / v * 100, 2),
            round(tag_lang[k].get("zh", 0) / v * 100, 2),
            round(tag_lang[k].get("en", 0) / v * 100, 2),
        ])

    # law_qa 专项
    lq = [(r.get("prompt") or "", r.get("answer") or "") for r in rows if str(r.get("tag")) == "law_qa"]
    lq_n = len(lq)
    lq_yes_gen = sum(1 for _, a in lq if a.strip().startswith(("是的，根据", "是的,根据")))
    lq_yes = sum(1 for _, a in lq if a.strip().startswith("是的"))
    lq_agree = sum(1 for _, a in lq if re.match(r"^(是的|不是|对|该|根据|依据|按照)", a.strip()))
    lq_len = [len(a) for _, a in lq]
    M["law_qa"] = {"n": lq_n,
                   "start_yes_gen": lq_yes_gen,
                   "start_yes_gen_share": round(lq_yes_gen / max(lq_n, 1) * 100, 2),
                   "start_yes": lq_yes,
                   "start_yes_share": round(lq_yes / max(lq_n, 1) * 100, 2),
                   "agree_open": lq_agree,
                   "agree_share": round(lq_agree / max(lq_n, 1) * 100, 2),
                   "len_mean": mean(lq_len), "len": pctiles(lq_len)}
    del lq

    # ---- bench 泄漏
    cu = "\n" + "\n".join(corpus_u) + "\n"
    hit_full = hit_head = hit_tail = hit_mid = ans_hit = 0
    hits, frags = [], []
    for it in bench:
        q = norm_text(it["q"])
        if len(q) < 8:
            continue
        f = q in cu
        hh = q[:12] in cu
        tt = q[-12:] in cu
        mid = q[max(0, len(q) // 2 - 6): len(q) // 2 + 6] in cu
        if f:
            hit_full += 1
            hits.append({"id": it["id"], "dim": it["dim"], "q": it["q"][:60]})
        else:
            hit_head += int(hh)
            hit_tail += int(tt)
            hit_mid += int(mid)
            if (hh and tt) or mid:
                frags.append({"id": it["id"], "dim": it["dim"], "q": it["q"][:60],
                              "head": hh, "tail": tt, "mid": mid})
    ctrl = None
    if corpus_u:
        probe = corpus_u[len(corpus_u) // 2][:25]
        ctrl = {"found": probe in cu,
                "fake_found": ("绝不会出现在语料里的探针xyzzy" in cu)}
    M["leak"] = {"bench_n": len(bench), "verbatim": hit_full,
                 "verbatim_share": round(hit_full / len(bench) * 100, 2),
                 "head12": hit_head, "tail12": hit_tail, "mid12": hit_mid,
                 "answer_verbatim": ans_hit,
                 "hits": hits, "frags": frags[:20], "control": ctrl}
    del cu, corpus_u

    M["_sets"] = {"exact": exact, "near": near, "tpl": tpl}
    return M


# ------------------------------------------------------------------ 聚合
def mix_by_group(path):
    """按 tag 分组统计唯一(逐字去重)条数"""
    d = json.loads(open(path, "rb").read().decode("utf-8"))
    seen = set()
    gc = collections.Counter()
    for r in d["sft"]:
        u, a = r.get("prompt") or "", r.get("answer") or ""
        e = h64(u + "\x00" + a)
        if e in seen:
            continue
        seen.add(e)
        gc[group_of(str(r.get("tag") or ""))] += 1
    return [[k, v] for k, v in gc.most_common()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--ind", default="/root/autodl-tmp/sft/pair_industrial_fmt_rules_c50k.json")
    ap.add_argument("--code", default="/root/autodl-tmp/sft/pair_code_fmt.json")
    ap.add_argument("--out", default="/tmp/sft_audit/metrics.json")
    a = ap.parse_args()

    bench = json.load(open(a.bench, encoding="utf-8"))
    out = {"generated_at": "2026-11-12", "bench_n": len(bench),
           "bench_dims": dict(collections.Counter(x["dim"] for x in bench)),
           "files": {}}
    for path, name in [(a.ind, "industrial"), (a.code, "code")]:
        M = analyze(path, name, bench)
        out["files"][name] = M
        print("[%s] n=%d size=%.1fMB exact=%.2f%% near=%.2f%% tpl=%.2f%% leak=%d" % (
            name, M["n"], M["size_mb"], M["dedup"]["exact_dup_share"],
            M["dedup"]["near_dup_share"], M["dedup"]["tpl_dup_share"],
            M["leak"]["verbatim"]))
        print("   groups", M["groups"])
        print("   lang", M["lang_share"])
        print("   len_asst", M["len_asst"], "len_user", M["len_user"])
        print("   labels", M["labels_primary_share"])
        print("   kfield", M["kfield_primary"], M["kfield_primary_share"])
        print("   phrasing", M["phrasing"])
        print("   law_qa", M["law_qa"])
        print("   pii", M["pii"]["counts"])
        print("   strict", M["strict"])
        sys.stdout.flush()

    S = {}
    for k in ("industrial", "code"):
        S[k] = out["files"][k].pop("_sets")
    out["cross"] = {}
    for key in ("exact", "near", "tpl"):
        inter = S["industrial"][key] & S["code"][key]
        union = S["industrial"][key] | S["code"][key]
        out["cross"][key] = {
            "ind_unique": len(S["industrial"][key]),
            "code_unique": len(S["code"][key]),
            "both": len(inter),
            "union": len(union),
            "total": out["files"]["industrial"]["n"] + out["files"]["code"]["n"],
            "ind_share_in_code": round(len(inter) / max(len(S["industrial"][key]), 1) * 100, 2),
            "dup_share_of_total": round(
                (out["files"]["industrial"]["n"] + out["files"]["code"]["n"] - len(union)) /
                (out["files"]["industrial"]["n"] + out["files"]["code"]["n"]) * 100, 2),
        }
    print("\n[cross exact]", out["cross"]["exact"])
    print("[cross near]", out["cross"]["near"])
    print("[cross tpl]", out["cross"]["tpl"])

    out["mix_after_dedup"] = {"industrial": mix_by_group(a.ind), "code": mix_by_group(a.code)}
    print("[mix ind]", out["mix_after_dedup"]["industrial"])
    print("[mix code]", out["mix_after_dedup"]["code"])

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
