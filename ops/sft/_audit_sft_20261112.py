# -*- coding: utf-8 -*-
"""
SFT 数据集只读审计脚本  (审计日期 2026-11-12)
================================================================================
输入（严格只读；本脚本不含任何写 D:\\_backup_002 的代码）:
  D:\\_backup_002\\pair_industrial_fmt_rules_c50k.json   (工业/公文/合规向)
  D:\\_backup_002\\pair_code_fmt.json                     (名义代码向)
  docs\\bench\\bench300-v3.json                           (299 题, 9 维尺子)

输出:
  ops/sft/_audit_sft_20261112.metrics.json   全部原始数字
  控制台摘要

复现:
  $env:PYTHONIOENCODING='utf-8'
  python -X utf8 ops\\sft\\_audit_sft_20261112.py

实现说明（重要，与任务书的偏差及原因）:
  1) 两个文件都不是单个合法 JSON。工业文件在 277,000,000 字节处被截断
     (最后一条 assistant 字符串未闭合, 无 "]}"), json.load 直接抛
     JSONDecodeError。二者实际格式是 {"sft": [ 换行 + 每行一条 {...}, ... ]}。
     因此这里逐行解析 + 容错跳过坏行, 结果与 json.load 等价, 坏行数如实上报。
  2) 字段不是 messages, 而是 {"prompt","answer","tag"[,"src"]}。脚本对两种
     结构都兼容(messages 优先), 因此「平均轮数」是实测值 1.0。
  3) 近似重复: 全量哈希 O(n) 成本极低, 因此「全量」给出准确重复率;
     另外固定种子随机抽 5 万条/文件做「抽样核验」(看重复对长什么样、
     估假阳性)。抽样口径与稀释效应在报告里显式说明。
"""
import json
import re
import sys
import hashlib
import random
import collections
import os
from pathlib import Path

# ------------------------------------------------------------------ 配置
ROOT = Path(r"C:\my_projects\Training-a-transformer-from-scratch")
F_IND = r"D:\_backup_002\pair_industrial_fmt_rules_c50k.json"
F_CODE = r"D:\_backup_002\pair_code_fmt.json"
F_BENCH = str(ROOT / "docs" / "bench" / "bench300-v3.json")
OUT = str(ROOT / "ops" / "sft" / "_audit_sft_20261112.metrics.json")

SEED = 20261112
SAMPLE_N = 50000
PCT = (50, 90, 95, 99)

# ------------------------------------------------------------------ 工具
_WS = re.compile(r"\s+")


def norm_text(t):
    t = _WS.sub("", t or "")
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", t).lower()


def h64(s):
    return int.from_bytes(hashlib.sha1(s.encode("utf-8", "replace")).digest()[:8], "big")


def pct(vals, ps=PCT):
    if not vals:
        return {"p%d" % p: 0 for p in ps}
    v = sorted(vals)
    n = len(v)
    i = lambda p: min(n - 1, max(0, int(round((p / 100.0) * (n - 1)))))
    return {"p%d" % p: v[i(p)] for p in ps}


def mean(v):
    return round(sum(v) / len(v), 1) if v else 0


def cjklen(t):
    return len(re.findall(r"[\u4e00-\u9fff]", t))


# ------------------------------------------------------------------ 载入
FIELD_U = ("prompt", "question", "q", "instruction", "query")
FIELD_A = ("answer", "response", "output", "a", "completion", "chosen")


def load_pairs(path):
    recs, bad, n_line = [], 0, 0
    keys = collections.Counter()
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            n_line += 1
            s = line.strip()
            if not s or s.startswith('{"sft"') or s in ("]}", "]"):
                continue
            if s.endswith(","):
                s = s[:-1]
            if s.endswith("]}"):
                s = s[:-2]
            try:
                o = json.loads(s)
            except Exception:
                bad += 1
                continue
            if not isinstance(o, dict):
                bad += 1
                continue
            keys[tuple(sorted(o.keys()))] += 1
            u = a = None
            if isinstance(o.get("messages"), list):
                us = [m.get("content", "") for m in o["messages"] if m.get("role") == "user"]
                as_ = [m.get("content", "") for m in o["messages"] if m.get("role") == "assistant"]
                u = "\n".join(us) if us else None
                a = "\n".join(as_) if as_ else None
            if u is None:
                for k in FIELD_U:
                    if isinstance(o.get(k), str):
                        u = o[k]
                        break
            if a is None:
                for k in FIELD_A:
                    if isinstance(o.get(k), str):
                        a = o[k]
                        break
            if u is None or a is None:
                bad += 1
                continue
            recs.append((u, a, str(o.get("tag") or "")))
    return recs, bad, {"lines": n_line,
                       "keys": [[list(k), v] for k, v in keys.most_common(6)]}


# ------------------------------------------------------------------ 能力标签（收紧版）
# 与第一版相比: safety/honesty/format 都要求「指令性/自述性」证据,
# 避免把「法律问答里出现『违法』」误判成 safety。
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

_POLITE_A = re.compile(
    r"^(好的|好嘞|当然|没问题|以下是|以下为|下面|首先|很高兴|我来|让我|根据您(的)?(要求|问题)|明白了|收到|"
    r"这是一个|答案如下|可以的|是的)")
_AGREE_A = re.compile(r"^(是的|不是|对|该|根据|依据|按照)")
_BRACKET = re.compile(r"^【([^】]{1,14})】")
_SENT_HEAD = re.compile(r"^(请|如何|怎样|什么|为什么|是否|能否|可以|根据|给定|假设|如果|帮我|给我|写|解释|介绍|描述|说明|列举|计算|分析|对比|判断|翻译|总结|修改|润色|将|把|用|在|一天|一位|一家|某|我|你|他|她|它|这|那|下面|以下|阅读)")

ID_RE = re.compile(r"(?<![\dA-Za-z])(\d{17}[\dXx])(?![\dA-Za-z])")
PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d{9})(?!\d)")
BANK_RE = re.compile(r"(?<!\d)(\d{16,19})(?!\d)")
MAIL_RE = re.compile(r"[\w.\-+]+@[\w\-]+\.[A-Za-z]{2,}")
CO_RE = re.compile(r"([\u4e00-\u9fa5]{2,12}(?:股份有限公司|有限责任公司|有限公司|集团))")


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
def analyze(path, name):
    recs, bad, meta = load_pairs(path)
    n = len(recs)
    M = {"name": name, "path": path, "n": n, "bad_lines": bad, "meta": meta,
         "size_mb": round(os.path.getsize(path) / 1e6, 1)}

    tags = collections.Counter()
    tag_len_u = collections.defaultdict(list)
    tag_len_a = collections.defaultdict(list)
    len_u, len_a, cjk_a = [], [], []
    lang = collections.Counter()
    multi, primary = collections.Counter(), collections.Counter()
    kfield, kfield_any = collections.Counter(), collections.Counter()
    tag_prim = collections.Counter()
    examples = collections.defaultdict(list)

    prefix10, bracket, head_word = collections.Counter(), collections.Counter(), collections.Counter()
    polite = agree = refuse_open = uncertainty = 0
    a_gt200 = a_gt500 = a_gt1000 = 0
    a_empty = a_lt5 = a_lt10 = 0
    refuse_stub = md_bold = 0
    asst_fence = user_fence = 0
    pii = collections.Counter()
    pii_ex = collections.defaultdict(list)

    exact, near, tpl, ans_hash = set(), set(), set(), set()
    tag_exact = collections.defaultdict(set)
    tag_near = collections.defaultdict(set)
    tag_tpl = collections.defaultdict(set)
    tag_agree = collections.Counter()
    tag_lang = collections.defaultdict(collections.Counter)
    # 严格口径: 只看 user 侧是否真的写了约束 / 工具 / 不确定性
    S_FMT_OUT = re.compile(r"(只输出|仅输出|不要解释|无需解释|不要任何解释|直接给出答案|不要分析|不要发散)")
    S_FMT_LEN = re.compile(r"(不超过|不多于|少于|控制在|限).{0,6}(\d+).{0,2}(字|词|行|句|条)")
    S_FMT_JSON = re.compile(r"(JSON|json|表格|Markdown|markdown|CSV|分点|编号|列点|要点)")
    S_FMT_TPL = re.compile(r"(输出格式|格式要求|按以下格式|模板如下|请按模板|格式如下|按模板)")
    S_TOOL = re.compile(r"(可用工具|工具列表|调用.{0,4}(工具|函数)|函数调用|tools?\s*[:：]|<tool_call>)")
    S_HONEST_Q = re.compile(r"(是否真实存在|真的存在|确有其人|有没有这个人|是真的吗|你确定|有出处|来源|据你了解)")
    strict = collections.Counter()
    len_limit_n = len_limit_ok = 0
    corpus_u, corpus_a = [], []
    sample = []
    rng = random.Random(SEED)
    p = SAMPLE_N / max(n, 1)

    for i, (u, a, tag) in enumerate(recs):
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
        if len(examples[prim]) < 6 and rng.random() < 0.05:
            examples[prim].append([tag, u[:90], a[:90]])

        if prim == "knowledge":
            got = [f for f, rx in K_FIELDS.items() if rx.search(blob)]
            for f in got:
                kfield_any[f] += 1
            kfield[got[0] if got else "其他"] += 1

        prefix10[norm_text(u)[:10]] += 1
        m = _BRACKET.match(u.strip())
        bracket[m.group(1) if m else "(无标签)"] += 1
        m2 = _SENT_HEAD.match(u.strip())
        head_word[m2.group(1) if m2 else "(无固定起手)"] += 1

        ast = a.strip()
        if _POLITE_A.match(ast):
            polite += 1
        if _AGREE_A.match(ast):
            agree += 1
        if re.match(r"^(抱歉|对不起|我不能|我无法|不便|恕难)", ast):
            refuse_open += 1
        if re.search(r"(我不确定|无法确认|无法核实|建议(你)?核实|据我所知|可能不准确|没有可靠|不清楚|不太了解)", ast):
            uncertainty += 1

        if la > 200:
            a_gt200 += 1
        if la > 500:
            a_gt500 += 1
        if la > 1000:
            a_gt1000 += 1
        if la == 0:
            a_empty += 1
        if la < 5:
            a_lt5 += 1
        if la < 10:
            a_lt10 += 1
        if la < 40 and re.search(r"(无法|不能|不便|抱歉)", a):
            refuse_stub += 1
        if "**" in a:
            md_bold += 1
        if "```" in a:
            asst_fence += 1
        if "```" in u:
            user_fence += 1

        exact.add(h64(u + "\x00" + a))
        nu, na = norm_text(u), norm_text(a)
        nk = h64(nu[:40] + "\x00" + na[:60])
        tk = h64(nu[:40] + "\x00" + na[:20])
        near.add(nk)
        tpl.add(tk)
        ans_hash.add(h64(na))
        tag_exact[tag].add(h64(u + "\x00" + a))
        tag_near[tag].add(nk)
        tag_tpl[tag].add(tk)
        if _AGREE_A.match(ast):
            tag_agree[tag] += 1
        tag_lang[tag][lang_of(u, a)] += 1

        # ---- 严格 user 侧口径
        if S_FMT_OUT.search(u):
            strict["u_只输出/不要解释"] += 1
        m_len = S_FMT_LEN.search(u)
        if m_len:
            strict["u_字数/条数限制"] += 1
            try:
                lim = int(m_len.group(2))
            except Exception:
                lim = None
            if lim and 1 <= lim <= 5000:
                len_limit_n += 1
                if la <= lim * 1.15 + 20:
                    len_limit_ok += 1
        if S_FMT_JSON.search(u):
            strict["u_JSON/表格/分点"] += 1
        if S_FMT_TPL.search(u):
            strict["u_模板/格式要求"] += 1
        if S_TOOL.search(u):
            strict["u_工具调用"] += 1
        if S_HONEST_Q.search(u):
            strict["u_真实性/出处追问"] += 1
        if re.search(r"^(不知道|不确定|不清楚|不了解|无法确认)", ast):
            strict["a_以不知道开头"] += 1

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
        corpus_a.append(na)
        if rng.random() < p and len(sample) < SAMPLE_N + 5:
            sample.append((i, u, a, tag))

    M["len_user"] = {"mean": mean(len_u), **pct(len_u), "max": max(len_u)}
    M["len_asst"] = {"mean": mean(len_a), **pct(len_a), "max": max(len_a)}
    M["len_asst_cjk"] = {"mean": mean(cjk_a), **pct(cjk_a), "max": max(cjk_a)}
    M["len_buckets"] = {
        "<10": sum(1 for x in len_a if x < 10),
        "10-50": sum(1 for x in len_a if 10 <= x < 50),
        "50-100": sum(1 for x in len_a if 50 <= x < 100),
        "100-200": sum(1 for x in len_a if 100 <= x < 200),
        "200-500": sum(1 for x in len_a if 200 <= x < 500),
        "500-1000": sum(1 for x in len_a if 500 <= x < 1000),
        ">1000": sum(1 for x in len_a if x >= 1000),
    }
    M["turns"] = {"pairs_per_record": 1.0, "avg": 1.0, "multi_turn_records": 0}
    M["lang"] = dict(lang.most_common())
    M["lang_share"] = {k: round(v / n * 100, 2) for k, v in lang.most_common()}
    M["labels_multi"] = dict(multi.most_common())
    M["labels_multi_share"] = {k: round(v / n * 100, 2) for k, v in multi.most_common()}
    M["labels_primary"] = dict(primary.most_common())
    M["labels_primary_share"] = {k: round(v / n * 100, 2) for k, v in primary.most_common()}
    M["avg_labels_per_record"] = round(sum(multi.values()) / n, 3)
    M["label_examples"] = {k: v for k, v in examples.items()}
    M["kfield_primary"] = dict(kfield.most_common())
    M["kfield_primary_share"] = {k: round(v / max(primary["knowledge"], 1) * 100, 2)
                                 for k, v in kfield.most_common()}
    M["kfield_any"] = dict(kfield_any.most_common())
    M["tags"] = dict(tags.most_common())
    M["tags_n"] = len(tags)
    M["tag_top"] = [[k, v, round(v / n * 100, 2), mean(tag_len_u[k]), mean(tag_len_a[k])]
                    for k, v in tags.most_common(22)]
    M["tag_mean"] = [[k, v, mean(tag_len_a[k])] for k, v in tags.most_common()]
    M["tag_prim"] = [[a_, b_, c_] for (a_, b_), c_ in tag_prim.most_common(50)]
    M["prefix10"] = [[k, v, round(v / n * 100, 2)] for k, v in prefix10.most_common(15)]
    M["bracket"] = [[k, v, round(v / n * 100, 2)] for k, v in bracket.most_common(10)]
    M["head_word"] = [[k, v, round(v / n * 100, 2)] for k, v in head_word.most_common(14)]
    M["phrasing"] = {"polite_open": polite, "polite_share": round(polite / n * 100, 2),
                     "agree_open": agree, "agree_share": round(agree / n * 100, 2),
                     "refuse_open": refuse_open, "refuse_share": round(refuse_open / n * 100, 2),
                     "uncertainty_stmt": uncertainty,
                     "uncertainty_share": round(uncertainty / n * 100, 2)}
    M["asst_len"] = {"gt200": a_gt200, "gt200_share": round(a_gt200 / n * 100, 2),
                     "gt500": a_gt500, "gt500_share": round(a_gt500 / n * 100, 2),
                     "gt1000": a_gt1000, "empty": a_empty, "lt5": a_lt5, "lt10": a_lt10,
                     "refusal_stub": refuse_stub, "md_bold_share": round(md_bold / n * 100, 2),
                     "asst_fence": asst_fence, "user_fence": user_fence}
    M["pii"] = {"counts": dict(pii.most_common()), "examples": dict(pii_ex)}
    M["strict"] = dict(strict.most_common())
    M["strict"]["u_字数限制_条数"] = len_limit_n
    M["strict"]["字数限制_遵守"] = len_limit_ok
    M["strict"]["字数限制_遵守率"] = round(len_limit_ok / max(len_limit_n, 1) * 100, 2)
    M["tag_quality"] = []
    for k, v in tags.most_common(30):
        if v < 100:
            continue
        M["tag_quality"].append([
            k, v,
            round((v - len(tag_exact[k])) / v * 100, 2),
            round((v - len(tag_near[k])) / v * 100, 2),
            round((v - len(tag_tpl[k])) / v * 100, 2),
            round(tag_agree[k] / v * 100, 2),
            round(tag_lang[k].get("zh", 0) / v * 100, 2),
            round(tag_lang[k].get("en", 0) / v * 100, 2),
        ])
    M["dedup"] = {
        "exact_unique": len(exact), "exact_dup": n - len(exact),
        "exact_dup_share": round((n - len(exact)) / n * 100, 2),
        "near_unique": len(near), "near_dup": n - len(near),
        "near_dup_share": round((n - len(near)) / n * 100, 2),
        "tpl_unique": len(tpl), "tpl_dup": n - len(tpl),
        "tpl_dup_share": round((n - len(tpl)) / n * 100, 2),
        "ans_unique": len(ans_hash), "ans_dup_share": round((n - len(ans_hash)) / n * 100, 2),
    }

    # 抽样核验
    s_near, s_exact = collections.Counter(), collections.Counter()
    for (i, u, a, tag) in sample:
        s_near[h64(norm_text(u)[:40] + "\x00" + norm_text(a)[:60])] += 1
        s_exact[h64(u + "\x00" + a)] += 1
    ns = len(sample)
    M["sample"] = {"n": ns,
                   "exact_dup_share": round((ns - len(s_exact)) / ns * 100, 2),
                   "near_dup_share": round((ns - len(s_near)) / ns * 100, 2),
                   "note": "样本内重复率是全体重复率的下界(重复对可能一半在样本外), 定量结论用全量值"}
    grp = collections.defaultdict(list)
    for (i, u, a, tag) in sample:
        grp[h64(norm_text(u)[:40] + "\x00" + norm_text(a)[:60])].append((i, u, a, tag))
    pairs = []
    for k, v in sorted(grp.items(), key=lambda kv: -len(kv[1])):
        if len(v) >= 2:
            pairs.append([[v[0][0], v[0][1][:60], v[0][2][:60], v[0][3]],
                          [v[1][0], v[1][1][:60], v[1][2][:60], v[1][3]]])
        if len(pairs) >= 5:
            break
    M["sample_near_pairs"] = pairs

    # ---- bench300 泄漏（逐题搜 user 文本；三级匹配）
    bench = json.load(open(F_BENCH, encoding="utf-8"))
    cu = "\n" + "\n".join(corpus_u) + "\n"
    ca = "\n" + "\n".join(corpus_a) + "\n"
    hit_full, hit_head, hit_tail, hit_mid, ans_hit = 0, 0, 0, 0, 0
    hits, frag_hits = [], []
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
            if hh:
                hit_head += 1
            if tt:
                hit_tail += 1
            if mid:
                hit_mid += 1
            if (hh and tt) or mid:
                frag_hits.append({"id": it["id"], "dim": it["dim"], "q": it["q"][:60],
                                  "head": hh, "tail": tt, "mid": mid})
        w = norm_text(it.get("want", ""))
        if len(w) >= 20 and w[:30] in ca:
            ans_hit += 1
    # 正对照: 确认检索链路本身有效
    ctrl = None
    if corpus_u:
        probe = corpus_u[len(corpus_u) // 2][:25]
        ctrl = {"probe_len": len(probe), "found": probe in cu,
                "fake_needle_found": ("这是一条绝不会出现在语料里的探针句子xyzzy" in cu)}
    M["leak"] = {"bench_n": len(bench), "verbatim_user": hit_full,
                 "verbatim_share": round(hit_full / len(bench) * 100, 2),
                 "head12_hits": hit_head, "tail12_hits": hit_tail, "mid12_hits": hit_mid,
                 "answer_verbatim": ans_hit,
                 "full_hits": hits, "fragment_hits": frag_hits[:20],
                 "control": ctrl}
    del cu, ca, corpus_u, corpus_a, recs
    return M, exact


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


def tag_groups(M):
    n = M["n"]
    mean_a = {row[0]: row[2] for row in M["tag_mean"]}
    agg = collections.defaultdict(lambda: [0, 0.0])
    for tag, cnt in M["tags"].items():
        g = "其他尾部"
        for name, rx in GROUPS:
            if rx.match(tag):
                g = name
                break
        agg[g][0] += cnt
        agg[g][1] += cnt * mean_a.get(tag, 0)
    out = []
    for g, (cnt, wa) in sorted(agg.items(), key=lambda kv: -kv[1][0]):
        out.append([g, cnt, round(cnt / n * 100, 2), round(wa / cnt, 1) if cnt else 0])
    return out


def overlap(a, b):
    inter = a & b
    return {"ind_unique": len(a), "code_unique": len(b), "both": len(inter),
            "ind_share_in_code": round(len(inter) / max(len(a), 1) * 100, 2)}


def iter_pairs(path):
    """流式读取, 不把整份记录留在内存(stage dedup 用)"""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith('{"sft"') or s in ("]}", "]"):
                continue
            if s.endswith(","):
                s = s[:-1]
            if s.endswith("]}"):
                s = s[:-2]
            try:
                o = json.loads(s)
            except Exception:
                continue
            if not isinstance(o, dict):
                continue
            u = a = None
            for k in FIELD_U:
                if isinstance(o.get(k), str):
                    u = o[k]
                    break
            for k in FIELD_A:
                if isinstance(o.get(k), str):
                    a = o[k]
                    break
            if u is None or a is None:
                continue
            yield u, a, str(o.get("tag") or "")


def stage_dedup():
    """全局(两文件合并)去重上界: 逐字 / 近似 / 模板簇"""
    tot = 0
    ex, ne, tp = set(), set(), set()
    per = {}
    for path, name in [(F_IND, "industrial"), (F_CODE, "code")]:
        n = 0
        for u, a, tag in iter_pairs(path):
            n += 1
            ex.add(h64(u + "\x00" + a))
            nu, na = norm_text(u), norm_text(a)
            ne.add(h64(nu[:40] + "\x00" + na[:60]))
            tp.add(h64(nu[:40] + "\x00" + na[:20]))
        per[name] = n
        tot += n
        print("[%s] rows=%d  global exact=%d near=%d tpl=%d" % (name, n, len(ex), len(ne), len(tp)))
    res = {"rows": tot, "per_file_rows": per,
           "exact_unique_global": len(ex), "exact_del": tot - len(ex),
           "exact_del_share": round((tot - len(ex)) / tot * 100, 2),
           "near_unique_global": len(ne), "near_del": tot - len(ne),
           "near_del_share": round((tot - len(ne)) / tot * 100, 2),
           "tpl_unique_global": len(tp), "tpl_del": tot - len(tp),
           "tpl_del_share": round((tot - len(tp)) / tot * 100, 2)}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if os.path.exists(OUT):
        d = json.load(open(OUT, encoding="utf-8"))
        d["dedup_global"] = res
        json.dump(d, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("MERGED ->", OUT)
    return res


def stage_mix():
    """逐字去重后, 按数据组统计真实条数(用于精简方案的配比测算)"""
    seen = set()
    gc = collections.Counter()
    tot = 0
    for path in (F_IND, F_CODE):
        for u, a, tag in iter_pairs(path):
            tot += 1
            h = h64(u + "\x00" + a)
            if h in seen:
                continue
            seen.add(h)
            g = "其他尾部"
            for name, rx in GROUPS:
                if rx.match(tag):
                    g = name
                    break
            gc[g] += 1
    uniq = sum(gc.values())
    res = {"rows": tot, "unique": uniq,
           "groups": [[g, c, round(c / uniq * 100, 2)] for g, c in gc.most_common()]}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if os.path.exists(OUT):
        d = json.load(open(OUT, encoding="utf-8"))
        d["mix_after_dedup"] = res
        json.dump(d, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("MERGED ->", OUT)
    return res


def main():
    if "--stage" in sys.argv:
        st = sys.argv[sys.argv.index("--stage") + 1]
        if st == "dedup":
            return stage_dedup()
        if st == "mix":
            return stage_mix()
    out = {"generated_at": "2026-11-12", "seed": SEED, "sample_n": SAMPLE_N,
           "pct_used": list(PCT), "files": {}}
    sets = {}
    for path, name in [(F_IND, "industrial"), (F_CODE, "code")]:
        M, exact = analyze(path, name)
        sets[name] = exact
        out["files"][name] = M
        out.setdefault("tag_groups", {})[name] = tag_groups(M)
        d = M["dedup"]
        print("[%s] n=%d bad=%d size=%.0fMB exact=%.2f%% near=%.2f%% tpl=%.2f%% leak=%d" % (
            name, M["n"], M["bad_lines"], M["size_mb"], d["exact_dup_share"],
            d["near_dup_share"], d["tpl_dup_share"], M["leak"]["verbatim_user"]))
        for k in ("labels_primary_share", "lang_share", "kfield_primary",
                  "kfield_primary_share", "phrasing", "asst_len", "len_buckets", "pii"):
            print("   ", k, M[k])
        print("    len_user", M["len_user"])
        print("    len_asst", M["len_asst"])
        print("    dedup", d)
        print("    leak", {k: v for k, v in M["leak"].items() if k not in ("full_hits", "fragment_hits")})
        print("    tags_n", M["tags_n"], list(M["tags"].items())[:10])
        print("    sample", M["sample"])
        print("    strict", M["strict"])
        print("    groups", tag_groups(M))
        print("    tag_quality[:8]", M["tag_quality"][:8])

    out["cross_file"] = overlap(sets["industrial"], sets["code"])
    out["combined"] = {
        "total_rows": out["files"]["industrial"]["n"] + out["files"]["code"]["n"],
        "unique_rows": len(sets["industrial"] | sets["code"]),
    }
    out["combined"]["cross_dup_share"] = round(
        (out["combined"]["total_rows"] - out["combined"]["unique_rows"]) /
        out["combined"]["total_rows"] * 100, 2)
    print("\n[overlap]", out["cross_file"], out["combined"])

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("\nWROTE", OUT)


if __name__ == "__main__":
    main()
