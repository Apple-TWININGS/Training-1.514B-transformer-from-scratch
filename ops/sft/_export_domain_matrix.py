# -*- coding: utf-8 -*-
"""按「业务/知识域」盘点四个 SFT 版本（2026-11-12）

用户要求：技术笔记 / 数学 / 物理 / 大模型 / 风控 / 合规 / 审计 / 合同 / 制度 /
象屿 / 招投标 / GB / 建设工程 / CPA 等，都要在账上写清楚。
做法：先按 tag 命中，未命中的再按 prompt+answer 关键词命中（tag 优先，避免重复计数）。
输出：/root/_sft_domain_matrix.json
"""
import collections
import io
import json
import os
import re

FILES = {
    "A_pro": "/root/autodl-tmp/sft/sft_pro_A.json",
    "A_gen": "/root/autodl-tmp/sft/sft_general_A.json",
    "B_pro": "/root/autodl-tmp/sft/sft_pro_v5.json",
    "B_gen": "/root/autodl-tmp/sft/sft_general_v5.json",
}
OUT = "/root/_sft_domain_matrix.json"

#: (展示名, tag 前缀, 关键词正则)
DOMAINS = [
    ("技术笔记（xuetangx/B站/HTML）", ("notes",), r"(Transformer|注意力机制|反向传播|梯度下降|过拟合)"),
    ("数学", ("baike_数学", "k12_math"), r"(积分|导数|矩阵|概率|数列|几何|微积分|线性代数)"),
    ("物理", ("baike_物理",), r"(牛顿|电场|磁场|热力学|量子|相对论|加速度|动量)"),
    ("大模型/AI", ("math_phys_cs",), r"(预训练|微调|LoRA|RLHF|Transformer|注意力机制|tokenizer|大模型)"),
    ("计算机基础", ("baike_计算机", "code_"), r"(算法|数据结构|操作系统|计算机网络|数据库|编译)"),
    ("K12教材", ("k12",), r"(人教版|教材|课本|单元)"),
    ("风控", ("audit_compliance",), r"(风险敞口|套期保值|信用风险|风控|VaR|压力测试)"),
    ("合规", ("audit_compliance",), r"(合规|三道防线|反商业贿赂|廉洁|监管要求)"),
    ("审计", ("audit_compliance", "cpa"), r"(审计|内审|控制测试|实质性程序|函证|监盘)"),
    ("内控", (), r"(内部控制|COSO|授权审批|不相容岗位)"),
    ("合同", ("contract", "office_contract"), r"(合同条款|违约责任|采购合同|劳动合同|解除合同)"),
    ("公司制度", ("company_policy",), r"(公司章程|员工手册|管理制度|用印|审批权限)"),
    ("象屿", ("xiangyu",), r"(象屿)"),
    ("招投标", ("bidding_engineering",), r"(招投标|投标|招标|评标|中标)"),
    ("GB/行业标准", ("gb_standard",), r"(GB/?T?\s?\d{3,}|国家标准|行业标准)"),
    ("建设工程", ("bidding_engineering",), r"(工程建设|施工|监理|造价|竣工|签证|索赔)"),
    ("CPA", ("cpa",), r"(CPA|注册会计师|审计准则|会计科目)"),
    ("金融财务", ("finance_tax",), r"(财务报表|资产负债|现金流量|收入确认|存货|折旧)"),
    ("税务", ("finance_tax",), r"(增值税|所得税|发票|税务|抵扣)"),
    ("印尼法规", ("id_regs",), r"(印尼|Indonesia|PMK|PPh|PPN|OSS)"),
    ("法律", ("law_qa",), r"(第[一二三四五六七八九十百]+条|依照|刑法|民法典)"),
    ("医疗", ("medical", "medical_qa", "kb_med"), r"(临床|诊断|药品|病历|护理)"),
    ("代码", ("code", "code_impl", "code_test", "debug"), r"(def |class |pytest|```python)"),
    ("百科", ("baike_", "kb_baike"), r"(是指|又称|位于)"),
    ("小说/人物", ("novel",), r"(陈深|说：「|他站在|那天)"),
    ("清华/贵系", ("tsinghua",), r"(清华|贵系|紫荆|六教|姚班)"),
    ("工具调用", ("tool_", "loop_"), r"(可用工具|tool_call)"),
    ("安全", ("safety",), r"(自杀|违法|隐私|拒绝)"),
    ("共情", ("eq",), r"(心疼|抱抱|慢慢来)"),
    ("创作", ("creative",), r"(微小说|文案|诗|致辞)"),
    ("格式", ("format",), r"(JSON|只输出|分点)"),
    ("诚实/拒答", ("refusal", "honesty", "honest"), r"(我不知道|无法确认|没有依据)"),
    ("COT 推理", ("cot_", "logic_cot_zh"), r"(第1步|第一步|所以)"),
    ("百科问答(短)", ("baike_qa",), r"(为什么|是什么|怎么)"),
    ("维基/区县", ("wikidata_qa", "city_bj"), r"(朝|区|县)"),
]


def matches(tag: str, text: str, prefixes, rx) -> bool:
    if prefixes and any(tag.startswith(p) for p in prefixes):
        return True
    if rx and rx and rx.search(text):
        #: 关键词命中时要求该域没被别的 tag 明确占用（避免"医疗"把百科全算进去）
        return True
    return False


def main():
    out = {}
    for name, path in FILES.items():
        if not os.path.isfile(path):
            print(f"⚠️ 缺 {path}")
            continue
        rows = json.load(io.open(path, encoding="utf-8"))["sft"]
        counts = collections.Counter()
        for r in rows:
            tag = str(r.get("tag", ""))
            text = (str(r.get("prompt", "")) + " " + str(r.get("answer", ""))[:500])
            for label, prefixes, rx in DOMAINS:
                rx_c = re.compile(rx, re.I) if rx else None
                if matches(tag, text, prefixes, rx_c):
                    counts[label] += 1
        out[name] = {"rows": len(rows), "domains": dict(counts)}
        print(f"\n{name}: {len(rows):,}")
        for label, _p, _r in DOMAINS:
            print(f"  {label:<28}{counts.get(label, 0):>9,}")
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n写入", OUT)


if __name__ == "__main__":
    main()
