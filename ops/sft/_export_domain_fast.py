# -*- coding: utf-8 -*-
"""按域盘点四版本（快版）：正则预编译 + 命中即停。

相比 v1：① 正则只编译一次 ② 每个域命中就 break（不重复扫全文）
③ 只对 tag 未命中的行跑关键词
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

DOMAINS = [
    ("技术笔记", ("notes",), r"(Transformer|注意力机制|反向传播|梯度下降)"),
    ("数学", ("baike_数学",), r"(积分|导数|矩阵|概率|数列|几何|微积分|线性代数)"),
    ("物理", ("baike_物理",), r"(牛顿|电场|磁场|热力学|量子|相对论|加速度|动量)"),
    ("大模型与AI", ("math_phys_cs",), r"(预训练|微调|LoRA|RLHF|Transformer|注意力|tokenizer)"),
    ("计算机基础", ("baike_计算机",), r"(算法|数据结构|操作系统|计算机网络|数据库|编译)"),
    ("K12教材", ("k12",), r"(人教版|教材|课本|单元)"),
    ("风控", ("audit_compliance",), r"(风险敞口|套期保值|信用风险|风控|压力测试)"),
    ("合规", ("audit_compliance",), r"(合规|三道防线|反商业贿赂|廉洁)"),
    ("审计", ("audit_compliance", "cpa"), r"(审计|内审|控制测试|实质性程序|函证|监盘)"),
    ("内控", ("audit_compliance",), r"(内部控制|COSO|不相容岗位|授权审批)"),
    ("合同", ("contract", "office_contract"), r"(合同条款|违约责任|采购合同|劳动合同)"),
    ("公司制度", ("company_policy",), r"(公司章程|员工手册|管理制度|用印|审批权限)"),
    ("象屿", ("xiangyu",), r"(象屿)"),
    ("招投标", ("bidding_engineering",), r"(招投标|投标|招标|评标|中标)"),
    ("GB标准", ("gb_standard",), r"(GB/?T?\s?\d{3,}|国家标准|行业标准)"),
    ("建设工程", ("bidding_engineering",), r"(工程建设|施工|监理|造价|竣工|签证|索赔)"),
    ("CPA", ("cpa",), r"(CPA|注册会计师|审计准则)"),
    ("金融财务", ("finance_tax",), r"(财务报表|资产负债|现金流量|收入确认|存货|折旧)"),
    ("税务", ("finance_tax",), r"(增值税|所得税|发票|税务|抵扣)"),
    ("印尼法规", ("id_regs",), r"(印尼|Indonesia|PMK|PPh|PPN|OSS)"),
    ("法律", ("law_qa",), r"(第[一二三四五六七八九十百]+条|刑法|民法典)"),
    ("医疗", ("medical", "kb_med"), r"(临床|诊断|药品|病历|护理)"),
    ("代码", ("code", "debug"), r"(def |class |pytest)"),
    ("百科", ("baike", "kb_baike"), r"(是指|又称|位于)"),
    ("小说人物", ("novel",), r"(陈深|说：「|他站在)"),
    ("清华贵系", ("tsinghua",), r"(清华|贵系|紫荆|姚班)"),
    ("工具调用", ("tool_", "loop_"), r"(可用工具)"),
    ("安全", ("safety",), r"(自杀|违法|隐私)"),
    ("共情", ("eq",), r"(心疼|抱抱|慢慢来)"),
    ("创作", ("creative",), r"(微小说|文案|致辞)"),
    ("格式", ("format",), r"(JSON|只输出|分点)"),
    ("诚实拒答", ("refusal", "honesty"), r"(我不知道|无法确认)"),
    ("COT推理", ("cot_", "logic_cot_zh"), r"(第1步|第一步)"),
    ("维基区县", ("wikidata_qa", "city_bj"), r"(区|县)"),
]
COMPILED = [(label, pre, re.compile(rx, re.I) if rx else None) for label, pre, rx in DOMAINS]


def main():
    out = {}
    for name, path in FILES.items():
        if not os.path.isfile(path):
            continue
        rows = json.load(io.open(path, encoding="utf-8"))["sft"]
        counts = collections.Counter()
        for r in rows:
            tag = str(r.get("tag", ""))
            text = None
            for label, pre, rx in COMPILED:
                if pre and any(tag.startswith(p) for p in pre):
                    counts[label] += 1
                    continue
                if rx is None:
                    continue
                if text is None:
                    text = str(r.get("prompt", "")) + " " + str(r.get("answer", ""))[:400]
                if rx.search(text):
                    counts[label] += 1
        out[name] = {"rows": len(rows), "domains": dict(counts)}
        print(f"{name}: {len(rows):,} 条 · 命中域 {len(counts)}", flush=True)
        for label, _p, _r in DOMAINS:
            if counts.get(label):
                print(f"  {label:<12}{counts[label]:>9,}", flush=True)
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写入", OUT)


if __name__ == "__main__":
    main()
