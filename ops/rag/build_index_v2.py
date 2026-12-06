# -*- coding: utf-8 -*-
"""v2 RAG 索引：把中台 1,872 篇文档 + 术语表 接进 chat 检索（BM25，本地）。

为什么重做：原 index.json.gz 只有 99 篇 / 14,361 条 38 字碎片（0.64M 字符），
而中台库里已有 1,872 篇 / 39,083 chunks / 5,691 万字符，聊天 RAG 完全没吃到。
本脚本从 hub.db 抽 policy/regulation/contract/audit/case/court/learn/letter/
policy_dissect，按 400–600 字重切（长 chunk 拆开），再加一张领域术语表。

输出：ops/rag/index.json.gz（旧版备份 index.v1.json.gz）
用法：python ops/rag/build_index_v2.py
"""
from __future__ import annotations

import collections
import gzip
import json
import pathlib
import re
import sqlite3

import jieba

BASE = pathlib.Path(r"D:\My Works\oss_compliance_hub")
DB = BASE / "data" / "hub.db"
OUT = pathlib.Path(__file__).resolve().with_name("index.json.gz")
OLD = OUT.with_name("index.v1.json.gz")

DOC_TYPES = ("policy", "regulation", "contract", "audit", "case", "court",
             "policy_dissect", "letter", "learn")
MAX_CHUNK = 520
MIN_CHUNK = 40
CN = re.compile(r"[\u4e00-\u9fff]")

GLOSSARY = {
    "审计": "审计是独立、客观的监督与评价活动：依据法规和制度，对业务、财务、合同、内控等的真实性、合规性和有效性进行检查，发现问题、提出整改并跟踪落实，目的是防错纠弊、改善管理、增加价值。",
    "内部审计": "内部审计是企业内部独立的监督评价职能，对内部控制、风险管理与治理过程进行审查和评价，通常包括审计计划、方案、现场取证、底稿、报告、整改跟踪等环节。",
    "内部控制": "内部控制是企业为实现经营目标、保证资产安全与财务报告可靠、合规经营，而建立的一系列制度、流程和控制措施，包括控制环境、风险评估、控制活动、信息与沟通、内部监督五要素。",
    "合规": "合规是指企业及员工的经营管理行为符合法律法规、监管规定、行业准则、公司章程和内部制度的要求；合规管理包括合规风险识别、审查、报告、培训与问责。",
    "风险管理": "风险管理是识别、评估、应对和监控风险的系统过程，常用风险清单/矩阵、KRI 指标、重大风险报告等工具，把风险控制在可接受水平。",
    "舞弊": "舞弊是指故意使用欺骗手段获取不当或非法利益的行为，常见形式包括贪污、挪用、虚假报销、商业贿赂、串标、利益输送等；防范依靠职责分离、授权审批、举报与审计。",
    "关键控制点": "关键控制点是对风险有决定性影响、必须设置控制措施的环节，例如授权审批、职责分离、复核、对账、实物盘点、系统校验等。",
    "授权审批": "授权审批是按权限层级对事项进行审批的控制方式，需明确审批权限表（金额/事项/岗位）、审批流程、越权追责，并保留审批记录。",
    "三重一大": "“三重一大”指重大决策、重要人事任免、重大项目安排和大额度资金运作，须经集体决策并按规定程序报批。",
    "招投标": "招投标是采购/工程发包的竞争性交易方式，包括招标、投标、开标、评标、定标、合同签订等环节，需遵守招标投标法及公司招标管理制度。",
    "履约保证金": "履约保证金是合同一方按约定向对方提交的、用于担保合同履行的资金，通常在合同签订前或履约前缴纳，履约完毕后按约定退还。",
    "合同会签": "合同会签是合同签订前由业务、财务、法务、风控等相关部门按职责审核并签署意见的流程，目的是控制合同风险。",
    "用印": "用印是对外文件、合同、证照等加盖公司印章的行为，须按用印管理制度履行审批、登记，禁止空白用印和违规用印。",
    "OSS": "OSS 是本公司（印尼 OSS 项目/公司主体）的简称，业务以不锈钢一体化为主线：从印尼红土镍矿开采，经 RKEF 工艺（回转窑焙烧预还原 + 矿热炉熔炼）生产镍铁，再进入炼钢、热轧、冷轧等环节，配套能源介质、公辅与安环体系。\n公司管理上以制度治企：招标、采购、工程建设、内部审计、安全环保、人力等均有相应制度与流程；中台（风控合规审计）服务的就是这套制度/资料/风险的检索与问答。",
    "象屿": "象屿集团是公司股东/上级集团，总部在厦门，核心业务包括大宗商品供应链（金属、能源化工、农产品等）、城市开发与运营、金融/类金融、港口物流等板块，位列世界 500 强。\n与本项目相关的是：象屿通过股东/管理关系对 OSS（印尼不锈钢一体化项目）进行管控，企业文化上强调“五大理念”、风控文化与制度治企；具体表述以集团宪章/文化手册为准。",
    "RKEF": "RKEF 是红土镍矿回转窑—矿热炉（Rotary Kiln-Electric Furnace）冶炼工艺，用于生产镍铁，核心环节包括干燥、焙烧预还原、矿热炉熔炼。",
    "不锈钢一体化": "不锈钢一体化是从红土镍矿冶炼（RKEF）到不锈钢炼钢、热轧、冷轧的全流程一体化生产模式。",
    "红土镍矿": "红土镍矿是含镍的氧化矿，主要分布在印尼、菲律宾等热带地区，需经 RKEF 或 HPAL 等工艺处理。",
    "焙砂": "焙砂是红土镍矿经回转窑焙烧预还原后的产物，焙砂温度是 RKEF 关键工艺参数（需控制在规定范围，超限会加剧炉衬侵蚀）。",
    "回转窑": "回转窑是 RKEF 工艺中用于干燥和焙烧预还原红土镍矿的大型设备，需控制温度、转速、填充率等参数。",
    "矿热炉": "矿热炉（电炉）是 RKEF 工艺中熔炼焙砂生产镍铁的设备，需控制功率、电极位置、渣型、温度等。",
    "五大理念": "象屿集团“五大理念”是其企业文化核心表述，通常覆盖发展理念、经营理念、管理理念、人才理念、责任理念等维度，配套风控文化与制度治企要求一起落地。\n具体原文与排序以集团宪章/文化手册/正式培训材料为准；这里只做概念说明，不代抄全文。",
    "风控文化": "风控文化是全员对风险的共同价值观与行为准则，强调人人有责、按制度办事、不碰红线、主动报告风险。",
    "制度治企": "制度治企是以制度为基础管理企业，要求制度健全、流程清晰、执行到位、持续改进，减少人治和随意性。",
    "HSE": "HSE 指健康（Health）、安全（Safety）、环境（Environment）管理体系，涵盖风险辨识、隐患排查、应急管理、事故报告与环保合规。",
    "应急预案": "应急预案是针对可能发生的突发事件预先制定的处置方案，包括组织体系、预警、响应分级、处置措施、保障与演练。",
    "隐患排查": "隐患排查是系统识别生产经营中不安全状态/行为的过程，通常按计划开展检查、登记、整改、验收闭环管理。",
    "设备点检": "设备点检是按标准对设备进行定点、定期检查，记录运行状态与异常，及时安排维修，保证设备完好率。",
    "印尼OSS": "印尼 OSS（Online Single Submission）是印尼的投资/经营许可在线系统，涉及营业准证、Location、环境许可等合规事项。",
    "AMDAL": "AMDAL 是印尼的环境影响评价制度，重大项目开工前需完成环境影响评估并取得批准。",
    "PPN": "PPN 是印尼增值税（Pajak Pertambahan Nilai），标准税率与进项抵扣需按印尼税法执行。",
    "PPh": "PPh 是印尼所得税（Pajak Penghasilan），包括企业所得税（PPh Badan）与代扣代缴（PPh 21/23/26 等）。",
    "关务": "关务指进出口报关、保税、原产地证、关税等事务，需符合印尼海关规定并保留单证。",
    "KRI": "KRI（关键风险指标）是用于监控重大风险变化的量化指标，设置阈值与预警，定期报告。",
    "尽职调查": "尽职调查是在交易/合作前对对方主体资格、资信、合规、诉讼等进行的调查核实，用于风险决策。",
    "举报": "举报是员工或外部人员对违规违纪行为的反映渠道，应建立受理、核查、反馈、保护举报人的机制。",
    "整改": "整改是针对审计/检查发现的问题制定措施并落实、验证、销号的过程，需明确责任人与期限。",
    "光芯片": "光芯片（光子芯片/硅光芯片）是用光信号而不是电信号完成传输、调制、探测等功能的芯片；材料通常是硅（硅光）或 III-V 族化合物（InP/GaAs），用于光模块、数据中心光互连、CPO 等。它不是“用光供能”，手机里也基本没有。",
    "光模块": "光模块是光电转换器件：把电信号转成光信号经光纤传输，再把光信号转回电信号；由激光器、探测器、调制器、驱动芯片等组成，是数据中心和通信网络的关键部件。",
    "硅光": "硅光（Silicon Photonics）是在硅基衬底上集成光波导、调制器、探测器等光器件的技术，用于高速光互连和光模块，可与 CMOS 工艺兼容。",
    "半导体": "半导体是导电性介于导体和绝缘体之间的材料（如硅、锗、GaN、SiC），是芯片和各类电子/光电器件的基础。",
    "芯片": "芯片（集成电路）是在半导体晶圆上制造、再封装形成的微型电路，用来完成计算、存储、通信等功能；按功能可分为逻辑、存储、模拟、光芯片等。",
    "晶圆": "晶圆是制造芯片的硅片基板，常见 8 英寸/12 英寸，芯片在晶圆上批量制造后再切割、封装。",
    "CPO": "CPO（Co-Packaged Optics，共封装光学）是把光模块/光引擎与交换芯片共同封装，缩短电互连距离、降低功耗，用于高速数据中心交换机。",
    "光互连": "光互连是用光纤/光波导代替铜线传输数据，带宽高、损耗低、抗电磁干扰，常用于数据中心服务器之间和芯片间高速连接。",
    "数据中心": "数据中心是集中放置服务器、网络和存储设备并提供算力/存储服务的设施，关键指标包括算力、网络带宽、PUE（能效）。",
    "GPU": "GPU（图形处理器）是并行计算芯片，除图形渲染外广泛用于深度学习训练/推理；关键指标有显存容量、带宽、算力（FP16/BF16）和互联带宽。",
    "显存": "显存（GPU 内存）是 GPU 上用于存放模型权重、激活和中间结果的高速内存；容量和带宽决定能跑多大模型、多长上下文。",
    "大模型": "大模型通常指参数量大、在海量语料上预训练的语言/多模态模型，能力来自预训练 + 指令微调/对齐，存在幻觉与知识时效性局限。",
    "Transformer": "Transformer 是基于自注意力（self-attention）的神经网络架构，是当前大语言模型的主流结构，核心组件包括多头注意力、前馈网络、残差与归一化。",
    "token": "token 是模型处理文本的基本单位（词/子词/字），分词器把文本切成 token 再映射成向量；上下文长度、计费通常按 token 计。",
    "预训练": "预训练是在大规模无标注语料上训练模型通用能力（语言建模）的阶段，之后再通过指令微调、对齐等后训练适配具体任务。",
    "微调": "微调是在预训练模型基础上用任务数据继续训练（全参或 LoRA 等参数高效方法），使模型适配特定领域或指令格式。",
    "RAG": "RAG（检索增强生成）是先检索资料库再把命中内容拼进提示词让模型依据资料回答，可降低幻觉、支持引用与更新知识。",
    "幻觉": "幻觉指模型生成看似合理但与事实/资料不符的内容；常用 RAG、引用核对、拒答闸门和评测来降低。",
    "MoE": "MoE（混合专家）是把前馈层拆成多个专家、按 token 路由激活其中一部分的架构，可在相同计算量下扩大参数量。",
    "AGI": "AGI（通用人工智能）指能在广泛任务上达到或超过人类水平的通用智能，目前仍是研究目标，没有公认已实现的定义与判据。",
    "A800": "NVIDIA A800 是英伟达面向中国市场的数据中心 GPU（A100 的受限版），80GB HBM2e 显存，NVLink 互联带宽受限；常用于大模型训练/推理。它不是手机，也与苹果无关。",
    "A100": "NVIDIA A100 是英伟达 2020 年发布的数据中心 GPU（Ampere 架构），40/80GB HBM2e 显存，支持 NVLink，广泛用于深度学习训练与推理。",
    "H100": "NVIDIA H100 是英伟达 Hopper 架构数据中心 GPU，支持 FP8、Transformer 引擎和 NVLink，用于大模型训练/推理，显存 80GB HBM3。",
    "H800": "NVIDIA H800 是英伟达面向中国市场的 Hopper 架构数据中心 GPU（H100 的互联受限版），80GB HBM3，用于大模型训练。",
    "英伟达": "英伟达（NVIDIA）是美国半导体公司，主营 GPU、AI 加速卡、数据中心与游戏显卡，代表产品有 A100/A800/H100/H800/RTX 系列。",
    "显卡": "显卡（GPU 卡）是负责图形渲染与并行计算的板卡，由 GPU 芯片、显存、供电与散热组成；AI 训练常用数据中心级 GPU（如 A800/H800）。",
    "CUDA": "CUDA 是英伟达的 GPU 并行计算平台与编程模型，深度学习框架（PyTorch 等）通过 CUDA 调用 GPU 算力。",
    "NVLink": "NVLink 是英伟达 GPU 之间的高速互联总线，用于多卡通信；部分出口型号会限制 NVLink 带宽。",
    "服务器": "服务器是提供计算、存储、网络服务的高性能计算机，数据中心里通常按机架部署，AI 训练服务器会配多张 GPU。",
    "光刻机": "光刻机是把电路图形曝光到晶圆上的半导体制造核心设备，先进制程依赖 EUV 光刻机（ASML 等）。",
    "哈利波特": "《哈利·波特》是 J.K. 罗琳的奇幻小说系列（1997–2007，共 7 部），讲霍格沃茨魔法学校学生哈利·波特与伏地魔对抗的成长故事，后被改编为电影。",
    "修仙小说": "修仙小说是中国网络文学的一大类型：主角通过修炼（炼气、筑基、金丹、元婴等境界）提升实力、追求长生或成仙，常见元素有门派、丹药、法宝、渡劫。",
    "小说": "小说是以叙事为主、塑造人物与情节的文学体裁，分长篇/中篇/短篇；网络小说常见类型有玄幻、仙侠、都市、历史等。",
}


def tokenize(s: str) -> list:
    return [w for w in jieba.lcut(s) if len(w.strip()) > 1 or (w and CN.match(w[0]))]


def split_text(t: str):
    t = re.sub(r"[ \t\u3000]+", " ", (t or "").replace("\xa0", " ")).strip()
    if not t:
        return []
    out, buf = [], ""
    for seg in re.split(r"(?<=[。；！？\n])", t):
        seg = seg.strip()
        if not seg:
            continue
        if buf and len(buf) + len(seg) > MAX_CHUNK:
            out.append(buf)
            buf = seg
        else:
            buf += seg
    if buf.strip():
        out.append(buf)
    return [x for x in out if len(x) >= MIN_CHUNK]


def main() -> None:
    chunks = []
    df = collections.Counter()
    total_len = 0

    con = sqlite3.connect(str(DB))
    cur = con.cursor()
    q = ("select d.title, d.doc_type, c.page_no, c.content from documents d "
         "join doc_chunks c on c.doc_id = d.id "
         f"where d.doc_type in ({','.join('?' * len(DOC_TYPES))}) order by d.id, c.seq")
    rows = list(cur.execute(q, DOC_TYPES))
    print("hub chunks", len(rows))
    per_doc = collections.Counter()
    for title, dtype, page, content in rows:
        title = (title or "").strip()[:60]
        if not title:
            continue
        for piece in split_text(content):
            article = f" 第{page}页" if page else ""
            toks = tokenize(piece)
            if len(toks) < 5:
                continue
            chunks.append({"doc": title, "article": article, "text": piece, "tokens": toks,
                           "kind": dtype})
            total_len += len(toks)
            for w in set(toks):
                df[w] += 1
        per_doc[title] += 1
    print("hub docs", len(per_doc), "chunks", len(chunks))

    # 术语表
    for term, definition in GLOSSARY.items():
        toks = tokenize(term + " " + definition)
        chunks.append({"doc": "术语表", "article": f" {term}", "text": f"{term}：{definition}", "tokens": toks,
                       "kind": "glossary"})
        total_len += len(toks)
        for w in set(toks):
            df[w] += 1
    print("glossary", len(GLOSSARY))

    # 旧索引条款（保留引用粒度；按 text[:40] 去重）
    if OUT.exists() and not OLD.exists():
        OLD.write_bytes(OUT.read_bytes())
        print("backup old ->", OLD.name)
    old = OLD if OLD.exists() else None
    added_old = 0
    if old:
        try:
            d = json.loads(gzip.decompress(old.read_bytes()).decode("utf-8"))
            seen = {c["text"][:40] for c in chunks}
            for c in d.get("chunks", []):
                if c["text"][:40] in seen:
                    continue
                seen.add(c["text"][:40])
                toks = tokenize(c["text"])
                if len(toks) < 5:
                    continue
                chunks.append({"doc": c.get("doc", ""), "article": c.get("article", ""),
                               "text": c["text"], "tokens": toks, "kind": "old"})
                total_len += len(toks)
                for w in set(toks):
                    df[w] += 1
                added_old += 1
        except Exception as e:  # noqa: BLE001
            print("old index skip", e)
    print("old chunks kept", added_old)

    data = {"n": len(chunks), "avgdl": total_len / max(1, len(chunks)),
            "df": dict(df), "chunks": chunks}
    with gzip.open(OUT, "wt", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"DONE chunks={data['n']} avgdl={data['avgdl']:.1f} df={len(data['df'])} "
          f"size={OUT.stat().st_size/1e6:.1f}MB")


if __name__ == "__main__":
    main()
