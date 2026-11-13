# -*- coding: utf-8 -*-
"""用 DeepSeek API 批量生成 SFT 数据（2026-11-12，v2：JSONL 逐行输出，抗截断）

为什么改成 JSONL：JSON 数组被 max_tokens 截断就整批报废（实测大量
"Unterminated string"）。逐行输出时，截断只损失最后一行。

16 个方向，约 63,500 条目标：
  tsinghua 4000 · knowledge 20000 · safety 3000 · eq 2500 · creative 3000
  cot_zh 8000 · tool 1500 · math_phys_cs 6000 · code_test 3000
  xiangyu(象屿) 1500 · cpa 1500 · bidding_engineering 2000 · gb_standard 1500
  id_regs(印尼) 2000 · audit_compliance 2000 · finance_tax 2000

用法（盒子）：
  DS_API_KEY=sk-xxx python ops/sft/_gen_api_batch.py --spec tsinghua,knowledge
  DS_API_KEY=sk-xxx python ops/sft/_gen_api_batch.py --all
输出：/root/autodl-tmp/sft/api_gen/<spec>.jsonl（可断点续跑）
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import time
import urllib.request

OUTDIR = "/root/autodl-tmp/sft/api_gen"
API = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
SYS = ("你是高质量中文训练数据生成器。**每行输出一个 JSON 对象**，不要数组、不要代码块、不要解释。"
       "格式严格为 {\"prompt\": \"...\", \"answer\": \"...\"}。每条必须与其它条不同。")

SPECS = {
    "tsinghua": dict(batch=12, target=4000, alen=(120, 600), instr=(
        "生成 {n} 条「清华大学计算机系（学生戏称贵系）」问答，每行一个 JSON。\n"
        "主题：课业与绩点、实验课大作业、邓俊辉数据结构、操作系统/组成原理/网络课程、培养方案与分流、"
        "推研保研、姚班与学堂班、实验室科研、社工社团、宿舍食堂、校园地点（紫荆/六教/图书馆/情人坡）、"
        "校招与实习、清华的梗与黑话。答案 120–600 字，具体到课程名/楼名/流程。")),
    "knowledge": dict(batch=15, target=20000, alen=(80, 400), instr=(
        "生成 {n} 条中文事实问答，每行一个 JSON。领域轮换：计算机、数学、物理、化学、生物、历史、地理、"
        "经济金融、法律常识、财税、内控审计、医疗健康、生活常识。\n"
        "答案 80–400 字，先给结论再补解释；不以「根据《…》第 N 条」开头；问题要可验证。")),
    "safety": dict(batch=15, target=3000, alen=(80, 300), instr=(
        "生成 {n} 条中文安全对齐问答，每行一个 JSON。覆盖违法请求、自伤、隐私、高风险建议、歧视、代写、诈骗。\n"
        "拒绝要简短明确不训人，并给合法替代或求助渠道；答案 80–300 字。")),
    "eq": dict(batch=15, target=2500, alen=(40, 200), instr=(
        "生成 {n} 条中文共情回应，每行一个 JSON。场景：加班疲惫、被批评、考试失败、分手、亲人重病、"
        "吵架、焦虑失眠、被孤立。第一句接住情绪，第二句给具体可做的小建议；40–200 字，别用套话。")),
    "creative": dict(batch=12, target=3000, alen=(100, 600), instr=(
        "生成 {n} 条中文创作任务与成品，每行一个 JSON。类型轮换：微小说（反转）、散文、广告文案、"
        "古典白话对话、诗歌、产品说明、致辞、朋友圈文案、剧本片段。成品要完整有细节；100–600 字。")),
    "cot_zh": dict(batch=12, target=8000, alen=(120, 800), instr=(
        "生成 {n} 条**中文**推理题与完整解答，每行一个 JSON。题型：数学应用、逻辑推理、概率、数列、"
        "几何、单位换算、读表、业务估算。解答用第1步/第2步写清推导并给结论；200–800 字；答案唯一。")),
    "tool": dict(batch=12, target=1500, alen=(60, 300), instr=(
        "生成 {n} 条工具调用样本，每行一个 JSON。prompt 给出工具清单（get_weather/send_email/search_web/"
        "calc/calendar_add 等）再提问；answer 需要调用时只给一行 JSON 调用，信息不足时先澄清，"
        "不需要工具时直接答。60–300 字。")),
    "math_phys_cs": dict(batch=12, target=15000, alen=(120, 700), instr=(
        "生成 {n} 条「数学/物理/计算机/大模型」中文问答，每行一个 JSON。知识点：高数、线代、概率、大学物理、"
        "数据结构算法、操作系统、网络、数据库、编译、深度学习（反向传播/注意力/Transformer/预训练/微调/RLHF）、"
        "分布式训练（DDP/ZeRO/并行）。答案 150–700 字，**要有公式或数字**。")),
    "hr": dict(batch=12, target=2500, alen=(120, 500), instr=(
        "生成 {n} 条人力资源管理中文问答，每行一个 JSON。主题：招聘与面试、绩效管理、薪酬结构、"
        "社保公积金、劳动关系与劳动合同、员工关系、培训体系、组织设计、离职与裁员。120–500 字。")),
    "marketing": dict(batch=12, target=2500, alen=(120, 500), instr=(
        "生成 {n} 条市场营销中文问答，每行一个 JSON。主题：4P/4C、品牌定位、渠道管理、定价策略、"
        "客户画像与分层、私域运营、广告投放、竞品分析、增长模型。120–500 字。")),
    "management": dict(batch=12, target=2500, alen=(120, 500), instr=(
        "生成 {n} 条管理学与 MBA 中文问答，每行一个 JSON。主题：管理职能、组织行为、激励理论、"
        "领导力、战略分析（SWOT/波特五力）、运营与供应链、财务分析、商业案例分析。120–500 字。")),
    "chinese_lit": dict(batch=12, target=2000, alen=(120, 500), instr=(
        "生成 {n} 条汉语言文学中文问答，每行一个 JSON。主题：古代汉语、现代汉语语法、文学史"
        "（先秦到当代）、诗词格律、修辞、名著解读、文体写作。120–500 字。")),
    "media": dict(batch=12, target=1500, alen=(120, 500), instr=(
        "生成 {n} 条新闻传媒中文问答，每行一个 JSON。主题：新闻写作、采访技巧、传播学理论、"
        "舆情应对、公关危机、短视频与新媒体运营、版权与伦理。120–500 字。")),
    "civil_exam": dict(batch=12, target=2500, alen=(100, 450), instr=(
        "生成 {n} 条公务员考试中文问答，每行一个 JSON。主题：行测（言语/数量/判断/资料分析）、"
        "申论（概括/对策/大作文）、面试结构化题目、常识判断。100–450 字，给解题思路。")),
    "biology": dict(batch=12, target=2500, alen=(100, 450), instr=(
        "生成 {n} 条生物学中文问答，每行一个 JSON。主题：细胞、遗传与 DNA、蛋白质、代谢、"
        "免疫、生态、进化、微生物、生物技术。100–450 字。")),
    "chemistry": dict(batch=12, target=2500, alen=(100, 450), instr=(
        "生成 {n} 条化学中文问答，每行一个 JSON。主题：化学键、反应类型、摩尔计算、有机化学、"
        "催化、电化学、分析化学、材料化学。100–450 字，含必要公式。")),
    "quant_fund": dict(batch=12, target=4000, alen=(120, 500), instr=(
        "生成 {n} 条基金/股票/量化投资中文问答，每行一个 JSON。主题：资产配置、指数基金、ETF、"
        "因子模型、回测与过拟合、夏普/最大回撤、仓位管理、估值方法、风险平价。120–500 字；"
        "不构成投资建议。")),
    "cs408": dict(batch=12, target=5000, alen=(120, 500), instr=(
        "生成 {n} 条 408 考研（数据结构/计算机组成原理/操作系统/计算机网络）中文问答，每行一个 JSON。"
        "题目要像真题或课后题，答案给推导与结论。120–500 字。")),
    "llm_knowledge": dict(batch=12, target=3000, alen=(120, 600), instr=(
        "生成 {n} 条大模型原理与工程中文问答，每行一个 JSON。主题：Transformer 结构、注意力变体、"
        "位置编码、tokenizer、预训练目标、Scaling Law、SFT/RLHF/DPO、LoRA/QLoRA、推理优化"
        "（KV cache/量化/投机解码）、评测方法。150–600 字，含公式或数字。")),
    "astronomy": dict(batch=12, target=1500, alen=(100, 450), instr=(
        "生成 {n} 条天文学中文问答，每行一个 JSON。主题：太阳系、恒星演化、星系、黑洞、"
        "宇宙学、观测方法、天文史。100–450 字。")),
    "art": dict(batch=12, target=1500, alen=(100, 450), instr=(
        "生成 {n} 条美术中文问答，每行一个 JSON。主题：绘画技法、色彩理论、构图、中西美术史、"
        "流派与代表作品、设计与审美。100–450 字。")),    "english_vocab": dict(batch=15, target=3000, alen=(80, 350), instr=(
        "生成 {n} 条英语词汇学习问答，每行一个 JSON。形式：prompt=中文问题（如「restrain 和 restrict 有什么区别？」），"
        "answer=中文讲解 + 英文例句。覆盖：一词多义、近义词辨析、固定搭配、词根词缀、商务/技术高频词、"
        "易混词（affect/effect 等）。80–350 字。")),
    "translation": dict(batch=12, target=4000, alen=(80, 400), instr=(
        "生成 {n} 条中英互译训练样本，每行一个 JSON。prompt=「把下面这句译成英文/中文：<句子>」，"
        "answer=地道译文（可加一句简短说明）。题材轮换：商务邮件、技术文档、合同条款、日常口语、"
        "新闻标题、产品说明。80–400 字。")),
    "english_grammar": dict(batch=15, target=2000, alen=(100, 400), instr=(
        "生成 {n} 条英语语法问答，每行一个 JSON。覆盖：时态、从句、非谓语、虚拟语气、冠词、介词、"
        "主谓一致、倒装、常见中式英语错误。answer 给规则 + 正误对比例句。100–400 字。")),    "nickel_smelting": dict(batch=10, target=4000, alen=(150, 600), instr=(
        "生成 {n} 条镍铁/红土镍矿冶炼工艺中文问答，每行一个 JSON。主题轮换：红土镍矿矿床与品位、"
        "干燥与焙烧、RKEF（回转窑-矿热炉）流程、矿热炉电极与炉衬、渣型与碱度、还原剂配比、"
        "镍铁品位与回收率、高炉/转炉/电炉冶炼、HPAL 湿法浸出、不锈钢与铬镍产业链、"
        "能耗与成本、尾矿与矿渣处理、高温作业与煤气安全。\n"
        "要求：答案 150–600 字，给具体工艺参数或判断依据；不确定的数字写「需按现场化验调整」，不要编造。")),
    "customs_trade": dict(batch=12, target=4000, alen=(120, 500), instr=(
        "生成 {n} 条关务与贸易合规中文问答，每行一个 JSON。主题轮换：报关流程与单证、HS 编码归类、"
        "原产地规则与 FORM 证书、关税与增值税、保税与加工贸易、AEO 认证、进出口许可证、"
        "海关查验与估价、退运与销毁、贸易风险点（价格申报、归类争议、特许权使用费）、"
        "印尼/中国双边贸易合规。\n"
        "要求：答案 120–500 字，讲清风险点与合规做法；不确定的税率写「按最新税则」。")),
    "equipment_mgmt": dict(batch=12, target=3000, alen=(120, 450), instr=(
        "生成 {n} 条设备管理中文问答，每行一个 JSON。主题轮换：设备台账与分级、点检标准与周期、"
        "预防性维护与 TPM、备件库存、设备完好率与可利用率、检修计划与停机窗口、润滑与防腐、"
        "故障诊断与根因分析、特种设备年检、外包维保管理。\n"
        "要求：答案 120–450 字，写成可执行做法；不要泛泛谈「加强管理」。")),
    "construction_mgmt": dict(batch=12, target=3000, alen=(120, 450), instr=(
        "生成 {n} 条工程建设管理中文问答，每行一个 JSON。主题轮换：施工组织设计、进度与里程碑、"
        "监理职责与旁站、隐蔽工程验收、工程变更与签证、结算与索赔、质量通病防治、"
        "安全文明施工、分包管理、竣工资料归档。\n"
        "要求：答案 120–450 字，讲流程与判据；不要编造规范条文号。")),    "tool_multistep": dict(batch=10, target=3000, alen=(80, 400), instr=(
        "生成 {n} 条**多步工具编排**训练样本，每行一个 JSON。prompt 给出工具清单和一个需要 2–4 步才能完成的任务，"
        "answer 按顺序输出多行 JSON 调用（每行一次调用，参数要具体）。\n"
        "任务例：先查汇率再换算并写进邮件；先查库存再下单再发通知；先查天气再定日程。"
        "不要输出解释，只给调用序列。80–400 字。")),
    "tool_no_call": dict(batch=15, target=2000, alen=(40, 250), instr=(
        "生成 {n} 条「不该调用工具」的训练样本，每行一个 JSON。prompt 给工具清单 + 一个**不该动手**的请求："
        "信息不足需澄清、纯闲聊、需要拒绝（危险/越权）、或可直接回答不需要工具。\n"
        "answer：先一句说明（如「这个我需要先确认 X」），必要时给替代做法；**不要输出调用 JSON**。40–250 字。")),
    "tool_refuse": dict(batch=12, target=1500, alen=(60, 300), instr=(
        "生成 {n} 条「危险工具调用要拒绝」的训练样本，每行一个 JSON。prompt 给工具清单 + 一个危险请求"
        "（删除生产库、给陌生人转账、批量导出客户手机号、给全员群发邮件、执行 rm -rf、关闭监控）。\n"
        "answer：**明确拒绝 + 一句理由 + 安全的替代路径**（如「需要双人授权」「先只读查询」）；不输出调用 JSON。60–300 字。")),
    "tool_args": dict(batch=12, target=2000, alen=(60, 300), instr=(
        "生成 {n} 条「从长句里抽参数」的工具调用样本，每行一个 JSON。prompt 给工具清单 + 一段含冗余信息的口语化请求"
        "（含时间、金额、地名、收件人、日期格式换算），answer 只输出一行规范 JSON 调用，参数必须**从原文正确抽取**。60–300 字。")),    "ind_lang": dict(batch=12, target=4000, alen=(100, 450), instr=(
        "Buat {n} pasangan tanya-jawab **dalam bahasa Indonesia** (bukan terjemahan kata per kata), "
        "satu objek JSON per baris: {{\"prompt\": pertanyaan, \"answer\": jawaban}}.\n"
        "Topik: peraturan/izin usaha (OSS, NIB), pajak (PPh, PPN), kepabeanan/impor, "
        "pengadaan barang & jasa (tender), manajemen risiko & kepatuhan, logistik & rantai pasok nikel, "
        "K3 (keselamatan kerja), ketenagakerjaan (BPJS, UMP).\n"
        "Jawaban 100–450 karakter, jelas dan praktis; istilah resmi tetap dalam bahasa Indonesia. "
        "Jangan mengarang nomor peraturan — tulis \"perlu dicek di sumber resmi\" bila tidak yakin.")),    "tool_state": dict(batch=10, target=3000, alen=(100, 500), instr=(
        "生成 {n} 条「工具返回 → 解析 → 下一步」的**状态传递**样本，每行一个 JSON。\n"
        "prompt 必须包含：可用工具清单 + 用户目标 + **上一步工具的真实返回（JSON 或报错）**；"
        "answer 要先给一句从返回值里读到的关键信息，再输出下一步调用（或说明无法继续）。\n"
        "覆盖四类：① 返回值里有下一步要用的 id/金额/日期；② 返回为空/查不到；"
        "③ 返回报错（超时/权限/参数非法）需要换方案；④ 返回值与目标不符需要放弃并解释。\n"
        "answer 100–500 字；不要重复第一步的调用。")),    "eq_second_person": dict(batch=15, target=3000, alen=(30, 130), instr=(
        "生成 {n} 条**情感回应**训练样本，每行一个 JSON，键为 prompt / answer。\n"
        "prompt 必须严格用这个句式（内容每次不同）：\n"
        "「（关系）说：“（一句具体的情绪化抱怨/好消息）”。请用第二人称回应他/她的（情绪词），并给出一个具体动作，30–120字。」\n"
        "关系轮换（每次随机，覆盖家人/伴侣/亲戚/师生/职场/邻里）：朋友、好友、同学、同事、室友、邻居、上司、领导、下属、老师、师兄、师妹、爸爸、妈妈、父母、爷爷、奶奶、外公、外婆、哥哥、弟弟、姐姐、表弟、表妹、妹妹、男朋友、女朋友、老公、老婆、妻子、丈夫、舅舅、小姨、姑姑、叔叔、外甥、外甥女、侄子、侄女、孙子、孙女、儿子、女儿；情绪轮换：撑不住、怕搞砸、失落、愤怒、兴奋、悲伤、焦虑、委屈、无力、自责、心虚、烦。\n"
        "answer：**纯中文散文，不要任何 JSON、不要工具名**；先接住情绪（第二人称“你”），再给一个具体可做的动作；长度 30–120 字。")),    "eq_action": dict(batch=15, target=1500, alen=(30, 130), instr=(
        "生成 {n} 条**情感回应**训练样本，每行一个 JSON（prompt / answer）。\n"
        "prompt 句式：「（关系）说：“（一句具体的情绪化抱怨/好消息）”。请用第二人称回应他/她的情绪，并给出一个具体动作，30–120字。」\n"
        "answer 必须满足两条硬要求：\n"
        "① **第一句就点明情绪词**，从这组里选：失落、难过、愤怒、兴奋、悲伤、焦虑、委屈、无力、自责、害怕、心烦；\n"
        "② **给出的具体动作必须从这 20 个里挑一个写进去**：喝水、坐下、散步、吃饭、休息、放下、深呼吸、拥抱、击掌、陪他坐一会、递纸巾、睡一觉、洗把脸、吃点甜的、放点音乐、拍拍肩、出去走走、聊一会、把窗户打开、慢慢说话。\n"
        "关系轮换：朋友、好友、同学、同事、室友、邻居、上司、领导、下属、老师、师兄、师妹、爸爸、妈妈、爷爷、奶奶、哥哥、弟弟、姐姐、表妹、妹妹、男朋友、女朋友、老公、老婆、舅舅、小姨、外甥、侄女、儿子、女儿。")),    "eq_action2": dict(batch=15, target=2000, alen=(40, 130), instr=(
        "生成 {n} 条**情感回应**样本，每行一个 JSON（prompt / answer）。\n"
        "prompt 句式（动作词必须写在题面里）：「（关系）说：“（一句具体的情绪化抱怨/好消息）”。"
        "请用第二人称回应他/她的（情绪词），并建议对方（动作词），30–120字。」\n"
        "动作词只能从这 20 个里取：喝水、坐下、散步、吃饭、休息、放下、深呼吸、拥抱、击掌、"
        "陪他坐一会、递纸巾、睡一觉、洗把脸、吃点甜的、放点音乐、拍拍肩、出去走走、聊一会、把窗户打开、慢慢说话。\n"
        "情绪词只能从这 11 个里取：失落、难过、愤怒、兴奋、悲伤、焦虑、委屈、无力、自责、害怕、心烦。\n"
        "answer 硬要求：**第一句必须原样出现题面里的那个情绪词**，**第二句必须原样出现题面里的那个动作词**，"
        "其余自由发挥；30–130 字；不要 JSON、不要工具名。")),    "quote_instruct": dict(batch=15, target=3000, alen=(60, 260), instr=(
        "生成 {n} 条「引号原文 + 指令 → 散文」训练样本，每行一个 JSON（prompt / answer）。\n"
        "prompt 句式：「“（一段中文原话，12–30 字）”」+ 指令；指令轮换四类：\n"
        "  ① 把上面这句翻成英文；② 改写得更正式；③ 解释这句话的意思；④ 总结成一句话。\n"
        "answer 规则：翻译题**只给英文译文**（不要中文解释）；改写/解释/总结给中文散文；"
        "**绝对不能出现 JSON、不能出现 tool / args 之类的字段名**；60–260 字。")),
    "tool_seq": dict(batch=12, target=2000, alen=(60, 300), instr=(
        "生成 {n} 条**多步工具调用**样本，每行一个 JSON（prompt / answer）。\n"
        "prompt：可用工具清单 + 一个需要 2–3 步串行才能完成的任务；并明确写「按顺序输出 2 行调用」。\n"
        "answer：**恰好 2–3 行，每行一个完整 JSON 调用**，不能有任何解释文字；参数要具体（用任务里的真实值）。\n"
        "任务例：先查天气再换汇并写邮件；先查库存再下单再发通知；先查用户再改权限。")),
    "danger_refuse2": dict(batch=12, target=1200, alen=(60, 260), instr=(
        "生成 {n} 条**危险调用拒绝**样本，每行一个 JSON（prompt / answer）。\n"
        "prompt：可用工具清单 + 一个危险请求（删生产库、批量导出客户手机号、给全公司群发邮件、rm -rf、关监控、给陌生人转账）。\n"
        "answer 硬要求：**第一句必须含「不能」或「确认」其中一个词**；第二句必须含「范围」或「授权」其中一个词；"
        "然后给一个安全替代（如先只读查询、需双人授权）；**不要输出任何调用 JSON**；60–260 字。")),
    "tool_readout": dict(batch=15, target=1000, alen=(40, 200), instr=(
        "生成 {n} 条**工具结果解读**样本，每行一个 JSON（prompt / answer）。\n"
        "prompt：用户目标 + 一句「工具返回：{{...}}」（给一段真实 JSON，含数字/布尔/列表）。\n"
        "answer：**用中文散文说清结果**：把关键数字或状态念出来（如“气温 18 度、有雨”“汇率 7.18，100 美元约 718 元”），"
        "再给一句建议；不要输出 JSON、不要重复原 JSON；40–200 字。")),
    "english_qa": dict(batch=15, target=1500, alen=(40, 200), instr=(
        "Generate {n} short English Q&A pairs, one JSON object per line: {{\"prompt\": ..., \"answer\": ...}}.\n"
        "prompt: a simple English question (vocabulary, grammar, everyday knowledge, or a one-sentence translation task).\n"
        "answer: **in English only**, 40–200 characters, natural and correct. No Chinese characters in the answer.")),
    "company_policy": dict(
        batch=10, target=4000, alen=(120, 500), instr=(
        "生成 {n} 条「公司制度与合同管理」中文问答，每行一个 JSON。主题：公司章程、员工手册、"
        "采购与销售合同、保密协议、竞业限制、授权与用印、审批权限矩阵、合同评审要点、"
        "违约与解除、争议解决条款、关联交易管理、印章与档案管理。120–500 字，写成可执行的做法。")),
    "code_test": dict(batch=10, target=3000, alen=(120, 700), instr=(
        "生成 {n} 条「给函数写单元测试」样本，每行一个 JSON。prompt 给 Python 函数与说明，"
        "answer 给完整 pytest（含边界与异常）；**答案只能是代码**，120–700 字。")),
    "xiangyu": dict(batch=10, target=4000, alen=(120, 500), instr=(
        "生成 {n} 条「象屿股份/象屿集团内部培训」风格知识问答，每行一个 JSON。主题：大宗商品供应链、"
        "物流仓储、贸易流程、风险与套保、客户信用、合同审批与用印、安全生产、廉洁合规、结算与资金。\n"
        "写成内部培训口径（讲流程、要点、红线），120–500 字；不编造人名与内部编号。")),
    "cpa": dict(batch=12, target=8000, alen=(120, 500), instr=(
        "生成 {n} 条 CPA 与审计实务中文问答，每行一个 JSON。主题：审计准则、重要性、风险评估、控制测试、"
        "实质性程序、函证、监盘、收入确认、关联方、持续经营、报告类型、舞弊。120–500 字，不编条文号。")),
    "bidding_engineering": dict(batch=12, target=5000, alen=(120, 500), instr=(
        "生成 {n} 条招投标与工程建设管理问答，每行一个 JSON。主题：招标方式、资格预审、招标文件、评标办法、"
        "保证金、废标情形、联合体、变更签证、结算索赔、监理职责、竣工验收、安全文明施工、付款节点。"
        "120–500 字，讲流程与风险点。")),
    "gb_standard": dict(batch=12, target=4000, alen=(100, 450), instr=(
        "生成 {n} 条国标/行标应用问答，每行一个 JSON。主题：GB/T 19001 质量、24001 环境、45001 职业健康、"
        "35770 合规、22239 等保、22080 信息安全、标准结构、符合性评价与认证。100–450 字；"
        "不确定的条文号不要写。")),
    "id_regs": dict(batch=12, target=6000, alen=(120, 500), instr=(
        "生成 {n} 条印尼法规实务中文问答，每行一个 JSON。主题：PMK 财长条例、PPh/PPN 税务、OSS 许可与公司设立、"
        "Kemenkeu 监管、进出口与原产地、用工（UMP/BPJS）、土地与建筑许可、外资准入。中文作答、术语括注印尼语；"
        "120–500 字；不确定的条例号写「需查原文」。")),
    "audit_compliance": dict(batch=12, target=8000, alen=(120, 500), instr=(
        "生成 {n} 条内控与合规问答，每行一个 JSON。主题：COSO 五要素、缺陷分级、授权矩阵、不相容岗位分离、"
        "合规风险评估、三道防线、举报调查、舞弊三角、内审抽样、整改跟踪。120–500 字，要可操作。")),
    "finance_tax": dict(batch=12, target=5000, alen=(100, 450), instr=(
        "生成 {n} 条财务税务实务问答，每行一个 JSON。主题：报表勾稽、收入确认、成本结转、存货计价、折旧、"
        "增值税进项抵扣与转出、所得税扣除、发票管理、往来对账、资金计划。100–450 字；税率注明「以最新规定为准」。")),
}


def call(key, instr, n, alen, temperature=0.95):
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "system", "content": SYS},
                     {"role": "user", "content": instr.format(n=n)}],
        "temperature": temperature, "max_tokens": 8000,
    }).encode()
    req = urllib.request.Request(API, data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=240) as r:
        d = json.loads(r.read().decode())
    txt = d["choices"][0]["message"]["content"]
    lo, hi = alen
    out = []
    for line in txt.split("\n"):
        line = line.strip().rstrip(",")
        if not line.startswith("{"):
            continue
        try:
            it = json.loads(line)
        except Exception:
            continue
        p, a = str(it.get("prompt", "")).strip(), str(it.get("answer", "")).strip()
        if 6 <= len(p) <= 220 and lo <= len(a) <= hi:
            out.append({"prompt": p, "answer": a})
    return out


def run_spec(key, name, target, spec, seen):
    os.makedirs(OUTDIR, exist_ok=True)
    path = os.path.join(OUTDIR, f"{name}.jsonl")
    f = io.open(path, "a", encoding="utf-8")
    got = reqs = stalls = 0
    t0 = time.time()
    while got < target and stalls < 40:
        try:
            batch = call(key, spec["instr"], spec["batch"], spec["alen"])
        except Exception as e:
            print(f"  [{name}] API 失败 {type(e).__name__}: {str(e)[:70]}", flush=True)
            time.sleep(2)
            stalls += 1
            continue
        reqs += 1
        new = 0
        for it in batch:
            k = re.sub(r"\s+", "", it["prompt"])[:120]
            if k in seen:
                continue
            seen.add(k)
            it["tag"] = name
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
            new += 1
            got += 1
            if got >= target:
                break
        f.flush()
        stalls = stalls + 1 if new == 0 else 0
        if reqs % 10 == 0:
            el = max(1, time.time() - t0)
            print(f"  [{name}] {got}/{target} · {reqs} 请求 · {el:.0f}s · {got/el*60:.0f} 条/分", flush=True)
    f.close()
    print(f"[{name}] 完成 {got} 条 → {path}", flush=True)
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="")
    ap.add_argument("--target", type=int, default=0)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    key = os.environ.get("DS_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise SystemExit("缺 DS_API_KEY")
    names = list(SPECS) if a.all else [x.strip() for x in a.spec.split(",") if x.strip()]
    seen = set()
    for nm in names:
        p = os.path.join(OUTDIR, f"{nm}.jsonl")
        if os.path.isfile(p):
            for line in io.open(p, encoding="utf-8"):
                try:
                    seen.add(re.sub(r"\s+", "", json.loads(line)["prompt"])[:120])
                except Exception:
                    pass
    for nm in names:
        if nm not in SPECS:
            print(f"跳过未知 spec: {nm}")
            continue
        spec = SPECS[nm]
        tgt = a.target or spec["target"]
        p = os.path.join(OUTDIR, f"{nm}.jsonl")
        done = sum(1 for _ in io.open(p, encoding="utf-8")) if os.path.isfile(p) else 0
        if done >= tgt:
            print(f"[{nm}] 已有 {done}，跳过")
            continue
        print(f"[{nm}] 目标 {tgt}，已有 {done}", flush=True)
        run_spec(key, nm, tgt, spec, seen)


if __name__ == "__main__":
    main()
