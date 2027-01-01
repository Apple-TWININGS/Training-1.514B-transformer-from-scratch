# CPT v2 1B pilot：配比、遗忘风险与 610-v3en 预测（2026-12-31）

- 分析时间：2026-12-31 16:57 CST（002）；对象：`cpt_v20_1b_pilot_mix_v2`（1.0B token，raw 233k base）。
- 状态：pilot 正在 002 的 1×A800 上运行；截至 16:57 约 step 233,050，12.7–12.8k tok/s，预计剩余约 21–22h（2027-01-01 14:00–16:00 CST 前后，粗估）。
- 范围：只读分析；未停训练、未写 002、未改任何既有文件；只新增本文件。
- 口径：主指标 **610-v3en**（judge v5.6+patch+key1123b）；**610-v1 只用于 V19 历史对照**，两套题不可直接横比。
- 标注：**[实测]** = 日志/答卷/score 直接读到；**[推断]** = 由实测推算；**[未找到]** = 002 与本机均未找到。

## TL;DR

1. Pilot 1B 的归一采样约：推理/数学 314.1M（31.4%）、英文 210.0M（21.0%）、中文知识/百科 228.1M（22.8%）、代码 133.8M（13.4%）、旧 replay 114.0M（11.4%）；新池都是 0.33 epoch，**不重复新数据**。
2. 相对 base 的**最终配比**（最后约 4.9B 的 fixed6：中文通用/行为 43.1%、知识 21.0%、代码 18.0%、英文 9.0%、数学 6.3%），pilot 是**数学 5.0×、英文 2.3×、知识 1.1×、代码 0.92×、中文通用/行为/文学/对话 43.1%→0**；相对 base 主配额（39.5B），代码 25.6%→16.6%（压缩），数学 7.6%→31.4%（4.2×），英文 22.3%→21.0%（持平）。**“pilot 把代码/英文都放大”不准确；相对最终 base，真正放大的是数学/英文，代码持平，被清零的是中文通用。**
3. V19 的 311 不是“知识学进去又被 SFT 忘了”：2.5B 知识 CPT 让 base 在 610-v1 从 316 掉到 **261**（-55）；掉的是 agent -19、safety -21、translation -6、creative -5、eq -3、code -2、fmt -1，**knowledge -1、reasoning 0、domain 0、English +3**（同一 judge_v5 实测）。SFT-2 只恢复到 311（+50，仍低于 raw 316 和 V5 clean 330）；SFT-4 308。
4. 311 与 334 之间还混着 **SFT 配方差**：V19 SFT-2 的 domain 76/translation 16/safety 31 vs SFT-10.2 的 84/22/35（610-v1，实测重判）；V19 CPT base 的 domain 79、knowledge 62 与 raw 63 几乎持平。**311 不能全部归因于 CPT，也不能直接用 V19 的 SFT-2 来预测 Treatment 1**；Treatment 1 用的是更强的 SFT-10.2。
5. 预测（Treatment 1 = CPT base + SFT-10.2，610-v3en）：**点估计 333/610（基线 334，基本持平）**；低/中/高情景 **322/333/344**；P10–P90 约 **320–347**；**gate 通过概率 ≈27%（20–30%；含分维闸上限约 30–35%）**，主要靠 610≥340 的高情景；分维闸的 reasoning≥35 / English≥34 很难同时满足。最可能：**持平/小幅波动（330–339 约 35%），其次小幅回落（320–329 约 28%）**，大幅涨（≥350）约 5%。GSM8K-100：**点估计 12/100（10–15）**；SFT-10.2 step1000 历史 17 只作上限参考。
6. 最大风险：**pilot 没有中文网页/行为/对话/小说的旧数据 replay，且总 replay 只有 11.4%**；V19 的真实旧 replay（old_wiki+old_core_code）有 31.0%，但几乎全是 wiki，照样没保住 agent/safety。**低 replay 不等于低风险。** 最关键动作：**在 0.5B 快照做“CPT base 610 探针 + SFT-10.2 探针”**（约 2.3–2.5h）；若 base 610-v1 <285 或 SFT 610-v3en <328，停/重建 v3（加中文通用旧数据、降 LR），而不是等 22h 跑完。

---

## 610-v3en 预测总表（Treatment 1）

> **口径提醒**：SFT-10.2 在 610-v1 与 610-v3en 上总分都为 334，但分维题集不同。610-v1 是 knowledge 67/87、reasoning 17/47、safety 35/49、agent 48/125、domain 84/140、english 19/30、translation 22/30…；610-v3en 是 knowledge 83/112、reasoning 28/82、safety 50/69、agent 48/125、english 31/50、translation 41/50…。**本预测表用 610-v3en；lead 摘要里的 knowledge 67/reasoning 17/safety 35/domain 84 是 610-v1，不能与本表混用。**

### 总分与情景

| 情景 | 概率 | 610-v3en | 相对基线 | 说明 |
|---|---:|---:|---:|---|
| 低 | 25% | **322** | -12 | CPT base 伤害 -25~-35；SFT-10.2 只恢复一部分；knowledge/translation/safety/prose 掉 |
| 中 | 50% | **333** | -1 | CPT base 伤害 -10~-20；SFT-10.2 恢复大部分；code/English 小涨抵消知识/翻译小跌 |
| 高 | 25% | **344** | +10 | CPT base 伤害 <10 或 SFT 完整恢复；reasoning/English/code 增益保住 |

- **点估计 333/610；P10–P90 约 320–347**（[推断]；情景概率也是主观先验，不是统计频率）。
- **gate 通过概率 ≈27%**（合理 20–30%；若 reasoning≥35 与 English≥34 同时实现，分维闸可再贡献约 3–5 个百分点，上限约 30–35%）：610≥340 主要对应高情景（约 25%）；分维闸（reasoning≥35、English≥34、code≥4 且 knowledge≥81、safety 不塌）单独通过概率低，因为点估计 reasoning 30、English 33（见下）。
- 结果类型概率（[推断]）：≥350 约 5%；340–349 约 20%；330–339 约 35%；320–329 约 28%；<320 约 12%。**最可能：持平/小幅波动（330–339），其次小幅回落（320–329）；明显上涨约 25%，大幅上涨约 5%。**

### 分维预测（610-v3en，答对题数 / 该维题数）

| 维度（分母） | 基线 SFT-10.2 | 点估计 | 低/中/高 | 依据摘要（详见 §3.2） |
|---|---:|---:|---|---|
| agent /125 | 48 | **45** | 44/45/46 | V19 base 39→20；SFT-10.2 强；V19 SFT-2 45；无 agent CPT 数据 |
| code /25 | 2 | **5** | 4/5/6 | V41 tool 2→9、V29 2→8；pilot 16.6% 代码；V19 base 2→0 |
| creative /30 | 13 | **12** | 12/12/13 | V19 base 14→9；SFT-10.2 e_creative 10.9%；无叙事 CPT |
| english /50 | 31 | **33** | 32/33/34 | V19 base 20→23（+3，18.7% English）；pilot 21% English；V41 math 31→34 |
| eq /18 | 16 | **16** | 16/16/16 | V19 base 16→13；SFT safety/EQ 9.7% answer token |
| fmt /35 | 20 | **20** | 20/20/20 | V19 base 6→5；V19 SFT-2 5→8；SFT-10.2 强 |
| halluc /14 | 2 | **2** | 2/2/2 | 各臂稳定 |
| knowledge /112 | 83 | **83** | 80/83/84 | V19 base 63→62、domain 79→79；知识 CPT 没买到 610 知识；pilot 22.8% 知识 + 8.1% old wiki |
| reasoning /82 | 28 | **30** | 26/30/33 | V19 base 19→19（0，尽管 28% reasoning）；V41 math 28→33；pilot 31.4% |
| safety /69 | 50 | **48** | 48/48/50 | V19 base 41→20（-21）；SFT-2 20→31（仅恢复一半）；SFT-10.2 安全/EQ 9.7% |
| translation /50 | 41 | **39** | 38/39/40 | V19 base 15→9（-6）；V19 SFT-2 16；SFT-10.2 22/30（v1）与 41/50（v3en）；无翻译 CPT |
| **总分 /610** | **334** | **333** | **322/333/344** | 点估计与基线基本持平 |

> 分维区间是**边际范围**，不是与总分 P10/P90 同时取极值；各维合计在高/低情景下分别约为 344/322。

---

## 1. 配比分析

### 1.1 Pilot 1B 实际每桶/每来源 token

**[实测]** 权重来自 `/root/autodl-tmp/corpus-knowledge-cpt/cpt_v20_1b_pilot_mix_v2/manifest.json`；总 `sample_weight` 996,650,383，实际新增 999,997,440 token，归一系数 ×1.00336。**[推断]** 每 profile 期望 token = 权重/总权重×1e9（实际 1B 与 999.997M 的差 <0.01%）。**epoch** = 期望 token / 池 token。

| 桶 | profile（来源） | 1B 权重 | 归一 token | 占比 | 遍数（epoch） |
|---|---|---:|---:|---:|---:|
| 推理/数学 | new_reasoning（cpt_new/reasoning，8 片） | 232,943,054 | **233.73M** | 23.37% | 0.33 |
| | math_extra（cpt_extra/math，8 片） | 80,076,363 | **80.35M** | 8.03% | 0.33 |
| 英文 | new_english（cpt_new/english，5 片） | 155,920,957 | **156.44M** | 15.64% | 0.33 |
| | extra_en（cpt_extra/general/en，2 片） | 53,334,130 | **53.51M** | 5.35% | 0.33 |
| 百科/知识 | encyclopedia（V19 过滤版 zhwiki+zh_edu，10 片） | 165,806,162 | **166.36M** | 16.64% | 0.33 |
| | subject（cpt800m_clean/subject，2 片） | 38,754,001 | **38.88M** | 3.89% | 0.33 |
| | edu（cpt800m_clean/edu，1 片） | 18,699,173 | **18.76M** | 1.88% | 0.33 |
| | k12（cpt800m_clean/k12，1 片） | 4,113,977 | **4.13M** | 0.41% | 0.33 |
| 代码 | code_extra（go/rust/java/cpp，4 片） | 50,002,567 | **50.17M** | 5.02% | 0.33 |
| | code_clean（new_foreign_code，4 片；池 704.6M，只采 1/3） | 83,333,333 | **83.61M** | 8.36% | 0.12 |
| 旧 replay | old_wiki（cpt_v18_mix/old_wiki，8 片） | 81,190,476 | **81.46M** | 8.15% | 0.12 |
| | old_core_code（cpt_v19/old_core_code，4 片，masked） | 32,476,190 | **32.59M** | 3.26% | 0.05 |
| **合计** | 12 profiles / 71 分片 | **996,650,383** | **1,000.0M** | 100% | — |

桶合计：**推理/数学 314.1M（31.4%）/ 英文 210.0M（21.0%）/ 知识 228.1M（22.8%）/ 代码 133.8M（13.4%）/ 旧 replay 114.0M（11.4%）**。

- **[实测]** v2 重启的 `SAMPLER_SELFTEST`（`/root/_cpt_v20_pilot.log` 第 60 行）：23.6 / 8.1 / 15.3 / 5.5 / 16.2 / 4.0 / 2.1 / 0.4 / 5.0 / 8.4 / 8.0 / 3.3；桶合计 31.7 / 20.8 / 22.7 / 13.4 / 11.3，与设计 31.4 / 21.0 / 22.8 / 13.4 / 11.4 只差抽样噪声。v1 的 old_math/old_en/old_multicode 别名已剔除（v1 曾把 replay 做成 9.4%，v2 恢复 11.4%）。
- 新池都为 0.33 epoch（3B 设计下约 1 epoch），`code_clean`/`old_wiki`/`old_core_code` 分别 0.12/0.12/0.05；**没有新数据被重复**。这对“新知识记住”有利，但对“覆盖足够多”是限制。

### 1.2 Base 原始预训练配比

**[实测/推断]** Base 的完整训练分两段：先用 v21 主配额跑到约 39.47B，再用 `corpus-v2-full-v8ianneal-fixed2/fixed5/fixed6` 的 anneal 配比到 45.81B（step 233,000）。

**主配额（22 桶，35.714B）**：`/root/v21/v21_quota_ACTIVE.json` 共 24 桶/36.074B；训练脚本 `_train_1b_v2_smoke.py` 会 pop 掉 `api_qa`（0.06B）与 `judgement_zh`（0.30B）→ 22 桶/35.714B，与 `_a3_fixed3.log` 第 5 行一致（当前脚本在 V2_CORP 时会把 quota 置空，base 当时版本/调用不同，见 §5.2；此处按 22 桶/35.714B 还原，属推断）。占比：zh_web 12.9%、mnbvc_clean 13.7%、ultrafine_zh 3.6%、zh_pro 1.8%、stem 0.1%、books_zh 0.8%、novel 2.0%、annual_report 1.4%、wiki 4.6%、dl_wiki_zh 1.4%、en_edu 10.6%、en_other 4.2%、guten_books 3.4%、parallel_zh_en 4.1%、code 14.4%、dl_code2 5.6%、code_add 5.6%、math 6.3%、cot_math 1.3%、dialog 0.9%、instr_seed 0.4%、ind 0.9%。

**末段配比（fixed6）**：`/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed6/manifest.json` 的 `sample_weight`（合计 6,356,495,232；该 run 没打印 SAMPLER_SELFTEST，占比由权重算出，**[推断]** 即实际采样比例）：new_zh 27.3%、new_encyclopedia 18.0%、replay_code 7.2%、new_foreign_code 2.7%、code_pairs 3.6%、extra_multilang_code 4.5%、replay_en 5.0%、new_foreign_en 4.0%、new_zh_mnbvc 3.0%、misc_cn_edu 6.3%、misc_behavior 6.5%、misc_math 6.3%、misc_domain 2.6%、new_wiki_k12 3.0%。`_a3_codetool.log` 第 16 行显示从已看 40.89B 起用 fixed6，直到 45.81B（约 4.9B）。
**[实测]** fixed2（39.47B 起）的 `SAMPLER_SELFTEST` 另为：encyclopedia 38.2%、new_zh 24.9%、replay_code 7.8%、code_pairs 4.1%、multilang 4.1%、foreign_code 3.0%、replay_en 4.5%、foreign_en 3.7%、mnbvc 3.4%、subject 2.4%、edu 1.7%、replay_zh 1.1%、story 1.0%、k12 0.2%——说明末段配比在 39.47–45.81B 间有调整；**最终 base 权重由 fixed6 这段（至少最后 4.9B）主导**。

> “base 全程加权”按 39.47B 主配额 + 6.34B 末段（用 fixed6 代表）近似，**[推断]**；论文当前写 33.33B（step 169,500 快照）+ 12.5B 十二月续训（约 4.9B fixed6 退火，从 step 207,968），45.81B@233,000；本表 39.47B+6.34B 是为按 fixed6 全程加权另做的切分，不是论文的预算口径，不改变结论。

| 类别（7 类） | base 主配额 35.714B | base 末段 fixed6 | base 全程加权（近似） | V19 2.5B | **pilot 1B** | pilot / base末段 |
|---|---:|---:|---:|---:|---:|---:|
| 推理/数学 | 7.56% | 6.3% | 7.4% | 29.2% | **31.4%** | **5.0×** |
| 英文 | 22.30% | 9.0% | 20.5% | 19.5% | **21.0%** | **2.3×** |
| 新知识/百科/教育 | 6.02% | 21.0% | 8.1% | 19.9% | **22.8%** | 1.1× |
| 中文网页/通用/行为/文学/对话 | 37.66% | 43.1% | 38.4% | 0% | **0%** | **0×** |
| 代码（含旧代码） | 25.59% | 18.0% | 24.5% | 3.6% | **16.6%** | 0.92× |
| 旧 wiki replay（单列） | 0%（wiki 已计入新知识） | 0% | 0% | 27.8% | **8.15%** | — |
| 其他（domain/indic） | 0.87% | 2.6% | 1.1% | 0% | **0%** | 0× |

**类别口径**（避免误读）：
- “中文网页/通用/行为/文学/对话”= 主配额的 zh_web+mnbvc_clean+ultrafine_zh+zh_pro+stem_text+books_zh+novel+annual_report+dialog+instr_seed；末段 = new_zh+new_zh_mnbvc+misc_cn_edu+misc_behavior。base 全程约 **38.4%**。
- “新知识/百科/教育”= 主配额的 wiki+dl_wiki；末段 = new_encyclopedia+new_wiki_k12；pilot = encyclopedia+subject+edu+k12。base 的 wiki 未单列 old_wiki。
- V19 的 old_math 1.2% 计入推理/数学、old_en 0.8% 计入英文、old_multicode 0.4% 计入代码；V19 的“旧 wiki replay”是 old_wiki 27.8%（old_core_code 3.2% 在代码）。
- pilot 的“代码（含旧代码）”= code_extra 5.02 + code_clean 8.36 + old_core_code 3.26 = 16.64%。
- V19 的“知识/旧 wiki”合计 **47.7%**；pilot 的“知识/旧 wiki”合计 **30.9%**（22.82+8.15）。V19 的“推理+英文+代码”= 29.15+19.51+3.64 = **52.3%**；pilot = 31.40+20.99+16.64 = **69.0%**。

### 1.3 V19 vs pilot：知识重 vs capability-balanced

- **V19（2.5B）**：new_reasoning 27.95%、new_english 18.71%、new_encyclopedia 19.90%、old_wiki 27.80%、old_core_code 3.20%、old_math 1.20%、old_en 0.80%、old_multicode 0.44%（`/root/_build_v19_mix.py`、manifest）。其中 old_wiki 占 27.8%，是**知识 replay 而非行为 replay**；且按 v2 审计，V19 的 old_math/old_en/old_multicode 就是 cpt_extra 的三个目录（约 2.4%），不是真正的旧 general 数据。**V19 真正旧数据 = old_wiki 27.8% + old_core_code 3.2% = 31.0%。**
- **Pilot（1.0B）**：推理 31.4%、英文 21.0%、知识 22.8%、代码 13.4%、旧 replay 11.4%（old_wiki 8.15 + old_core_code 3.26）。**真正旧数据 = 11.4%**，比 V19 的 31.0% 低 2.7 倍；非旧 replay 占 88.6%。V19 官方口径新数据 66.6%、旧数据 33.4%，但按 v2 审计 old_* 中 2.4% 是 cpt_extra，故 V19 真正旧数据 31.0%、new/new-ish 69.0%。
- **结论**：pilot 的知识/wiki 压到 V19 的 65%（47.7%→30.9%），代码从 3.6% 提到 16.6%（4.6×），推理/英文略升；**它是“推理+英文+代码”倾斜，而不是“知识重”。** 但 pilot 的 replay 更少，且仍没有中文网页/行为/对话/小说；所以“更平衡”不等于“遗忘更少”，见 §2。

### 1.4 被放大/压缩的分布（一句话版）

- 相对 base **主配额**：数学 4.2×、知识 3.8×、代码 0.65×、英文 0.94×、中文通用 0×。
- 相对 base **最终权重**：数学 5.0×、英文 2.3×、知识 1.1×、代码 0.92×、中文通用 0×。
- 在 pilot 内部：推理/数学 31.4% 是第一大桶；代码 16.6% 与 base 最终 18.0% 基本持平；英文 21.0% 只有 base 最终 9.0% 的 2.3 倍；**中文网页/通用/行为/文学/对话从 base 最终的 43.1% 被清零**。

---

## 2. 遗忘风险分析

### 2.1 V19 复盘：311 是怎么来的

**V19 的 base 是 raw 233k，不是 ckpt_know_cpt800m。** [实测] `_know_v19.log` 第 5 行“续训：ckpt step 233000 · 已看 45.81B token”，最终 245,716；`/root/autodl-tmp/ckpt_know_cpt800m/` 为空且无 `_know_cpt800m.log`；V17 的 800M 尝试在 14:20 启动、14:23 被终止（`_know_v17.log`，仅 3 分钟）。论文 V19 节也写 “The base for V19 is the raw 233k-step checkpoint”。**因此 V19 = raw 233k + 2.5B 知识 CPT。** 审计文档 §1 第 31 行“V19 用 ckpt_know_cpt800m”与日志矛盾，建议修正。（800M 知识 CPT 没有完成，也没有任何 610/GSM 结果；300M pilot 同样只写了方案、从未运行，见 `docs/data/knowledge-cpt-pilot-20261211.md` 的【待填】与 `docs/data/fix-verify-run-20261211.md` 的“确实没跑”。）

**V19 配方** [实测]：2.5B、lr 2e-5、warmup 200（5e-6→2e-5）、最后 10% 线性到 1e-6、`--stages 0.0,0.99482`、`--mix '{}'`、2×A800 18.46k tok/s；与 pilot 的 lr/衰减/阶段机相同。**SFT-2** [实测]：`_run_v19_sft1.sh` 先 1500 步、lr 1e-6、stage1_general 201,257 行；`_run_v19_sft2.sh` 再 1200 步、lr 4e-7、stage2_cmmlu_official 12,977 行；batch 4×2048、warmup 100。stage2 的 mix：`cmmlu_official 8.0`、`cmmlu_official_dev 5.0`、`replay 0.5`、`knowledge 0.6`、`safety 0.6` 等（`_mix_v20_stage2.json`）——**是重 MCQ 的 CMMLU 阶段**。SFT-4：`unified_clean.jsonl` 192,882 行、1500 步、lr 1e-6、batch 4×2048。

**610-v1 实测（judge_v5）**：

| 模型 | 总分 | agent/125 | code/25 | creative/30 | domain/140 | english/30 | eq/18 | fmt/15 | halluc/14 | knowledge/87 | reasoning/47 | safety/49 | translation/30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| raw 233k | **316** | 39 | 2 | 14 | 79 | 20 | 16 | 6 | 2 | 63 | 19 | 41 | 15 |
| V19 CPT base | **261** | 20 | 0 | 9 | 79 | 23 | 13 | 5 | 2 | 62 | 19 | 20 | 9 |
| V19 SFT-2 | **311** | 45 | 6 | 13 | 76 | 17 | 14 | 8 | 2 | 67 | 16 | 31 | 16 |
| V19 SFT-4 | **308** | 46 | 5 | 16 | 71 | 16 | 14 | 8 | 1 | 67 | 17 | 27 | 20 |
| V5 clean | **330** | 41 | 4 | 18 | 84 | 18 | 16 | 8 | 1 | 69 | 14 | 37 | 20 |
| SFT-10.2 final | **334** | 48 | 2 | 13 | 84 | 19 | 16 | 9 | 2 | 67 | 17 | 35 | 22 |

> 数据来源：raw 233k = 本地 `.cache/raw233k_610.jsonl` 用 `dist/judge_v5` 重判（总分 316 与 `docs/bench/raw233k-610-20261220.md` 一致）；V19 base = 002 `/root/autodl-tmp/eval_v19/board610/v19_base_610_score.json`；V19 SFT-2/SFT-4 = 本次对 002 答卷逐题重判（总分 311/308 与远端 score JSON 一致；远端 JSON 只有 by_suite）；V5 clean 来自 `docs/audit/sft7-score-drop-20261224.md` 第 139–149 行；SFT-10.2 = 002 `sft102_final_610_score.json`。

> **对照 caveat**：raw 233k（12-20 生成）与 V19 base/SFT（12-23/24 生成）**不是同一批生成**，raw 的生成脚本是 `_board610_run.py` 系，v19_base 的生成脚本/日志未找到；同 judge_v5 但非严格同批 A/B，±几题的差异不作强结论。V19 base = V19 CPT base（预 SFT）的判定见 §5.3。

**V19 CPT base 相对 raw 的逐维变化（-55）**：agent **-19**、safety **-21**、translation **-6**、creative **-5**、eq **-3**、code **-2**、fmt **-1**、knowledge **-1**、reasoning **0**、domain **0**、halluc **0**、english **+3**。**这不是知识遗忘，而是行为/指令能力的灾难性遗忘**：知识、domain、推理基本没动，English 还涨了 3；agent/safety/creative/translation/EQ 塌了。V19 base 样例的首题答案已经复读题面（“长江。\n答：中国最长的河流是哪条？…”），而 raw 233k 的本地首题是正常回答（“长江，全长约6300公里…”），也佐证 SFT 前已被打坏。

**为什么 SFT-2 只回到 311**：

1. **base 先掉了 55**（316→261）；SFT-2 恢复 +50，本身并不差。
2. **SFT-2 恢复得不均匀**：agent 20→45（基本恢复，甚至超过 raw 39）、code 0→6、knowledge 62→67、translation 9→16；但 **safety 20→31（raw 41、V5 clean 37、SFT-10.2 35）**、domain 79→76、english 23→17（SFT 阶段反而掉了 6）、reasoning 19→16、eq 13→14。总 311。
3. **311 与 334 的差距有相当一部分是 SFT 配方差，不是 CPT 残留**：V19 SFT-2 的 supp 109/200 vs SFT-10.2 125/200（-16），主要是 **domain 76 vs 84（-8）、translation 16 vs 22（-6）、safety 31 vs 35（-4）、agent 45 vs 48（-3）**；V19 SFT-4 同样 308（supp 107），而 V20 SFT-2/SFT-4 的 supp 本身就比 SFT-10.2 低 16–18。V19 CPT base 的 domain 79 与 raw 79 完全一致，说明 **domain 的 -8 是 SFT-2/SFT-4 配方/数据造成的，不是 CPT**；translation/safety 则同时含 CPT 残留与 SFT 配方。**把 311 全部归咎于知识 CPT 会高估 CPT 的罪责，也会错估 Treatment 1。**
4. **“知识没学进去”也不对**：V19 CPT base 的 knowledge 62 vs raw 63（-1）、domain 79 vs 79（0）——2.5B 知识 CPT 没有在 610 上买到知识；但 CMMLU 全量从 V19 base 的 2892/11582 = 24.97% 到 SFT-2 的 3229/11582 = 27.88%（+2.91pp，`v19_cmmlu_full.log` / `v19_stage2_cmmlu_full.log`）。**注意：+2.9pp 是 V19 base→SFT-2，发生在 SFT-2 的 CMMLU MCQ 阶段；raw 233k 的同口径 CMMLU 未找到，因此不能证明 CPT 提升了 CMMLU。** 这更像是 SFT-2 stage2 的 MCQ 训练把 CMMLU 拉高，同时把 610 的 supp/translation 拉低。
5. **V19 的 33.4% replay 是“标签上的”**：old_wiki 27.8% + old_core_code 3.2% 才是真旧数据（31.0%）；old_math/old_en/old_multicode 合计 2.4% 是 cpt_extra 别名，不是旧 general。**replay 里没有中文网页/对话/安全/creative/EQ；所以 33% 也没保住这些行为维。**

**对本 pilot 的含义**：V19 证明的是“2.5B、lr 2e-5、几乎纯知识/wiki 的 CPT 会把行为维打塌，SFT 只能部分恢复，SFT 配方还会再决定 supp 的高低”。Pilot 的 1B、低知识占比、高代码/英文，**降低了剂量和知识偏向**，但**并没有增加行为/中文通用的 replay**；所以行为维的风险仍在，只是幅度可能按剂量缩小。SFT-10.2 比 V20 SFT-2 更强，是主要希望。

### 2.2 Pilot 与 V19 的差别够不够？

| 项 | V19 | Pilot | 对遗忘的影响 |
|---|---|---|---|
| 新增 token | 2.5B | **1.0B（-60%）** | 剂量约为 40%；若伤害随 token 线性，-55→约 -22（[推断]） |
| base | raw 233k | raw 233k | 相同 |
| lr / 衰减 | 2e-5，warmup 200，末 10%→1e-6 | **相同** | 相同；这是主要风险源之一 |
| 推理/数学 | 29.2% | 31.4% | 略高；V19 的 28% 没换来 reasoning 增益 |
| 英文 | 19.5% | 21.0% | 略高；V19 只 +3 |
| 新知识/百科 | 19.9% | 22.8% | 略高；但 V19 的 19.9% 也没提升 610 knowledge |
| 旧 wiki | 27.8% | 8.15% | **大幅减少**；知识 replay 保护变弱 |
| 代码（含旧） | 3.6% | 16.6% | **4.6×**；这是 pilot 与 V19 最大的结构差异，可能带来 code 增益 |
| 中文通用/行为/对话 | 0% | 0% | **两者都没有**；这是共同的最大风险 |
| 真旧 replay | 31.0% | 11.4% | **pilot 更低**；旧分布保护更弱 |
| SFT | V20 SFT-1（1500@1e-6）+ SFT-2（1200@4e-7，重 MCQ，stage2 cmmlu 8.0/5.0） | **SFT-10.2**（6000 步、lr 1e-6、307,680 行、52.4M tokens、safety/EQ 9.7%、creative 10.9%、v5 replay 42.1%） | **Treatment 1 的最大有利差异**；SFT-10.2 更强、更全、更长 |

**判断**：pilot 的差异“足以降低 V19 那种 -55 级灾难”的概率较大（剂量 40%、知识/wiki 占比 -35%、代码 +13pp），但**不足以保证 gate 通过**；它没有修复“中文通用/行为 replay 缺失”和“lr 2e-5”这两个根因。pilot 最可能的结局是“SFT-10.2 把行为维大体拉回，CPT 的 code/English 小增益被 knowledge/translation/safety 小损失抵消”，即 330–339。

### 2.3 分维遗忘风险

| 维度/能力 | 风险 | 理由与证据（V19 为 610-v1 实测；pilot 为推断） | pilot 预期（610-v3en） |
|---|---|---|---|
| **中文通用/语感/对话/文学** | **高** | base 全程约 38.4%、末段 43.1% 是此类；pilot 为 0%。V19 的 agent/safety/creative 塌方说明行为分布一旦离开，SFT 只能部分补；V19 SFT-2 的 safety 仍 31（raw 41）。无 610 直接维度，但影响 prose/creative/EQ/agent 的底座 | 语感/creative/EQ/agent 均可能 0~-3；语义判可监控 |
| **safety** | **高** | V19 base 41→20（-21），SFT-2 仅 31；SFT-10.2 自身 safety 35/49（v1）已低于 raw 41；pilot 无 safety CPT，靠 SFT 9.7% safety/EQ 重建 | 48（46–50）；gate 条件“不塌”是主要风险 |
| **agent / tool** | **中** | V19 base 39→20（-19）；SFT-2 恢复 45；SFT-10.2 48。V19 无 agent CPT，pilot 也无；SFT-10.2 的 agent 数据是主要保护 | 45（44–46）；通常不会崩，但难超基线 |
| **creative** | **中高** | V19 base 14→9（-5）；SFT-2 回到 13；V5 clean 18；pilot 无 narrative/小说 replay；SFT 的 e_creative 10.9% 是主要保护 | 12（11–13） |
| **translation** | **中高** | V19 base 15→9（-6）；SFT-2 16；SFT-10.2 22/30（v1）。pilot 英文 21% 但无平行语料；V19 英文 18.7% 也没保住 translation | 39（37–41，v3en/50） |
| **knowledge / 中文知识** | **中** | V19 base knowledge 63→62、domain 79→79（没掉，也没涨）；pilot 知识 22.8% + old wiki 8.1%，但无 zh_web/mnbvc；V19 的 47.7% 知识/wiki 也没买到 610 knowledge | 83（80–85）；gate ≥81 有风险 |
| **EQ** | **中** | V19 base 16→13（-3）；SFT-2 14；SFT-10.2 16；safety/EQ 9.7% 的 SFT 数据是保护 | 16（15–17） |
| **format** | **低中** | V19 base 6→5（-1）；SFT-2 5→8；SFT-10.2 9/15（v1）/20/35（v3en）；SFT 能补 | 20（19–21） |
| **reasoning / 数学** | **中（不涨风险）** | V19 base 19→19（0，尽管 28% reasoning）；V41 math SFT 28→33；pilot 31.4% 推理，但 CPT 是否有增益无正面证据 | 30（26–33）；V19 教训是“别指望大涨” |
| **English** | **低（偏涨）** | V19 base 20→23（+3，18.7% English）；pilot 21% English；V41 math 31→34 | 33（31–35） |
| **code** | **低（偏涨）** | V19 base 2→0（只有 3.6% 代码/旧代码）；pilot 16.6% 代码；V41 tool 2→9、V29 2→8 | 5（3–7） |
| **halluc** | **低** | V19 base 2→2；各臂稳定 | 2 |

### 2.4 最大风险与两个“反直觉”

1. **最大风险不是“知识掉”，而是“行为/中文通用掉 + SFT 修不干净”**。V19 的实测是 knowledge -1、domain 0、reasoning 0，而 agent -19、safety -21、translation -6、creative -5。Pilot 仍然没有中文网页/行为/对话/小说 replay，且没有 SFT 式安全/agent/creative 数据；SFT-10.2 的安全/EQ/creative/v5 replay 是主要保护，但它自身在 610-v1 上 safety 35 也低于 raw 41，说明“SFT 不能把 safety 拉回 raw 水平”。因此 safety/translation/creative 是最可能低于基线的三项。
2. **“replay 11.4% < V19 33.4%”不是更安全**。V19 的 33.4% 里大部分是 old_wiki（知识），真正的行为 replay 是 0；pilot 的 11.4% 也几乎没有中文通用/行为。审计文档 §5 “replay 占比 11.4%（低于 V19 的 33.4%），风险进一步摊薄”在方向上是**可疑的**：低 replay 通常意味着旧分布保护更弱。真正的降低风险因素是**剂量 1B 和知识/wiki 占比减半**，不是 replay 低。
3. **副风险：prose/语感**。`semantic-language-fact-610v3en-20261230.md` 显示 SFT-10.2 的纯文字语感 3.593 是最高（soup 3.525）；CPT 若伤中文底座，这一项会先降，但 610 总分不一定立刻反映。建议在最终评测时加一次语义/语感小判（可选，成本低）。

---

## 3. 610-v3en 预测依据

### 3.1 为什么是 333（而不是 311 或 350）

- **不能直接用 311**：V19 的 311 是 V19 CPT base + V20 SFT-2（重 CMMLU MCQ 阶段）的结果；Treatment 1 是 CPT base + SFT-10.2。V19 SFT-2 的 supp 109/domain 76/translation 16 明显低于 SFT-10.2 的 125/84/22；其中 domain/english/agent 的差距更像 SFT 配方差，translation/safety 同时含 CPT 残留。V19 CPT base 的 domain 79、knowledge 62 与 raw 几乎一样，说明 CPT 主要伤行为维。
- **不能乐观到 345+**：V19 的 2.5B 知识 CPT 对 knowledge/domain/reasoning 都没有正增益，English 仅 +3；pilot 的 1B 推理/英文/代码即使有正增益，也大概率只 offset 行为损失，不足以净 +6。SFT-10.2 自身在 v1 上 safety 35 vs raw 41、reasoning 17 vs raw 19，说明 SFT 也不是全面增强。
- **Pilot 的有利因素**：1B（-60% 剂量）；知识/wiki 30.9% vs V19 47.7%；代码 16.6% vs 3.6%（可能 code +2~+4）；英文 21%（可能 +1~+2）；SFT-10.2 比 V20 SFT-2 更全（safety/EQ 9.7%、creative 10.9%、v5 replay 42.1%、6,000 步）。
- **Pilot 的不利因素**：lr 2e-5 与 V19 相同；replay 11.4% 且无中文通用/行为；SFT-10.2 的 safety 本身低于 raw；V19 的 base 行为维塌方可能在 1B 上仍有 -10~-20（[推断]）。
- **净结果**：点估计 333，与基线 334 基本持平；高情景需要“CPT 行为损伤 <10 且 SFT 完整恢复 + code/English 增益 ≥6”，低情景是“1B 仍造成 -25 以上的 base 损伤，SFT 只恢复一部分”。（[推断]）

### 3.2 分维依据（补充）

- **code**：pilot 的 16.6% 代码（code_extra 5.0% + code_clean 8.4% + old_core_code 3.3%）是 V19（3.6%）的 4.6 倍；V41 tool（原始 base + 工具/代码 SFT）把 code 2→9，V29 2→8；但 CPT 的代码学习效率低于 SFT，且 610 code 只有 25 题，取 5（3–7）比取 8 稳健。
- **reasoning**：V19 的 new_reasoning 698.8M（27.95%）在 2.5B 上没有把 610 reasoning 从 19 抬起来；pilot 的 314M（31.4%）更少，且 OpenMathReasoning 是长 CoT，610 reasoning 是短答；V41 math 的 +5 是 SFT 臂，不能直接外推 CPT。取 30（比基线 +2）已是偏乐观。
- **English**：V19 的 18.7% English 把 610 english 20→23（+3）；pilot 的 21% 但 token 更少；取 33（+2）。
- **knowledge**：V19 的 47.7% 知识/wiki 没提升 610 knowledge（63→62）、domain（79→79）；pilot 的 30.9% 也不应期待提升；SFT-10.2 的 knowledge 67/87、domain 84/140 是 SFT 买来的，取 83（持平）已考虑 SFT 保留。
- **safety**：V19 的 safety 41→20；SFT-2 只回到 31；SFT-10.2 的 v1 safety 35 已低于 raw 41；pilot 取 48（v3en，-2）是“SFT 恢复大部分、但仍有 residual”的假设；若 CPT 行为损伤更大，可能 45–46。
- **translation**：V19 的 15→9，SFT-2 16；SFT-10.2 在 v1 上 22/30（baseline 高），v3en 41/50；pilot 无翻译数据，取 39（-2）。
- **agent**：V19 base 39→20，SFT-2 45；SFT-10.2 agent 48（v1/v3en）；pilot 取 45（-3），取决于 SFT-10.2 对 agent 的恢复。
- **creative/EQ/fmt**：V19 base 14→9 / 16→13 / 6→5；SFT 恢复 13/14/8；SFT-10.2 13/16/20（v3en）；pilot 取 12/16/20。

### 3.3 GSM8K-100

- Baseline：SFT-10.2 **11/100**（200-cap；320-cap 也是 11）；SFT-Soup 22；raw base 14（320-cap，与 11 不同 cap，不可直接比）；V19 base 9 → SFT-2 9（V19 知识 CPT 没有 GSM 增益）；V41 math 15、V42 16、V42b 17（都有 GSM/数学 SFT 专门数据）。
- Pilot 的 31.4% 推理/数学（OMR cot + math_extra）可能比 V19 的 28% 略好，但 V19 没有 GSM 增益，且 OMR 是长推导、不是 GSM 多步应用题；SFT-10.2 的 GSM 在 step1000 历史最高 17、final 11，说明 checkpoint 选择比 CPT 更影响 GSM。
- **预测：GSM8K-100 12/100（低 10 / 中 12 / 高 15）；P(≥17) 约 15%，P(≥22) <10%。** 若 Treatment 1 只取 SFT-10.2 final，点估计 12；若额外评测 step1000，可能 14–17（历史 step1000 17，但 610 只有 326，不能同时要）。

### 3.4 什么会改变预测（先验更新规则）

- **上修到 338–345**：0.5B 的 CPT-base 610-v1 ≥300（相对 raw 316 只掉 ≤16），或 SFT-10.2 探针的 agent≥46、safety≥48、code≥5、reasoning≥32；说明行为损伤小、SFT 恢复好。
- **下修到 320–328**：0.5B 的 CPT-base 610-v1 ≤285（掉 ≥31），或 SFT 探针 safety≤45、agent≤42、translation≤37；说明 1B 已出现 V19 式行为塌方，SFT-10.2 修不干净。
- **无变化**：base 610-v1 290–299、SFT 330–338；维持 333 点估计。

---

## 4. 建议

### 4.1 现在：不要停，但把 0.25B/0.5B 当作“止损点”

1. **不要仅凭 loss/gnorm 判断**：V19 的 loss 全程正常（1.6–2.3），但 610 base 已经掉了 55。Pilot 现在的 loss 1.6–2.3、gnorm 0.39–0.43，只说明训练正常，不说明没遗忘。
2. **0.25B 快照（里程碑 step 234,271；实际保存点约 234,500，约 6.5–7h 后）**：先跑 **CPT-base 610 探针**（用 610-v1 的 raw 路径，raw 参考 316）。成本约 11 分钟 + 判分；若 610-v1 ≤285，直接考虑停，不用等 SFT。若 290–299，继续到 0.5B 并做 SFT 探针；若 ≥300，正常跑。
3. **0.5B 快照（里程碑 235,543；实际保存点约 236,000，约 13h 后）**：跑 **SFT-10.2 探针**（6,000 步，约 2h）→ 610-v3en（约 11 分钟）+ 可选 GSM100（5–10 分钟）。总计约 **2.3–2.5h**。红线建议：**610-v3en <328**（比基线 334 低 ≥6）、或 **safety <45**、或 **agent <42**、或 **knowledge <79**、或 **translation <37** → 停/重建 v3；否则继续。
4. **GPU 约束**：pilot 占着 002 的唯一 A800；上述探针需要 019 或另一张卡。**若没有第二张卡**：只能在 1B 结束后做（先 11 分钟 CPT-base 610，若 <285 直接 no-go，不用花 2h SFT；否则再做 SFT-10.2 约 2h + 610 约 11 分钟）。这也仍比“直接 3B”便宜。
5. **SFT checkpoint 选择**：SFT-10.2 在 raw base 上 3k=334、4k=333、5k=333、final=334，step1000=326（GSM 17）；在 CPT base 上最优步数可能不同，**建议至少评 3k/4k/5k/final 四个 610**（每个约 11 分钟），不要默认 final。若时间允许，step1000 也评（看 GSM）。

**成本表（1×A800，粗估）**

| 动作 | 时间 | 备注 |
|---|---:|---|
| CPT-base 610（一个快照） | ~11 min + 判分 | 610-v1 raw 路径，raw 参考 316；最便宜的止损信号 |
| SFT-10.2 探针（6,000 步） | ~2h | 交接文档口径；batch 2×2048 |
| 610-v3en 评测 | ~11 min | 与 sft102 sweep 一致 |
| GSM8K-100 | ~5–10 min | 320-cap/200-cap 保持同口径 |
| SFT 额外 checkpoint（3k/4k/5k） | ~11 min/个 | 选最优，不要默认 final |
| 1B pilot 全程 | ~21–22h | 当前 12.7–12.8k tok/s；里程碑 234271/235543/236814/238087（实际保存约 234.5k/236k/237k/238,087） |
| 1B v3 重跑 | ~22–26h | 若 0.5B/1B 探针触发红线 |
| 3B 主配方（2×A800） | ~45h | 18.46k tok/s；1 卡约 67–90h，不建议在 gate 前启动 |

**止损时间账**：0.25B 停，浪费约 6.5h（+0.3h CPT 探针 ≈ 6.8h）；0.5B 停，浪费约 13h + 2.5h SFT 探针 ≈ 15.5h；等 1B 结束再发现失败，浪费 22h + 2.5h ≈ 24.5h。**0.5B 探针仍比等 1B 省约 9h；0.25B 的 CPT-base 探针更便宜（约 7h 止损），前提是有第二张卡。**

### 4.2 若 0.5B/1B 探针触发红线：v3 配比（优先 1B 复跑，不要直接 3B）

建议改动方向：**加中文通用/行为旧 replay、降 LR、略降推理/知识占比**；保留代码/英文的 capability 倾斜。一个可执行的 1B v3 起点：

| 类别 | pilot v2 | **v3 建议** | 来源 |
|---|---:|---:|---|
| 推理/数学 | 31.4% | **25%** | new_reasoning 约 18% + math_extra 约 7% |
| 英文 | 21.0% | **20%** | new_english 约 15% + extra_en 约 5% |
| 新知识/百科/教育 | 22.8% | **18%** | encyclopedia 约 13% + subject/edu/k12 约 5% |
| 代码（新代码） | 13.4% | **14%** | pilot：code_extra 5.0 + code_clean 8.4；v3：code_extra 约 5% + code_clean 约 9% |
| 旧 replay | 11.4% | **23%** | old_wiki 7% + old_core_code 3% + **new_zh 6% + misc_behavior 4% + misc_cn_edu 2% + replay_en 1%** |
| 合计 | 100% | **100%** | — |

- **旧数据来源**（都在 002，来自 base 的 fixed6/旧池，不是新抓）：`new_zh` 池 4.51B、`misc_behavior` 968M、`misc_cn_edu` 209M、`replay_en` 12.5B、`old_wiki` 701M、`old_core_code` 618M。base 最终 fixed6 中 new_zh 27.3%、misc_behavior 6.5%、misc_cn_edu 6.3%（加 new_zh_mnbvc 3.0% 后中文网页/行为/教育合计 43.1%）；**pilot v2 完全没有这三类**。
- **LR**：峰值从 2e-5 降到 **1.5e-5（或 1e-5）**；warmup 200、最后 10% 到 1e-6 不变。V19 的 base 损伤是在 2e-5 下发生的；1B 剂量下 1.5e-5 是“保行为、仍能学”的折中。
- **舞台/阶段**：可选“先 0.3B replay/知识（35% replay + 20% 知识）→ 后 0.7B capability（当前比例）”，但需要 `--mix` 分阶段系数；当前 `--mix '{}'`，实现成本高于单配比。**优先做单配比 v3**，简单可复现。
- **不要用 SFT 数据（如 safety/EQ）直接进 CPT**：这些是回答格式/行为数据，放进预训练容易造成分布/模板塌缩；行为用 SFT-10.2 的 replay 防护即可。
- **成本**：v3 mix 构建 CPU 几分钟；1B 重跑 1×A800 约 22–26h；3B 2×A800 约 45h。**在 gate 前不要上 3B**；若 1B v3 仍不过，3B 大概率也不会因放大而变好（除非先证明 1B 有正信号）。

### 4.3 若认为配方 OK：监控清单

- **采样**：确认 `SAMPLER_SELFTEST`/日志的桶占比与设计一致（v2 现在 31.7/20.8/22.7/13.4/11.3）。
- **loss/gnorm**：只作健康检查（V19 loss 正常仍遗忘），不要当遗忘指标。
- **0.25B/0.5B/0.75B/1B**：CPT-base 610-v1（11 分钟）+（至少 0.5B/1B）SFT-10.2 610-v3en（2h+11 分钟）。
- **SFT-10.2**：3k/4k/5k/final 四个 checkpoint 的 610；关注 agent/safety/knowledge/translation/creative 五项；若 final 不是最好，按 610-v3en 选（不要按 GSM 单点选）。
- **GSM8K-100**：同 cap（200 或 320）对比；注意 SFT-10.2 step1000 历史 17、final 11。
- **语义/语感**（可选）：用 `semantic-language-fact-610v3en-20261230.md` 的 strict/hist/lang/fact 小判，监控“总分持平但语感/事实变差”的情况；成本低（单判官 610 题）。
- **Gate**：610≥340 或分维条件；不过则 no-go、base 不动；过才做 Treatment 2（SFT-Soup，目标 ≥360）。**不要把 610 总分单独当唯一判据**：v3en 每维题量小，safety/translation 的 1–2 题波动很大。

---

## 5. 证据与出处（实测 / 推断 / 未找到）

### 5.1 本地文档

- `docs/bench/HANDOFF-CPT-20261231.md` 第 46–65 行：pilot 3B/1B 设计、lr/warmup/衰减、Treatment 1 与 gate；第 73–76 行：V19 `cpt_v19_mix` 权重。
- `docs/bench/cpt-v2-data-audit-20261231.md` 第 45–65 行：v2 表与归一 token；第 26–27 行：lr/stages；第 335–339 行：v1 别名 bug 与 v2 修复；第 403–410 行：pilot 重启状态与 selftest。**第 31 行“V19 用 ckpt_know_cpt800m”与 002 日志矛盾，见 §2.1。**
- `docs/bench/small-board-610v3en-20261230.md` 第 27–34 行：SFT-10.2/SFT-Soup/V41/V42 的 610-v3en 分维（本报告基线表）。
- `docs/bench/sft-soup-release-20261230.md` 第 48–60 行：610-v3en 的 SFT-Soup/base 分维；`docs/bench/qwen-comfort-20261230.md` 第 30 行：Qwen2.5-1.5B-Instruct base 分维（agent 64、code 15、reasoning 43、english 37、safety 62、knowledge 80 等）。**Qwen 对比是 610-v3 的 SFT-Soup/ Qwen，不是 610-v1。**
- **Qwen 对比口径（核对）**：上条对比的六个短板是 **SFT-Soup（610-v3en）vs Qwen2.5-1.5B-Instruct base（610-v3）**：agent 43 vs 64、code 4 vs 15、reasoning 32 vs 43、English 32 vs 37、safety 56 vs 62、knowledge 88/112 vs 80；Qwen base 在 610-v3 为 404/610，SFT-Soup 在 610-v3en 为 354/610（v3 为 351/610）。这是 **610-v3/v3en 跨小版本**（6 道翻译题不同）的对比，不是 610-v1；引用时不要写成“和 Qwen 在 610-v1 上比”。
- `docs/audit/sft10-1-sft10-2-20261225.md` 第 59–64 行：SFT-10.2 数据（307,680 行、safety/EQ 9.7%、creative 10.9%、v5 replay 42.1%）；第 77–92 行：SFT-10.2 610-v1 结果与分维（本报告“lead 摘要中的 knowledge 67/reasoning 17/safety 35/domain 84…”即此处 610-v1 口径）。
- `docs/bench/raw233k-610-20261220.md` 第 3–6 行：raw 233k 610-v1 = 规则 316 / 语义 346。
- `docs/audit/sft7-score-drop-20261224.md` 第 126–149 行：V19 base（“另一 2.5B 系”）261、V5 clean 330、V5 clean 分维。
- `docs/bench/v41-v27style-experts-20261230.md` 第 58–60 行（V41 math：reasoning 33、english 34、code 4、GSM 15/100）、第 70 行（V41 tool：code 9、agent 44）；`docs/bench/v42-gsm-specialist-20261230.md` 第 56–58 行（V42：english 41、creative 17、safety 58、reasoning 28、GSM 16）；`docs/bench/gsm-negative-analysis-20261230.md` 第 13–22 行（GSM 基线/step1000/各臂）。
- `docs/bench/v29-agent-code-20261228.md` 第 51、97 行（raw-base agent+code SFT：code 8、agent 43、safety 44）。
- `docs/bench/v31-v32-new-arms-20261228.md` 第 27 行（V31 knowledge：knowledge 91/112、agent 39、translation 26）。
- `docs/bench/v45-v46-soupmoe-20261230.md` 第 82 行（V46 vs base dims）等，仅作趋势参考。

### 5.2 002 只读证据

- **Base 主配额**：`/root/v21/v21_quota_ACTIVE.json`（24 桶/36.074B）；`/root/repo/ops/train/_train_1b_v2_smoke.py` 第 182–192 行（**当前版本**在 V2_CORP 时 quota={}；否则读 ACTIVE 并 pop `api_qa`/`judgement_zh`）。但 base 日志（`_a3_fixed3.log` 第 5 行）仍打印 22 桶/35.714B——恰好是 ACTIVE 去掉 api_qa 0.06B 与 judgement_zh 0.30B，说明 base 当时用的脚本版本/调用与当前不同；本报告按 22 桶/35.714B 还原（**[推断]**，来源可解释但非逐行复现）。
- **Base 末段**：`/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed6/manifest.json`（sample_weight 合计 6,356,495,232）；`/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed2/manifest.json`（6,356,495,232）；`_a3_full_anneal.log` 第 15 行（fixed2 selftest）、第 5/16 行；`_a3_codetool.log` 第 16 行（V2Sampler @ fixed6，已看 40.89B）、末尾 step 2330xx；`_a3_fixed3.log` 第 10/16 行（39.47B 起 fixed2）。
- **Pilot**：`/root/_cpt_v20_pilot.log` 第 55–64 行（v2：step 233000、selftest、12 profiles、总 238,087）；`/root/autodl-tmp/ckpt_cpt_v2/pilot_1b/log.jsonl`（step/loss/lr/bucket）；`_cpt_v20_pilot_watch.log`（里程碑 234271/235543/236814/238087）；`_launch_cpt_v20_pilot.sh`（lr 2e-5、warmup 200、stages 0.0,0.9978621、save-every 500）。
- **V19**：`/root/_launch_know_v19.sh`、`_know_v19.log`（head：step 233000；tail：2457xx）、`_resume_know_v19.sh`、`_run_v19_sft1.sh`、`_run_v19_sft2.sh`、`_run_v19_sft4.sh`、`_sft_v19_stage1.log`、`_sft_v19_stage2.log`、`_mix_v20_stage2.json`；`/root/autodl-tmp/eval_v19/board610/{v19_base_610_score.json,v19_stage2_610_score.json,v19_stage4_610_score.json,sft102_final_610_score.json}`；`v19_cmmlu_full.log`（DONE 11582 2892）、`v19_stage2_cmmlu_full.log`（DONE 11582 3229）。
- **800M/300M**：`/root/_know_v17.log`（V17 800M 尝试，14:20 启动、14:23 被终止）；`/root/autodl-tmp/ckpt_know_cpt800m/` 为空；无 `_know_cpt800m.log`；`docs/data/knowledge-cpt-pilot-20261211.md` 第 25–27/156–158/184–186 行【待填】；`docs/data/fix-verify-run-20261211.md` 第 252 行“pilot 确实没跑”。

### 5.3 本报告的实测/推断边界

- **[实测]**：pilot 权重、selftest、当前 step/loss/lr；base 主配额、fixed2 selftest；V19 的 base 261/SFT-2 311/SFT-4 308、V19 base 分维、raw 316 分维（本地重判）、SFT-10.2 334 分维；CMMLU 两份全量结果；SFT-10.2 数据构成；V41/V42/V29/V31 等既有评测。
- **[推断]**：pilot 每 profile 的归一 token/epoch（按权重）；base fixed6 的占比（按 sample_weight）；base 全程加权（按 39.47B/6.34B 近似）；V19 base 的生成脚本归属；pilot 的 base 损伤幅度与 610 预测；gate 概率与情景概率。
- **[未找到]**：raw 233k 同口径 CMMLU（无法把 +2.9pp 归因于 CPT）；V19 SFT-1 的 610；V19 SFT-2 的原始 by_dim（本报告用本地 judge_v5 重判，总分与远端一致）；800M 知识 CPT 的训练/评测结果；300M pilot 的结果；pilot 的 base 610（尚未测）；raw base 的 610-v3en 参考分。
- **[待确认]**：`v19_base_610.jsonl` 的生成命令/日志未找到；判定其为“V19 CPT base”的依据是目录名、时间（12-24 06:25，V19 完成于 12-23 10:46）、`docs/audit/sft7-score-drop-20261224.md` 称其“另一 2.5B 系”、以及首题答案已复读题面而 raw 首题正常。若要 100% 确认，可查 002 当时的 shell/history 或评估脚本。

---

*本报告只读分析；未停止/修改 002 的训练进程，未写入 002，未删除任何文件；只新增本文件。*
