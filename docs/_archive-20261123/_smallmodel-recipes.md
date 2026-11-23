# 1B 级小模型预训练配方调研（2024–2026）

> 调研目的：为「1B 级、面向长文知识问答 + 中英翻译 + 合同审阅」的自研模型提供可对标的公开配方。
> 调研时间：2026-11。所有数字均尽量回溯到一手来源（技术报告 / 官方博客 / HF config 或 model card）。
> 本文严格区分：
> - **官方**：论文 / 官方博客 / 官方 model card / HF `config.json` 明确写出的数字；
> - **推算**：由官方数字直接计算（如 tokens/params 倍数、embedding 参数占比），文中标注「按…计算」；
> - **推测**：第三方复现、社区说法或笔者的工程判断，文中标注「推测」；
> - **未公开**：一手材料中没有，且不做猜测。
>
> 单位约定：`T`=万亿 token，`B`=十亿参数，`ctx`=上下文长度，`wte`=词嵌入矩阵。

---

## 0. 阅读说明

1. 架构类数字优先取 HF `config.json`（最容易被工程复核），与论文表格冲突时两者都列。
2. 词表大小注意两个口径：**报告口径**（有效 token 数，如 Qwen3 报 151,669）与 **config 口径**（padding 后，如 151,936）。工程上以 config 为准。
3. 数据配比只写官方给出的比例；官方用图（而非表）给出配比的（如 MiniCPM v1），本文只描述其构成、不编造百分比。
4. 所有「中文」相关结论都注意一个前提：**除 Qwen 系与 MiniCPM 系外，本文覆盖的其余小模型中文能力基本是"顺带获得"**，没有专门的中文网页/书籍配比披露。

---

## 1. 结论速览（TL;DR）

1. **1B 级「过训练」已经分成两个流派**：
   - **算力换质量（100× 以内）**：Qwen3-0.6B 达 **60×**（36T / 0.6B），Llama-3.2-1B **7.3×**，SmolLM2-1.7B **6.5×**，LFM2-1.2B **9.2×**。
   - **蒸馏替代 token（≤2×）**：Gemma-2-2B **0.77×**、Gemma-3-1B **2×**、Phi-3/3.5-mini **≈0.9×**、MiniCPM-2.4B **0.45×**。这几家靠 **logits 蒸馏 / 合成教科书数据** 在小 token 预算下拿到大模型能力。
   - 结论：1B 模型「必须 100×」是伪命题；**20–60× + 高质量/合成数据 + 蒸馏** 是当前性价比最高的组合。
2. **多阶段配比（stable → decay / anneal）是行业默认**，没有一家在全程用固定配比。退火阶段统一做三件事：数学/代码上采样、加入最高质量子集、学习率线性/指数衰减到 0。
3. **长上下文不是靠"最后拉长"**：Qwen3 第三阶段用 **75% 的 16k–32k 长文档** 训练；SmolLM2 用 **40% 长文档（其中 Dolma books 占 20%）**；LFM2 用 **1T token 的 32k mid-training**。但 Llama-3.2-1B 证明了反例：**128k 上下文 + NIAH 96.8，长文 QA（InfiniteBench longbook QA）只有 F1 20.3** —— 长上下文能力 ≠ 长文综合解释能力。
4. **翻译能力的来源是可复现的**：Hunyuan-MT-7B 给出目前最完整的开源翻译配方 —— 1.3T 多语预训练（112 语）+ 平行语料继续预训练（20% replay）+ **3M 平行句 SFT → 268k 高保真 SFT** + XCOMET/GEMBA 奖励的 RL。ALMA 证明「单语继续预训练 + 小规模高质量平行 SFT」两步法在 7B/13B 就够用。
5. **合同/法律审阅没有任何主流 1B 模型专门做**。可对标的是 SaulLM-7B（**30B 法律 token 继续预训练 + 合成法律对话 SFT**），以及 CUAD 基准（510 份合同 / 13,000+ 专家标注 / 41 类条款）。这是本报告最大的空白点，也是我们差异化的机会。
6. **后训练数据量级**：SmolLM2 SmolTalk 1.1M 条；SmolLM3 SFT 1.8B token（约 4 epoch → 8B token）；Qwen2.5 >1M 条 SFT（2 epoch，seq 32768）+ 150k DPO 对 + GRPO；LFM2 SFT **5.39M 条**。1B 级 SFT 的合理量级是 **0.3–1M 条**，再多会挤掉预训练知识。
7. **词表是 1B 模型的隐性成本**：Gemma-3-1B 的 262k 词表花掉 **302M/1B ≈ 30%** 参数；Qwen3-0.6B 的 151,936 词表约 **26%**。中英双语 1B 模型建议词表 **100k–150k**，且**绑定 embedding**。
8. **架构趋势**：GQA 普及（Qwen3-1.7B 16/8、Llama-3.2-1B 32/8、LFM2 32/8、SmolLM3 16/4、Gemma-3-1B 4/1）；1B 级开始出现 **NoPE（SmolLM3 每 4 层去 RoPE）**、**混合卷积（LFM2）**、**可训练稀疏注意力（MiniCPM4 的 InfLLM v2）**。

---

## 2. 架构总表

| 模型 | 总参数 | 层数 | hidden | Q 头 / KV 头 | head_dim | FFN | 词表 | tie emb | 位置编码 | ctx（训练/推理） | 来源 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 0.6B | 28 | 1024 | 16 / 8 | 128 | 3072 | 151,936（报告 151,669） | 是 | RoPE θ=1e6 + QK-Norm | 32K / 32K | (Qwen3 技术报告 arXiv:2505.09388 Tab.1；HF `Qwen/Qwen3-0.6B` config) |
| Qwen3-1.7B | 1.7B | 28 | 2048 | 16 / 8 | 128 | 6144 | 151,936 | 是 | 同上 | 32K / 32K | 同上 |
| Qwen2.5-0.5B | 0.49B（非嵌入 0.36B） | 24 | 896 | 14 / 2 | 64 | 4864 | 151,936 | 是 | RoPE θ=1e6，ABF + YaRN/DCA 外推 | 32K / 128K | (Qwen2.5 技术报告 arXiv:2412.15115 Tab.1；HF config) |
| Qwen2.5-1.5B | 1.54B（非嵌入 1.31B） | 28 | 1536 | 12 / 2 | 128 | 8960 | 151,936 | 是 | 同上 | 32K / 128K | 同上；非嵌入参数量见 (Qwen2.5 官方博客 qwenlm.github.io/blog/qwen2.5-llm) |
| SmolLM2-1.7B | 1.7B | 24 | 2048 | 32 / 32（MHA） | 64 | 8192 | 49,152 | 是 | RoPE θ=13e4（长文扩展后） | 2K→8K / 8K | (SmolLM2 论文 arXiv:2502.02737 §4.1、附录 A；HF config) |
| SmolLM3-3B | 3B | 36 | 2048 | 16 / 4 | 128 | 11008 | 128,256 | 是 | **NoPE：每 4 层去 RoPE**，其余 RoPE θ=5e6 | 64K / 128K（YaRN） | (SmolLM3 官方博客 huggingface.co/blog/smollm3；HF config) |
| Llama-3.2-1B | 1.23B | 16 | 2048 | 32 / 8 | 64 | 8192 | 128,256 | 是 | RoPE θ=5e5 + llama3 scaling | 8K→128K / 128K | (Meta 官方 model card `llama-models/models/llama3_2/MODEL_CARD.md`；HF config) |
| Gemma-2-2B | 2.6B（非嵌入 2.0B） | 26 | 2304 | 8 / 4 | 256 | 9216 | 256,000 | 否（默认不绑定） | RoPE θ=1e4，局部/全局交替（sliding 4096） | 8K / 8K | (Gemma 2 技术报告 arXiv:2408.00118；HF config（社区镜像）) |
| Gemma-3-1B | 1.0B（emb 302M + 非 emb 698M） | 26 | 1152 | 4 / 1 | 256 | 6912 | 262,144 | 是（按报告参数表推算：emb 只计一次） | 5:1 local/global，local window 512；global RoPE θ=1e6 | 32K / 32K | (Gemma 3 技术报告 arXiv:2503.19786 Tab.1、§2.2；HF config（社区镜像）) |
| Phi-3-mini | 3.8B | 32 | 3072 | 32 / 32（MHA） | 96 | 8192 | 32,064 | 否 | RoPE θ=1e4 + LongRoPE（128k 版） | 4K/128K | (Phi-3 技术报告 arXiv:2404.14219；HF config) |
| Phi-3.5-mini | 3.8B | 32 | 3072 | 32 / 32 | 96 | 8192 | 32,064 | 否 | LongRoPE（长因子表见 config） | 4K→128K / 128K | (HF model card `microsoft/Phi-3.5-mini-instruct`；HF config) |
| MiniCPM-2.4B | 2.44B | 40 | 2304 | 36 / 36 | 64 | 5760 | 122,753 | 是（论文 §6.1 明示 embedding sharing） | RoPE | 4K / 4K | (MiniCPM 论文 arXiv:2404.06395 Tab.2、§6.1；HF config) |
| MiniCPM3-4B | 4B | 62 | 2560 | 40 / 40（**MLA**） | qk_nope 64 + rope 32 | 6400 | 73,448 | 是（`scale_emb`/`scale_depth` 深窄设计） | MLA + LongRoPE | 32K / 32K | (HF config `openbmb/MiniCPM3-4B`；OpenBMB 官方模型页 openbmb.cn/en/model/minicpm3-4b) |
| MiniCPM4-0.5B | 0.5B | 24 | 1024 | 16 / 2 | 64 | 4096 | 73,448 | 是 | LongRoPE + InfLLM v2 稀疏注意力 | 32K / 128K | (HF model card、config `openbmb/MiniCPM4-0.5B`) |
| OLMo-2-1B | ≈1.5B（含未绑定 emb；按 config 计算） | 16 | 2048 | 16 / 16 | 128 | 8192 | 100,352 | 否 | RoPE θ=5e5 | 4K / 4K | (OLMo 2 论文 arXiv:2501.00656；HF config `allenai/OLMo-2-0425-1B`) |
| LFM2-1.2B | 1.2B | 16（**6 层 full-attn + 10 层卷积块**） | 2048 | 32 / 8 | 64 | 12288 | 65,536 | 未公开（config 未声明，默认不绑定） | RoPE θ=1e6，conv_L_cache=3 | 32K / 32K | (LFM2 技术报告 arXiv:2511.23404；HF config `LiquidAI/LFM2-1.2B`) |

**架构侧的三个可操作结论**
- **1B 级不必用 MHA**：SmolLM2-1.7B 是唯一坚持 32/32 MHA 的（因为 2024 年 GQA 消融在该规模收益不明显），2025 年后新模型全部 GQA，KV 头 4–8。
- **MLA 下探到 4B**（MiniCPM3-4B：q_lora 768 / kv_lora 256），1B 级尚未见 MLA 开源实现 —— 这是一个可以做的差异化点（KV cache 可压到 GQA 的 1/3 以下）。
- **NoPE 与混合卷积**在 1B 级已被验证（SmolLM3 在 3B 上做消融后采用；LFM2-1.2B 用 10 层短卷积 + 6 层全注意力，CPU 解码吞吐显著优于 Llama-3.2-1B，见 LFM2 报告 §5）。

---

## 3. Token 预算与「过训练」程度

Chinchilla 最优约 **20 token/参数**；下表用「实际 token / 总参数」衡量过训练倍数。

| 模型 | 预训练 token | 总参数 | token/param | 是否 over-trained（>20×） | 备注 | 来源 |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | 36T | 0.6B | **60×** | 是 | 全系共用 36T；小模型靠蒸馏补后训练 | (Qwen3 技术报告 arXiv:2505.09388 §3.1、§4.5) |
| Qwen3-1.7B | 36T | 1.7B | **21×** | 略高于阈值 | 同上 | 同上 |
| Qwen2.5-0.5B | 未公开（系列上限 18T） | 0.49B | — | — | 官方只给系列总量，未给单模型分配 | (Qwen2.5 技术报告 arXiv:2412.15115；Qwen2.5 官方博客) |
| Qwen2.5-1.5B | 18T | 1.54B | **11.7×** | 否 | 「Qwen2.5-1.5B 训练 18T」由 SmolLM2 论文转述 | (SmolLM2 论文 arXiv:2502.02737 §4 引言) |
| SmolLM2-1.7B | 11T（≈2 epoch） | 1.7B | **6.5×** | 否 | 明确说「偏离 Chinchilla 但换推理成本」 | (SmolLM2 论文 arXiv:2502.02737 §4) |
| SmolLM3-3B | 11.2T + 100B 长文 + 140B 推理 mid-training | 3B | **3.7×** | 否 | 3B 级更依赖 mid-training 而非堆 token | (SmolLM3 官方博客) |
| Llama-3.2-1B | 9T | 1.23B | **7.3×** | 否 | 从 8B 剪枝 + 8B/70B logits 蒸馏，等效 token 远大于名义值 | (Llama 3.2 MODEL_CARD.md；SmolLM2 论文 §4 亦引用该 9T) |
| Gemma-2-2B | 2T | 2.6B | **0.77×** | 否（严重欠训练，靠蒸馏） | 2B 与 9B 均为「用蒸馏模拟超出可用 token 的训练」 | (Gemma 2 技术报告 arXiv:2408.00118 §5、§7) |
| Gemma-3-1B | 2T | 1.0B | **2×** | 否（靠蒸馏） | 官方博客与报告一致给 2T | (Gemma 3 技术报告 arXiv:2503.19786 §2.2；Gemma 3 开发者博客 2025-03-12) |
| Phi-3-mini | 3.3T | 3.8B | **0.87×** | 否（靠合成数据） | 「过滤后的网页 + 合成数据」 | (Phi-3 技术报告 arXiv:2404.14219 摘要) |
| Phi-3.5-mini | 3.4T | 3.8B | **0.89×** | 否 | 512×H100 训练 10 天 | (HF model card `microsoft/Phi-3.5-mini-instruct`) |
| MiniCPM-2.4B | 1.1T | 2.44B | **0.45×** | 否 | 论文主推「WSD + 高 data-model ratio」，但绝对量很小 | (MiniCPM 论文 arXiv:2404.06395 Tab.2、§6.2) |
| MiniCPM3-4B | 未公开 | 4B | — | — | 官方页与 model card 均未给 token 数 | (OpenBMB 官方模型页；HF model card) |
| MiniCPM4-0.5B | 1T | 0.5B | **2×** | 否 | 主打端侧效率而非 token 规模 | (HF model card `openbmb/MiniCPM4-0.5B`) |
| OLMo-2-1B | 4T（stage1，1 epoch）+ 50B（stage2） | ≈1.5B | **≈2.7×** | 否 | 全开放数据（OLMo-mix-1124，3.9T） | (OLMo 2 论文 arXiv:2501.00656 §2、§4；HF model card) |
| LFM2-1.2B | 10T + 1T（32k mid-training） | 1.2B | **9.2×** | 否 | 「pre-trained for 10T at 4k，再 1T 高质+长文 32k」 | (LFM2 技术报告 arXiv:2511.23404 §4、§6) |

**关键判断**
- 真正 >20× 的只有 **Qwen3-0.6B（60×）**。其余「过训练」叙事多是把 **蒸馏 / 合成数据** 的等效算力没算进去。
- 1B 级 **实际可承受的 token 预算区间是 3T–36T**；低于 1T 的（MiniCPM-2.4B、Gemma-2-2B）必须有蒸馏或极高质量合成数据兜底，否则知识类基准会塌。
- **token/param 与「长文知识问答」能力没有单调关系**：Llama-3.2-1B（7.3×）长文 QA 弱于 Phi-3.5-mini（0.89×，但 128k LongRoPE + 长文 SFT）。数据形态 > token 数量。

---

## 4. 数据配比总表

> 说明：只填官方明确给出的百分比；「—」表示官方未给该维度。类别按各家自己的命名归类，跨模型不完全同构。

| 模型 | 网页 | 代码 | 数学 | 多语言 | 书籍/百科 | 合成数据 | 清洗/去重 | 来源 |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B/1.7B | 主体（未给比例） | 有（未给比例） | 有（S2 上采样 STEM/代码/推理） | **119 语种**，较 Qwen2.5 语言数 ×3、token ×2 | 有（books 明列） | 「数万亿 token」：Qwen2.5 / Qwen2.5-Math / Qwen2.5-Coder 合成教科书、QA、指令、代码；Qwen2.5-VL 抽取 PDF 文本 | 30T+ token 多语标注（教育价值/领域/安全）；**实例级**配比优化（非 domain 级）；具体去重算法未公开 | (Qwen3 技术报告 arXiv:2505.09388 §3.1–3.2) |
| Qwen2.5-0.5B/1.5B | 主体（降采样电商/社交/娱乐，上采样科技/学术） | 有（Qwen2.5-Coder 数据进预训练） | 有（Qwen2.5-Math 数据进预训练） | 29 语种 | 有 | Qwen2-72B + Qwen2-Math-72B 合成，并用通用 RM 与 Qwen2-Math-RM-72B 过滤 | Qwen2-Instruct 作质量打分器；13-gram LCS 去污染（与测试集重合即剔除） | (Qwen2.5 技术报告 arXiv:2412.15115 §3.1、§5；Qwen2.5 官方博客) |
| SmolLM2-1.7B | 分阶段：90% → 75% → ~76% → 58%；FineWeb-Edu/DCLM 比例 60/40 → 40/60 | 10% → 20% → Stack-Edu → **24%**（Stage4） | 0% → 5%（OWM）→ ~10% → **14%**（FineMath4+/InfiWebMath3+） | 未公开（英文为主） | Stage4 用 Cosmopedia v2 4%（30B 合成教科书/博客/故事）；长文阶段 Dolma books 占长文子集的 20% | Cosmopedia v2（合成）；AugGSM8K 0.02% | MinHash-LSH（single-band，10 hashes）去重；fastText 语种识别；Llama-3.1-70B 打标的分类器（FineWeb-Edu 式）；13-gram 去污染 | (SmolLM2 论文 arXiv:2502.02737 §3.2–3.4、§4.2–4.6) |
| SmolLM3-3B | **85% → 75% → 63%**，其中 **12% 为多语**（FineWeb2 / FineWeb2-HQ） | **12% → 15%（加 Stack-Edu）→ 24%**（Stack v2 16 语言 + PR + notebook + issues + StackExchange） | **3% → 10% → 13%**（FineMath3+/4+、InfiWebMath3+/4+、MegaMath、OpenMathReasoning） | 6 语（en/fr/es/de/it/pt），网页配比中含 12% 多语 | 未单列 | MegaMath（含 Qwen Q&A、Pro 合成重写、text-code 交错）；推理 mid-training 用 OpenThoughts3-1.2M + Nemotron 子集（35B token ×4 epoch ≈ 140B） | 沿用 SmolLM2 管线（datatrove）；文档内掩码（intra-document masking）；embedding 层去 weight decay 提升稳定性 | (SmolLM3 官方博客 huggingface.co/blog/smollm3) |
| Llama-3.2-1B | 「公开可得在线数据的新混合」（未给比例） | 未公开 | 未公开 | 8 种官方语言（en/de/fr/it/pt/hi/es/th） | 未公开 | 用 Llama-3.1-8B/70B 的 **logits 作 token 级目标**（预训练阶段蒸馏） | 未公开 | (Llama 3.2 MODEL_CARD.md) |
| Gemma-2-2B | 主体（「primarily-English」） | 有（未给比例） | 有（未给比例） | 未公开比例 | 未公开 | 2B/9B 用**蒸馏**替代 next-token prediction（teacher 为更大的 Gemma 2；9B 用 27B） | 未公开 | (Gemma 2 技术报告 arXiv:2408.00118 §5) |
| Gemma-3-1B | 主体（未给比例） | 有 | 有 | **140+ 语言**；预训练显式加入**单语 + 平行语料**，并按 Chung et al. 2023 处理语种不均衡 | 未公开 | 全系用蒸馏预训练；后训练再用大 instruct 模型蒸馏 | 未公开 | (Gemma 3 技术报告 arXiv:2503.19786 §2.2；Gemma 3 开发者博客) |
| Phi-3-mini | 「重度过滤的公开网页」 | 有（Python 为主，官方提示代码面窄） | 有 | 未公开 | 未公开 | **合成"教科书式"数据**（数学/编码/常识/世界知识/心智理论） | 过滤掉"事实型"内容（如某日球赛比分），为小模型留容量给推理 | (Phi-3 技术报告 arXiv:2404.14219；HF model card) |
| Phi-3.5-mini | 同 Phi-3，质量更高 | 有 | 有 | 23 种语言（官方列出） | 未公开 | 合成教科书数据 + 高质量 chat SFT | 未公开 | (HF model card `microsoft/Phi-3.5-mini-instruct`) |
| MiniCPM-2.4B | CommonCrawl 中/英 | 有 | 有 | 中文+英文为主 | 有 | 退火阶段混入高质量 SFT 数据 | 中文 CC 深度清洗；配比以论文 Fig.11 给出（正文未列百分比，故此处不填数字） | (MiniCPM 论文 arXiv:2404.06395 §6.2–6.3、Fig.11) |
| MiniCPM3-4B | 未公开 | 未公开 | 未公开 | 未公开（BPE 针对中英优化） | 未公开 | 未公开 | 官方仅称「智能过滤 + 去重」 | (OpenBMB 官方模型页；HF model card) |
| MiniCPM4-0.5B | 未公开 | 未公开 | 未公开 | 未公开 | 未公开 | 未公开 | 未公开 | (HF model card) |
| OLMo-2-1B | **>95% 来自网页**（DCLM-Baseline + FastText 过滤） | **2%** | mid-training 阶段加入 TuluMath/DolminoSynthMath/Metamath/GSM8K 等 | 未公开（英文为主） | 有（Wiki、学术/百科在 mid-training 扩充） | mid-training 含合成数学；FLAN 指令数据 | 频次词过滤（最高频词 >30% 或 top-2 >50% 即丢弃）；FastText top 7%；n-gram 去污染 | (OLMo 2 论文 arXiv:2501.00656 §2.1、§4；HF model card) |
| LFM2-1.2B | 未公开 | 未公开 | **约 7.4%** 数据分配（报告明示） | 多语混合（en/ar/zh/fr/de/ja/ko/es 等） | 未公开 | 有（含 on-policy 指令数据） | 未公开（采用 difficulty-ordered curriculum） | (LFM2 技术报告 arXiv:2511.23404 §4、§6.2、§8) |

---

## 5. 训练超参总表

| 模型 | 峰值 LR | warmup | 调度 | 全局 batch | 序列长度 | MoE | 硬件/时长 | 来源 |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B/1.7B | 未公开具体值（「按 scaling law 预测每个模型的最优 LR 与 batch」） | 未公开 | 三阶段：S1 恒定 → S2 加速衰减 → S3 长文阶段 | 未公开 | 4096（S1/S2）→ 32768（S3） | 否（0.6/1.7B 为 dense；30B-A3B/235B-A22B 才是 MoE） | 未公开 | (Qwen3 技术报告 arXiv:2505.09388 §3.2) |
| Qwen2.5-0.5B/1.5B | 未公开具体值（scaling law 预测；实验覆盖 44M–14B） | 未公开 | 两阶段：4096 预训练 → 长文扩展（ABF，θ 1e4→1e6） | 未公开 | 4096 → 32768 | 否 | 未公开 | (Qwen2.5 技术报告 arXiv:2412.15115 §3.2–3.3) |
| SmolLM2-1.7B | **5.0e-4** | 2000 step | **WSD**（stable + 最后 10% 线性衰减到 0） | ≈2M token | 2048（长文阶段 8K） | 否 | 256×H100，约 25 万美元 | (SmolLM2 论文 arXiv:2502.02737 §4.1、§4.6) |
| SmolLM3-3B | **2e-4** | 2000 step | **WSD**，最后 10% 线性衰减到 0 | **2.36M token** | 4096（长文 32K/64K） | 否 | 384×H100 × 24 天 | (SmolLM3 官方博客) |
| Llama-3.2-1B | 未公开 | 未公开 | 未公开 | 未公开 | 未公开（ctx 128K） | 否 | **370k GPU 小时**（H100-80GB） | (Llama 3.2 MODEL_CARD.md) |
| Gemma-2-2B | 未公开 | 未公开 | 未公开 | 未公开 | 未公开 | 否 | 2×16×16 TPUv5e = 512 chips | (Gemma 2 技术报告 arXiv:2408.00118 §6) |
| Gemma-3-1B | 未公开 | 未公开 | 未公开 | 未公开 | 未公开（32K） | 否 | 512 TPUv5e，16 数据并行 ×16 | (Gemma 3 技术报告 arXiv:2503.19786 §2.2 Tab.) |
| Phi-3-mini | 未公开 | 未公开 | 未公开 | 未公开 | 4K/128K | 否 | 未公开 | (Phi-3 技术报告 arXiv:2404.14219) |
| Phi-3.5-mini | 未公开 | 未公开 | 未公开 | 未公开 | 4K→128K | 否 | **512×H100-80G × 10 天** | (HF model card) |
| MiniCPM-2.4B | **0.01**（Tensor Program 缩放后的 base LR；2D 张量另行缩放） | 有（长度未公开） | **WSD**，退火用指数衰减，T=5000 step（≈20B token） | **3.93M token** | 4096 | 否 | 未公开 | (MiniCPM 论文 arXiv:2404.06395 §3.3、§6.2、Tab.2) |
| MiniCPM3-4B | 未公开 | 未公开 | 未公开 | 未公开 | 32K | 否（dense MLA） | 未公开 | (OpenBMB 官方页) |
| MiniCPM4-0.5B | 未公开 | 未公开 | 未公开 | 未公开 | 32K（InfLLM v2 稀疏） | 否 | 未公开 | (HF model card) |
| OLMo-2-1B | 未公开具体值 | 2000 step | 余弦衰减，标定到 5T token 时降至峰值 10% | 未公开 | 4096 | 否 | 未公开 | (OLMo 2 论文 arXiv:2501.00656 §2.2) |
| LFM2-1.2B | 未公开（mid-training 用「加速 LR 衰减」） | 未公开 | 两阶段：10T@4k → 1T@32k（LR 重启加速衰减） | 未公开 | 4096 → 32768 | 否（另有 8B-A1B MoE 变体） | 未公开 | (LFM2 技术报告 arXiv:2511.23404 §4) |

**超参侧的共性**
- **WSD 已成 1B 级默认**（SmolLM2/SmolLM3/MiniCPM/OLMo 余弦变体/Qwen3 三阶段本质都是"稳定段 + 衰减段"）；用 WSD 的核心收益是**可以从中间 checkpoint 随时切退火/领域适配**，不必预先定总步数（MiniCPM 论文 §4 有系统论证，并据此推出比 Chinchilla 更高的 data-model ratio）。
- **batch 与 LR 的量级参考**：1B–3B，batch 2M–4M token，峰值 LR 2e-4–1e-3（SmolLM3 2e-4 偏保守，MiniCPM 1e-2 是 Tensor Program 缩放后的 base LR，两者不可直接比较）。
- **MoE**：本文覆盖的 1B 级模型**没有用 MoE 的**；MoE 出现在 3B+ 变体（MiniCPM-MoE 4B activated、LFM2-8B-A1B、Qwen3-30B-A3B）。

---

## 6. 后训练总表

| 模型 | SFT 数据量 | 偏好/RL | 长文能力来源 | 来源 |
|---|---|---|---|---|
| Qwen3-0.6B/1.7B | 未公开条数；含长 CoT 冷启动 + thinking/non-thinking 融合 SFT | **强到弱蒸馏**（off-policy + on-policy 从大模型迁移），官方称「显著优于直接 RL」；另有 general RL | 预训练 S3 长文阶段（32K）+ 后训练长序列 | (Qwen3 技术报告 arXiv:2505.09388 §4.1–4.5) |
| Qwen2.5-0.5B/1.5B | **>1M 条**，2 epoch，seq 32768，LR 7e-6→7e-7，wd 0.1，clip 1.0 | **离线 DPO 150k 对**（1 epoch，LR 7e-7）+ **在线 GRPO**（每 query 采 8 条，2048 batch） | ① 长回复 SFT：对长文本用**回译**造 query 并限制输出长度，Qwen2 过滤；② 生成长度上限 8192；③ 长文 RL 不做（缺 reward） | (Qwen2.5 技术报告 arXiv:2412.15115 §4.1–4.4) |
| SmolLM2-1.7B | **SmolTalk 1.1M 条**（Magpie-Ultra 1M 三turn + Smol-Constraint 36k + 约 1M 摘要 + 600k 改写 + 数学 20% mix）；SFT 2 epoch，bs 128，seq 8192 | **DPO on UltraFeedback**（2 epoch，β=0.5，bs 128，seq 1024） | 预训练尾声把 2k→8k：40% 长文档（DCLM 10% / FineWeb-Edu 10% / **Dolma books 20%**）+ 60% Stage4 混合，RoPE θ=130k；HELMET/NIAH 验证 | (SmolLM2 论文 arXiv:2502.02737 §4.6、§5.1–5.2) |
| SmolLM3-3B | **1.8B token**（1B 非推理 + 0.8B 推理，12+10 个数据集），4 epoch ≈ 8B token，BFD packing，user turn 掩码 | **APO**（DPO 变体）：Tulu3 偏好集 + 合成偏好对（Qwen3-32B 为 chosen / Qwen3-0.6B 为 rejected） | 100B token 长文 mid-training（4k→32k→64k，RoPE θ 1.5M→5M）+ NoPE；APO 后 RULER 掉点，用**模型合并 0.9/0.1** 找回 128k 能力 | (SmolLM3 官方博客) |
| Llama-3.2-1B | 未公开 | **SFT + 拒绝采样 + DPO** 多轮 | 128K 上下文；NIAH 96.8，但 InfiniteBench longbook QA F1 **20.3**（说明长上下文≠长文综合） | (Llama 3.2 MODEL_CARD.md 基准表) |
| Gemma-2-2B | 未公开 | 行为克隆 + 蒸馏（teacher 生成回复）；RLHF 未详述 | 8K | (Gemma 2 技术报告 arXiv:2408.00118 §5) |
| Gemma-3-1B | 未公开 | **蒸馏（大 instruct 模型）+ RLHF + RLMF（数学）+ RLEF（代码执行反馈）** | 32K（1B 专属，其余 128K） | (Gemma 3 开发者博客；技术报告) |
| Phi-3-mini / 3.5-mini | 未公开条数 | Phi-3：SFT + DPO；Phi-3.5：**SFT + PPO + DPO** | 128K LongRoPE；RULER 平均 **84.1**（4K 94.3 → 128K 63.6），Qasper 41.9 | (Phi-3 技术报告；HF model card) |
| MiniCPM-2.4B | **≈6B token** SFT（退火阶段同分布、去掉预训练数据），LR 接退火末值，指数衰减 | MiniCPM-DPO 版本（论文提 family，细节另文） | 4K 原生；MiniCPM-128K 变体另训 | (MiniCPM 论文 arXiv:2404.06395 §6.2) |
| MiniCPM3-4B | 未公开 | 未公开 | 32K（LongRoPE） | (OpenBMB 官方页) |
| MiniCPM4-0.5B | 未公开 | 未公开 | InfLLM v2 可训练稀疏注意力（128K 只需 <5% token 相关性计算） | (HF model card) |
| OLMo-2-1B | 未公开条数（Tulu 系 SFT mix） | **DPO + RLVR**（13B 有 RLVR1；1B 走 SFT/DPO 主线） | 4K（OLMo 2 不做长文） | (OLMo 2 论文 arXiv:2501.00656 §6；HF model card) |
| LFM2-1.2B | **5.39M 条**（67 个来源；8B-A1B 为 9.24M/79 来源） | **length-normalized preference optimization**（DPO 变体）+ **模型合并** | 1T token 32K mid-training（含自然长文源） | (LFM2 技术报告 arXiv:2511.23404 §6.2–6.4) |

---

## 7. 逐模型详解（只写有信息增量的部分）

### 7.1 Qwen3-0.6B / Qwen3-1.7B（2025-04）

- **架构**：28 层是 0.6B 与 1.7B 共用，差别只在 hidden（1024 vs 2048）与 FFN。两者都 **tie embedding**、16 Q / 8 KV、head_dim 128、QK-Norm（Qwen2 的 QKV-bias 被移除）。词表 151,669（有效）/151,936（config）。
- **预训练三阶段**（这是本文档里最值得抄的课程表）：
  1. **General**：>30T token，seq 4096，覆盖 119 语种；
  2. **Reasoning**：+5T 更高质量 token，**提高 STEM/代码/推理/合成数据比例，并加速 LR 衰减**；
  3. **Long context**：数百 B token，seq 32768，长文语料构成 **75% 为 16,384–32,768 token 的文档 + 25% 为 4,096–16,384**，RoPE base 1e4→1e6（ABF）+ YaRN + DCA 做 4× 推理外推。
- **数据工程的两个亮点**：
  - 用 **Qwen2.5-VL 做 PDF 文本识别**、再用 Qwen2.5 精修，产出「数万亿 token」的高质量文本 —— 这是书籍/论文类长文知识进 1B 模型的现实路径；
  - 用 Qwen2.5 / Qwen2.5-Math / Qwen2.5-Coder 合成教科书、QA、指令、代码片段；配比优化做到**实例级**（在 30T+ token 上标注教育价值/领域/安全），而不是 domain 级。
- **后训练**：小模型（0.6B/1.7B/4B/8B）走 **strong-to-weak distillation**，同时用 off-policy 与 on-policy 蒸馏；官方明确「蒸馏在性能与训练效率上都优于 RL」。这意味着 1B 模型的 thinking 能力可以"买"来，不必自己跑 RL。
- **对我们的直接含义**：若目标是「长文知识问答」，Qwen3 的 S3 配方（长文文档 75% 集中在 16k–32k）比"把 4k 数据重复 8 遍"有效得多；而 0.6B 用 60× token 换来的是**通识**，不是长文组织能力。

### 7.2 Qwen2.5-0.5B / 1.5B（2024-12）

- 0.5B/1.5B 都是 **tie embedding + GQA（14/2、12/2）**，非嵌入参数 0.36B / 1.31B。ctx 32K、生成 8K。
- **数据**：系列 7T→18T；用 Qwen2-Instruct 当质量打分器；**降采样电商/社交/娱乐，上采样科技/学术**；把 Qwen2.5-Math、Qwen2.5-Coder 的数据直接放进预训练；合成数据用通用 RM + Qwen2-Math-RM-72B 过滤；**13-gram LCS 去污染**（重叠 ≥13 token 且 ≥60% 即删）。
- **长文能力的来源写得最清楚**（对我们最有用）：
  - SFT 阶段专门造**长回复数据**：对长文本用**回译（back-translation）生成 query**、加输出长度约束、用 Qwen2 过滤低质对；
  - SFT 用 **seq 32768、2 epoch、>1M 条**；生成上限从 2K 提到 8K；
  - 长文 RL **故意不做**（reward model 不适用），只在小指令上做 RL，官方称仍能提升长文对齐。
- **结论**：「1000+ token 完整解释」这种能力，Qwen2.5 是靠 **长输出 SFT（seq 32k）+ 回译造题** 得到的，不是靠预训练堆长文。

### 7.3 SmolLM2-1.7B（2024-11）

- **最完整公开的 1B 级数据配方**，四阶段（数字见 §4 表）：
  - S1（0–6T）：web 90%（FW-Edu/DCLM=60/40）+ code 10%；
  - S2（6–8T）：75 / 20 / 5（加入 OWM 数学）；
  - S3（8–10T）：math ~10%，FW/DCLM 调成 40/60，code 换 Stack-Edu；
  - S4（10–11T，退火）：web 58% + code 24% + math 14% + **Cosmopedia v2 4%**。
- 明确写出「**多阶段在线调配比**」的方法论（每阶段看 benchmark 再调），并给出成本 ≈ 25 万美元 —— 这正是 1B 项目做不起多次从头训练的替代方案。
- **长文**：从 Stage4 的中间 checkpoint 继续，**40% 长文档（≥8k）**：DCLM 10% + FineWeb-Edu 10% + **Dolma books 20%**，RoPE θ=130k，2k→8k；HELMET + NIAH 验证「几乎无退化」。
- **后训练**：SmolTalk 1.1M 条（Magpie-Ultra 用 Llama-3.1-405B 生成、Llama-3.1-8B/Llama-Guard-3-8B 过滤、ArmoRM 打分、gte-large 语义去重），SFT 2 epoch/seq 8192，DPO on UltraFeedback。
- **对我们的含义**：SmolLM2 是「1B 级 + 8k + 英文」的黄金基线；它证明了**书籍类长文只要 20% 的长文子集**就够撑住 HELMET，不必 100% 长文。

### 7.4 SmolLM3-3B（2025-07）

- 3B、36 层、GQA 16/4、**NoPE（每 4 层去 RoPE）**、tie embedding、6 语、128k（YaRN 2× 外推）。
- **配比三段**：85/12/3 → 75/15/10 → 63/24/13（web/code/math），web 内含 12% 多语。
- **超参**：batch 2.36M token、seq 4096、LR 2e-4、WSD（2000 warmup、末 10% 线性到 0）、384×H100×24 天。
- **mid-training 是新东西**：先 100B token 拉长上下文（50B 4k→32k，RoPE θ=1.5M；50B 32k→64k，θ=5M），再 35B token 推理 mid-training（OpenThoughts3-1.2M + Nemotron）×4 epoch ≈ 140B。
- **长文反直觉结论（重要）**：官方消融发现**额外上采样"长文专属数据"（代码仓库、书、长网页）并不能提升 RULER/HELMET**；靠 NoPE + 衰减阶段长序列 + 提高 RoPE θ 就够了。
- **SFT/对齐**：1.8B token（1B 非推理 + 0.8B 推理）/4 epoch；**APO** 偏好优化；APO 后 RULER 掉点，靠 **0.9×APO soup + 0.1×长文 mid-training checkpoint 线性合并**救回 128k —— 这是"对齐伤长文"的可复现解法。

### 7.5 Llama-3.2-1B（2024-09）

- 16 层、2048 hidden、32/8 GQA、head_dim 64、vocab 128,256、tie embedding、128k ctx、1.23B 参数。
- **训练方式**：从 Llama 3.1 8B **剪枝**得到 1B，再用 **8B/70B 的 logits 作 token 级目标**做预训练蒸馏，剪枝后继续蒸馏恢复性能；总计「up to 9T tokens」；370k GPU 小时。
- **能力画像（本文最重要的一条反例）**：NIAH 96.8（检索没问题），但 **InfiniteBench/En.QA longbook_qa F1 只有 20.3**、longbook_choice 38.0、多针召回 75.0。即 **128k 位置能力 ≠ 长文理解/综合**。
- **对我们的含义**：如果只做"长上下文扩展 + 检索评测"，会得到一个"能找针但讲不清全文"的模型；长文知识问答必须在 SFT 里教"如何组织 1000+ token 的解释"。

### 7.6 Gemma-2-2B（2024-08）

- 26 层、2304 hidden、8/4 GQA、head_dim 256、MLP 9216、vocab 256k、**总参 2.6B / 非嵌入 2.0B**（词表吃掉大量参数）、8k ctx。
- 架构特点：**local/global 交替**（sliding 4096）、attention logit soft-capping 50、final logit soft-capping 30。
- **训练范式**：2B 与 9B **用蒸馏替代 next-token prediction**（teacher 为更大的 Gemma 2 模型；9B 的 teacher 是 27B，2B 的主实验 teacher 规模报告未逐条列明，消融实验用 7B teacher），只训 2T token；论文专门论证「蒸馏让 2B 在 500B token 时超过从零训练」以及「token 数相同时蒸馏仍显著更好」。
- **对我们的含义**：若我们只有 1–2T token 级预算，**蒸馏是唯一能追上 10T 级 1B 模型的路径**；但蒸馏会限制"长尾知识"，对合同这种专业长尾领域反而不利（推测）。

### 7.7 Gemma-3-1B（2025-03）

- 1.0B（emb 302M + 非 emb 698M）、26 层、1152 hidden、**4 Q / 1 KV**、head_dim 256、vocab 262,144、32k ctx、5:1 local/global（window 512）。
- 预训练 **2T token**（全系 14T/12T/4T/2T），**蒸馏预训练**；显式加入**单语 + 平行语料**并做语种重平衡；覆盖 140+ 语言。
- 后训练四件套：**蒸馏 + RLHF + RLMF（数学）+ RLEF（代码执行反馈）**。
- **对我们的含义**：1B 用 262k 词表会把 30% 参数花在 embedding 上，且 4 Q/1 KV 在长文上 KV cache 极小 —— 如果我们的主战场是"长文 + 中英"，**大词表 + 极端 GQA 是合理的**（中文压缩率收益 > embedding 成本），但要注意 tie embedding 以省参数。

### 7.8 Phi-3-mini / Phi-3.5-mini（2024-04 / 2024-08）

- 3.8B、32 层、3072 hidden、32/32 MHA、vocab 32,064、**不 tie**、4k（LongRoPE 到 128k）。
- **数据哲学**：3.3T / 3.4T token，「重度过滤网页 + 合成教科书式数据」；刻意**剔除事实型内容**（"某天球赛比分"），把容量留给推理。这是"小模型不背百科、只学推理"的极端派。
- **长文**：Phi-3.5-mini 128k LongRoPE，RULER 平均 84.1（4K 94.3 / 128K 63.6），Qasper 41.9、GovReport 25.9、QMSum 21.3。
- **后训练**：Phi-3.5 = SFT + **PPO** + DPO；23 语支持。
- **对我们的含义**：Phi 系的"少背知识"路线和"合同审阅"需求冲突 —— 合同审阅要的是**长尾条款知识 + 精确引用**，不能靠推理硬扛。但 Phi-3.5 的 RULER 曲线说明：**128k 训练 + 4k 原生，128K 处仍有 63.6**，这对我们设定"合同 32k–64k 就够"的判断有参考价值。

### 7.9 MiniCPM-2.4B / MiniCPM3-4B / MiniCPM4-0.5B

- **MiniCPM-2.4B**：40 层、2304、36/36、**deep-and-thin**（比 Phi-2 深）、tie embedding、vocab 122,753、1.1T token、batch 3.93M、**base LR 0.01**（Tensor Program 缩放）、WSD 指数退火（T=5000 step≈20B token）、SFT ≈6B token。
  - 方法论贡献：**Model Wind Tunnel**（小模型上做超参/批大小/学习率实验，再迁移到大模型）+ **WSD 支持连续训练与领域适配** + 推出比 Chinchilla 更高的 data-model ratio。
- **MiniCPM3-4B**：62 层、2560、**MLA**（q_lora 768 / kv_lora 256）、vocab 73,448、32k（LongRoPE）；`scale_emb=12`、`scale_depth=1.4` 的深窄稳定化技巧。token 数**未公开**。
- **MiniCPM4-0.5B**：0.5B、24 层、1024、16/2、vocab 73,448、1T token、**InfLLM v2 可训练稀疏注意力**（128K 只需 <5% token 相关性计算）。是"端侧长文"路线。
- **对我们的含义**：MiniCPM 的 `scale_emb/scale_depth`、MLA、稀疏注意力都是 1B 级可借的工程手段；但它的**中文配比从未公开百分比**，不能直接抄。

### 7.10 OLMo-2-1B（2024-11 / 2025-04）

- 16 层、2048、16/16、vocab 100,352、**不 tie**、4k；4T token（stage1，1 epoch）+ 50B（stage2）。
- **预训练 mix 公开可下载**（OLMo-mix-1124，3.9T）：>95% 网页（DCLM-Baseline + FastText top 7%）、**2% 代码**；频次词过滤（最高频词 >30% 或 top-2 >50% 丢弃）；n-gram 去污染。
- **mid-training（Dolmino）**：高质量网页 ~50% + 数学/合成数学 + FLAN 指令，三种规模 50B/100B/300B 分别给 1B/7B/13B；**三个不同数据顺序的 checkpoint 做 soup** 稳定提升。
- **对我们的含义**：这是唯一**完全可复现数据管线**的 1B 基线，适合作为我们的"对照组"；其 2% 代码比例说明"1B 不需要很多代码"，但我们若要合同结构化输出，代码比例应上调。

### 7.11 LFM2-1.2B（2025-07 / 报告 2025-11）

- 1.2B、16 层（**6 层全注意力 + 10 层短卷积块**）、2048 hidden、32/8、vocab 65,536、32k。
- **两阶段预训练**：10T @ 4k → **1T @ 32k（含自然长文源，LR 加速衰减）**；数学数据分配 **7.4%**；多语混合（含中文）。
- **后训练三阶段**：SFT（**5.39M 条 / 67 个来源**）→ length-normalized preference optimization → **模型合并**；另有 tempered decoupled Top-K 蒸馏目标、按难度排序的 curriculum。
- **对我们的含义**：LFM2 证明 **1B 级也能吃 5M 条 SFT**（关键是配比与去重），且"合并"可以同时拿到对齐收益与长文能力 —— 与 SmolLM3 的 0.9/0.1 合并结论一致。**这是一条低成本提升多能力的实用技巧**。

---

## 8. 专项一：长文知识问答（1000+ token 的完整解释）

### 8.1 公开证据

| 证据 | 内容 | 说明 | 来源 |
|---|---|---|---|
| Qwen3 长文阶段 | 长文语料 **75% 为 16k–32k token 文档**，25% 为 4k–16k | 长文训练数据的"长度分布"被显式控制 | (Qwen3 技术报告 arXiv:2505.09388 §3.2) |
| SmolLM2 长文扩展 | 40% 长文档（DCLM 10% / FW-Edu 10% / **Dolma books 20%**）+ 60% 原 mix，RoPE θ=130k | 书籍是长文能力的核心载体 | (SmolLM2 论文 arXiv:2502.02737 §4.6) |
| SmolLM3 反例 | 额外上采样"长文专属数据"**没有**提升 RULER/HELMET | 长文能力主要来自位置编码 + 序列长度课程，而非堆长文数据 | (SmolLM3 官方博客) |
| Qwen2.5 长回复 | 回译造 query + 长度约束 + Qwen2 过滤；SFT seq 32768、2 epoch；生成上限 8K | **长输出能力是 SFT 教出来的** | (Qwen2.5 技术报告 arXiv:2412.15115 §4.1) |
| Llama-3.2-1B | NIAH 96.8 但 InfiniteBench longbook QA F1 20.3 | 检索 ≠ 综合解释 | (Llama 3.2 MODEL_CARD.md) |
| Phi-3.5-mini | RULER 84.1（4K 94.3 → 128K 63.6），Qasper 41.9 | 1B–4B 级长文 QA 的天花板量级 | (HF model card) |
| SmolLM2 后训练 | SFT seq **8192**、SmolTalk 含 摘要/改写 专项数据（~1M 摘要、600k 改写） | 摘要/改写数据是"长输出组织能力"的近亲任务 | (SmolLM2 论文 arXiv:2502.02737 §5.1.2) |

### 8.2 由证据推出的配方要点

1. **预训练**：长文不是"越多越好"，而是 **(a) 位置编码外推方案（ABF/YaRN/NoPE/LongRoPE）+ (b) 衰减阶段用 16k–32k 打包序列 + (c) 长文子集里书籍/百科占比 20%–30%**。SmolLM3 的负结果说明盲目上采样长文数据收益有限。
2. **SFT 才是关键**：
   - 必须有 **seq ≥ 16k（最好 32k）的 SFT**，且**只对 assistant 段计 loss**；
   - 训练样本的 **target 长度分布要覆盖 1k–8k token**，否则模型天然倾向 300 字收尾（Qwen2.5 明确把生成上限从 2K 提到 8K 才算解决）；
   - 造题方式：**从长文档回译生成问题**（Qwen2.5 做法）+ 大纲→分节展开 + 引用锚点（要求回答里带原文出处）。
3. **评测**：不能只看 NIAH/RULER，要加 **InfiniteBench longbook QA / HELMET / Qasper / GovReport**，否则会重演 Llama-3.2-1B 的"能找针、讲不清"。

---

## 9. 专项二：中英翻译

### 9.1 公开证据（按"配方完整度"排序）

| 模型/工作 | 翻译相关配方 | 数字 | 来源 |
|---|---|---|---|
| **Hunyuan-MT-7B**（2025-09，翻译专用，33 语） | ① 通用+MT 导向预训练：**1.3T token 多语语料（112 语，不含中英）**，质量模型按 Knowledge/Authenticity/Style 三维 0–2 打分；② MT 导向预训练混入**单语（mC4 等）+ 双语（OPUS 等）**，用 RegMix 式方法定比例，并 **replay 20% 原始预训练语料**防遗忘；③ SFT 两段：**≈3M 平行句**（Flores-200 dev、历年 WMT test、人工标注普通语—少数民族语、DeepSeek-V3 合成）+ 20% 通用/MT 指令 → 再用 **≈268k 高保真平行句**（many-shot ICL 过滤 + 人工复核）；④ RL：XCOMET-XXL + DeepSeek-V3(GEMBA) 双奖励；⑤ weak-to-strong RL 训练 Chimera 融合模型 | 1.3T；3M；268k；1056 个语言对 | (Hunyuan-MT 技术报告 arXiv:2509.05209 §3–5) |
| **ALMA**（2023-2024，7B/13B） | **两步法**：先在多语**单语**数据上继续预训练 → 再在**小规模高质量平行数据**上 SFT（13B 用 LoRA）。后续 CPO 工作在此之上加偏好优化 | 单语继续预训练 + 平行 SFT；CPO 仅用 **22K 平行句**即显著提升 | (ALMA 论文 arXiv:2309.11674；CPO 论文 arXiv:2401.08417 §1) |
| **Gemma-3** | 预训练显式加入**单语 + 平行语料**，并按 Chung et al. 2023 处理语种不均衡；140+ 语言；新分词器为多语优化 | 2T（1B） | (Gemma 3 技术报告 arXiv:2503.19786 §2.2；Gemma 3 开发者博客) |
| **Qwen2.5** | 跨语言迁移 SFT：用**翻译模型把高资源语指令翻成低资源语**，再校验语义一致性；Flores-101 5-shot 评测 | 29 语 | (Qwen2.5 技术报告 arXiv:2412.15115 §4.1(7)、§5.1) |
| **Qwen3** | 语言数 29→**119**，多语数据显著扩容 | 36T | (Qwen3 技术报告 arXiv:2505.09388 §1、§3.1) |
| **SmolLM3** | 网页配比中 **12% 为多语**（6 语），Flores-200 / Belebele 评测 | 11.2T | (SmolLM3 官方博客) |
| **Llama-3.2-1B** | 官方支持 8 语（含 en/de/fr/it/pt/hi/es/th），未公开比例 | 9T | (Llama 3.2 MODEL_CARD.md) |

### 9.2 由证据推出的结论

1. **平行语料不该只在 SFT**：Gemma-3 把 parallel data 放进预训练，Hunyuan-MT 把 parallel 放进 MT 导向预训练并 **replay 20%** 防遗忘。对 1B 模型，**预训练 4%–12% 平行语料 + SFT 专项** 是稳妥组合。
2. **SFT 的"质量 > 数量"在翻译上极其明显**：Hunyuan-MT 第一段 3M、第二段只 268k；ALMA 的 CPO 只用 22K 对。对 1B，**中英平行 SFT 10 万–30 万条足够**，但要求：人工/模型双重校验、去除"reference 本身很差"的样本（ALMA 论文专门指出 FLORES 参考译文可能不如模型输出）。
3. **必须做"文档级"翻译数据**：句级平行语料训不出合同级翻译（术语一致、指代、版式）。建议 20%–30% 的翻译 SFT 用 2k–8k token 的段落/文档对。
4. **解码与评测**：翻译要用 COMET/XCOMET（无参考）+ chrF/BLEU 双轨；纯 BLEU 会奖励"保守直译"，对合同/技术文本反而有害。

---

## 10. 专项三：合同/法律文书审阅

### 10.1 现状：**没有任何主流 1B 开源模型专门做合同审阅**

- 2024–2026 的 1B 级发布（Qwen3-0.6B、Gemma-3-1B、Llama-3.2-1B、SmolLM2/3、Phi-3/3.5、MiniCPM 系、OLMo-2-1B、LFM2-1.2B）**均未把法律/合同列为目标能力**，官方材料无法律数据配比。
- 最接近的可对标工作：
  - **SaulLM-7B**（法律专用）：在 **300 亿 token 英文法律语料**（美/加/英/欧多法域，来自 EDGAR 合同、判例、立法、当事人陈述等）上继续预训练；SFT 用**通用 + 法律指令**，并从法律文书元数据**合成多轮法律对话**；重要负面结果：**通用 DPO 在法律 OOD 任务上反而掉点**。 | 来源：(SaulLM 论文 arXiv:2403.03883 §3–5)
  - **CUAD**（合同审阅基准）：**510 份合同、13,000+ 专家标注、41 类条款**，全部来自 SEC EDGAR；标注者受 70–100 小时法律训练；任务是从长合同里抽取"应被审阅的条款片段"。基线：DeBERTa-xlarge 的 P@80%R 仅 **44.0**。 | 来源：(CUAD 论文 arXiv:2103.06268)
  - 相关数据：LEDGAR（条款分类）、ContractNLI（NDA 条款蕴含）、LegalBench（162 任务）。

### 10.2 合同审阅实际需要的数据（工程判断，标注"推测/建议"）

| 能力 | 数据形态 | 规模建议（1B 级，推测） | 作用 |
|---|---|---|---|
| 条款识别/抽取 | 真实合同 + 条款级 span 标注（CUAD 式） | 2k–5k 份合同，10k–30k 标注 | 定位"责任上限/终止/管辖/保密"等条款 |
| 风险判断 | (合同, 条款, 风险标签, 理由) | 20k–50k 条 | 判断"对谁不利、为什么" |
| 缺失条款检测 | 合同 + 应含条款清单 + 缺失项 | 5k–10k | 合同审阅的高价值场景（比抽取更难） |
| 修改建议（redline） | (原文, 建议改写, 依据) 成对 | 10k–20k | 输出"改成什么" |
| 长文摘要/问答 | 合同+问题→带引用的长回答 | 10k–20k | 支撑"1000+ token 解释" |
| 合成合同 | 模板+参数化生成+注入风险条款 | 真实:合成 ≈ 1:0.5–1 | 补长尾条款与罕见风险 |

**关键工艺（推测）**：
- 合同必须**脱敏**（EDGAR 公开合同 + 客户授权合同），并做 **模板级去重**（同一律所模板会大量重复，MinHash 按条款块去重比文档级更有效）；
- **合成合同的正确用法是"注入受控缺陷"**：以真实合同为骨架，定向替换/删除某类条款，自动得到 (缺陷, 定位, 解释, 修订) 四元组；这比"让大模型凭空写合同"可靠得多；
- **RL/DPO 要慎用**：SaulLM 的负面结果说明通用偏好数据会破坏专业任务；若做 DPO，偏好对必须由**法律专家或强模型 + 规则校验**构造，且混入 20%–30% 通用数据防退化。

---

## 11. 三个问题的直接回答

### 11.1 1B 级做「长文知识问答（1000+ token 完整解释）」要什么配比与后训练？

**预训练（按 token 计）**
- 总量：**150B–400B token（100×–300×）**；若只能 20–50B，必须配合蒸馏（Gemma-3-1B 路线）。
- 组成建议（占比）：网页 45%（中 25 / 英 20）｜书籍/教材/百科 **15%**｜长文档（≥8k，自然长文）10%｜代码 10%｜数学/STEM 8%｜平行语料 5%｜法律合同 4%｜合成教科书/长解释 3%。
- **长文课程**：主体 4k 训到 ~85% token，最后 10%–15% 用 **16k–32k 打包**；长文子集里 **书籍 ≥25%**（对齐 SmolLM2 的 20% books + Qwen3 的 75% 长文档分布）。
- 位置编码：RoPE θ 1e6 + YaRN（或 ABF），1B 无需 NoPE 也能到 32k（NoPE 是 3B 上的收益）。

**后训练**
- SFT **40 万–80 万条**，其中**长输出样本（target ≥1k token）占 15%–25%**；seq 16k–32k、只对 assistant 计 loss；造题用「长文档回译 + 大纲展开 + 引用锚点」。
- 摘要/改写专项数据 5%–10%（SmolLM2 的 Smol-Summarization / Smol-Rewrite 是现成范式）。
- DPO 2 万–5 万对，偏好维度：事实一致性（有引用 > 无引用）、结构完整（分节/小结）、长度合规。
- 评测：InfiniteBench longbook QA、HELMET、Qasper、GovReport + 自建"1000 token 解释"人工评分。

### 11.2 做「中英翻译」要什么数据？

- **预训练**：平行语料 **4%–12%**（zh↔en 双向为主，混入 10%–20% 其他语对做正则）；单语中文比例要够（≥25%），否则中文侧表达会"翻译腔"。参考 Gemma-3（parallel in pretraining）与 Hunyuan-MT（MT 导向预训练 + 20% replay）。
- **SFT**：**10 万–30 万条**平行 SFT，分两段（粗→精）：第一段大规模多来源（含合成），第二段 2 万–5 万条**高保真**（人工校验/强模型 many-shot 过滤）。
  - 其中 **20%–30% 为文档级（2k–8k token）**；10% 为"带术语表/风格约束"的指令式翻译；5% 为"译后编辑/错误纠正"。
- **偏好优化**：DPO/CPO 1 万–3 万对（好译 vs 差译），ALMA-CPO 证明 22K 对即可见效。
- **评测**：XCOMET/COMET-KIWI + chrF，外加 **术语一致性与数字/日期保真**专项集（合同场景必备）。

### 11.3 做「合同审阅」靠什么数据？

- **真实合同（脱敏）** 是骨架：条款抽取标注（CUAD 式 41 类）+ 风险标签 + 修订对；建议 2k–5k 份合同、10k–30k 标注。
- **合成合同** 用于补长尾：以真实合同为模板注入受控缺陷，产出 (缺陷, 定位, 解释, 修订) 四元组；真实:合成 ≈ **1:0.5–1**（推测）。
- **SFT 是主战场**，不是预训练：预训练只需 3%–5% 法律语料打底（SaulLM 用 30B 法律 token 继续预训练，1B 级按比例缩到 2B–10B token 即可），真正的能力来自**条款级 SFT + 长文引用式回答 SFT + 缺失条款检测 SFT**。
- **不要照搬通用 DPO**（SaulLM 负面结果）；如做偏好优化，偏好对必须专业构造并混 20%–30% 通用数据。

---

## 12. 对我们的 1B 项目的启示

> 假设：目标模型 **1.0–1.3B 参数、tie embedding、vocab 100k–150k、GQA 8 KV 头、ctx 32k（训练）/64k（YaRN 外推）**；总算力允许 **200B–400B token** 的预训练 + 一次 mid-training + 一轮 SFT/DPO。

### 12.1 架构与 token 预算（先定这两个，再谈数据）

| 决策 | 建议 | 依据 |
|---|---|---|
| 参数量 | 1.2B（非嵌入 ~0.9B） | 1B 级里 1.2–1.7B 是"能力/成本"拐点（SmolLM2-1.7B、LFM2-1.2B、Qwen3-1.7B 都在此区间） |
| 词表 | 128k（中英各 ~45k + 代码/符号 + 预留） | Qwen 151,936 / Llama 128,256 / Gemma 262k 的折中；tie embedding 后 embedding 成本 ≈ 128k×2048 ≈ 262M（约 22%） |
| 注意力 | GQA 16 Q / 4–8 KV，head_dim 128 | Qwen3-1.7B（16/8）、Llama-3.2-1B（32/8）、SmolLM3（16/4） |
| 位置编码 | RoPE θ=1e6 + YaRN 2× | Qwen2.5/Qwen3/SmolLM3 一致做法 |
| 预训练 token | **300B（≈250×）**；下限 150B | 20× 是 Chinchilla 下限，100×+ 才进入"小模型专家化"区间；300B 是质量与成本的平衡点（SmolLM2 11T/1.7B=6.5× 但英文单语，我们要三语种+专业域，需更高倍数） |

### 12.2 预训练配比（分三段，总 300B token）

**Stage A｜基础段（0 → 255B，85%）**：seq 4096

| 数据类 | 占比 | 说明 |
|---|---|---|
| 中文网页（高质量） | 26% | 用 Llama-3.3-70B 打分的 edu 分类器（FineWeb-Edu 范式）+ 中文启发式规则 |
| 英文网页 | 20% | FineWeb-Edu + DCLM 混合（SmolLM2 的 60/40 → 40/60 经验） |
| 书籍/教材/百科 | 12% | 中英各半；长文知识问答的"骨架" |
| 代码 | 10% | 含 20% 中文注释代码；合同结构化输出需要 |
| 数学/STEM | 7% | 合成 + FineMath 类 |
| 平行语料（zh↔en 为主） | 5% | 双向；含 20% 文档级 |
| 法律/合同/公文 | 4% | 脱敏真实合同 + 法规 + 裁判文书；**预训练只打底** |
| 长文档（≥8k，自然长文） | 8% | 与书籍不重叠：年报、招股书、技术白皮书、会议记录 |
| 合成教科书/长解释 | 8% | 大纲→分节展开；带引用锚点；用强模型生成 + 规则/模型双过滤 |

**Stage B｜退火段（255B → 285B，10%）**：seq 8192–16384，LR 线性衰减

| 数据类 | 占比 | 变化 |
|---|---|---|
| 中/英网页 | 30% | 只用最高质量分位（top 10%） |
| 书籍/教材 | 12% | 不变 |
| 长文档 | 15% | 上调；16k 打包 |
| 平行语料 | 12% | 上调，质量优先 |
| 法律/合同 | 8% | 上调 |
| 数学/代码 | 10% | 代码 6% + 数学 4% |
| 合成长解释 QA | 8% | 与 SFT 同分布，提前"预热"长输出 |
| 指令/对话（预训练式） | 5% | 为 SFT 做接口对齐 |

**Stage C｜长文 + 领域 mid-training（285B → 300B，5%）**：seq 32768

- 三类各 1/3：**长文知识 QA 语料**（长文档 + 回译问题 + 长回答）、**文档级翻译对**（2k–8k）、**合同审阅四元组**（缺陷/定位/解释/修订）。
- 这一步对应 Qwen3 的 S3、SmolLM3 的 long-context mid-training、LFM2 的 1T@32k —— **是"能力成型"的关键 5%**。

### 12.3 后训练（SFT + DPO）

| 数据块 | 条数 | 关键要求 |
|---|---|---|
| 通用对话/指令 | 250k | 多样性 > 数量；含工具/JSON |
| **长文知识问答（1k–8k token 回答）** | 60k | 必须带**引用锚点**与分节结构；20% 为"多文档综合" |
| **中英翻译（句级 + 文档级）** | 120k | 文档级 ≥25%；含术语表约束、译后编辑 |
| **合同审阅** | 40k | 条款抽取 15k / 风险判断 10k / 缺失检测 5k / redline 10k |
| 摘要/改写 | 40k | SmolLM2 的 Smol-Summarization/Rewrite 范式 |
| 安全/拒答 | 20k | 法律建议免责、越权请求 |
| 合计 | **≈530k** | 2–3 epoch，seq 32768，只对 assistant 计 loss，LR 1e-5→1e-6 |

- **DPO**：30k–60k 对，三个维度各 1/3（翻译偏好、长文事实性/结构、合同合规与引用准确）；β=0.1–0.5；**必须混 20%–30% 通用偏好数据**防退化（SaulLM 的教训）。
- **可选**：一次"能力合并"（0.9×对齐后模型 + 0.1×长文中训练 checkpoint），SmolLM3 用这招救回 RULER；LFM2 用同类 merging 收尾。

### 12.4 数据工程清单（照做即可）

1. **语言识别**：fastText lid176，中文阈值放宽（简繁/中英混排常见）。
2. **质量过滤**：教育价值分类器（Llama-3.3-70B 打标 → fastText/deberta 蒸馏），中文另加"公文/合同"启发式（条款编号、定义条款密度、甲乙双方）。
3. **去重**：文档级 MinHash-LSH（5-gram，10 hashes，Jaccard 0.8）；**合同额外做条款块级去重**（同一模板会被文档级去重漏掉）。
4. **去污染**：13-gram LCS（与评测集重叠 ≥13 token 且 ≥60% 即删），覆盖 CUAD/LegalBench/Flores/InfiniteBench。
5. **PII/脱敏**：合同实体（公司名、金额、日期、人名）做一致性替换，保留结构。
6. **长度分桶**：把语料按 token 长度分桶（<2k / 2k–8k / 8k–16k / 16k–32k），按阶段配额采样（长文阶段 75% 取 ≥16k，对齐 Qwen3）。

### 12.5 评测（三条线，缺一不可）

| 线 | 指标 | 参考基线 |
|---|---|---|
| 长文知识问答 | InfiniteBench longbook QA/choice、HELMET、Qasper、GovReport + 自建 200 题"1000 token 解释"人工评分 | Llama-3.2-1B: longbook QA F1 20.3（下限）；Phi-3.5-mini: Qasper 41.9（上限参考） |
| 中英翻译 | XCOMET-XXL、COMET-KIWI、chrF++、术语一致率、数字/日期保真率 | Hunyuan-MT-7B: WMT24pp XCOMET-XXL 0.8585（强上界） |
| 合同审阅 | CUAD 式 P@80%R、条款抽取 F1、缺失条款召回、redline 人工通过率 | CUAD 论文 DeBERTa-xlarge P@80%R 44.0（非生成式基线） |

---

## 13. 未公开 / 未核实清单（避免二次引用时出错）

| 项 | 状态 |
|---|---|
| Qwen3 各尺寸的峰值 LR、batch、warmup | **未公开**（仅称"按 scaling law 预测最优 LR 与 batch"） |
| Qwen2.5-0.5B 单独的训练 token 数 | **未公开**（只给系列上限 18T） |
| Qwen 系具体去重算法 | **未公开**（只披露 13-gram 去污染与质量分类器） |
| Llama-3.2-1B 的数据配比、LR、batch | **未公开** |
| Gemma-2/3 的数据配比、LR、batch | **未公开** |
| Gemma-3-1B 是否 tie embedding | **推算为是**（报告参数表 emb 302M 只计一次） |
| MiniCPM3-4B 的训练 token 数 | **未公开** |
| MiniCPM 系法律/合同数据 | **无**（官方未提） |
| Falcon3-1B（2024-12）、Gemma-3-270M（2025-08） | 本次**未纳入**（未找到可核实的一手 token/配比数字） |
| Phi-3-mini 是否用 DPO | 技术报告描述为 SFT + 偏好优化；具体算法细节**未逐条核实** |
| 合同审阅的"真实:合成"比例、各能力数据量 | **推测/建议**（§10.2、§12.3），无公开一手依据 |

---

## 14. 参考来源

**技术报告 / 论文**
1. Qwen3 Technical Report, arXiv:2505.09388 — https://arxiv.org/abs/2505.09388
2. Qwen2.5 Technical Report, arXiv:2412.15115 — https://arxiv.org/abs/2412.15115
3. SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model, arXiv:2502.02737 — https://arxiv.org/abs/2502.02737
4. Gemma 2: Improving Open Language Models at a Practical Size, arXiv:2408.00118 — https://arxiv.org/abs/2408.00118
5. Gemma 3 Technical Report, arXiv:2503.19786 — https://arxiv.org/abs/2503.19786
6. Phi-3 Technical Report, arXiv:2404.14219 — https://arxiv.org/abs/2404.14219
7. MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies, arXiv:2404.06395 — https://arxiv.org/abs/2404.06395
8. OLMo 2: The Best Fully Open Language Model, arXiv:2501.00656 — https://arxiv.org/abs/2501.00656
9. LFM2 Technical Report, arXiv:2511.23404 — https://arxiv.org/abs/2511.23404
10. Hunyuan-MT Technical Report, arXiv:2509.05209 — https://arxiv.org/abs/2509.05209
11. SaulLM-7B: A Pioneering Large Language Model for Law, arXiv:2403.03883 — https://arxiv.org/abs/2403.03883
12. CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review, arXiv:2103.06268 — https://arxiv.org/abs/2103.06268
13. ALMA: A Paradigm Shift in Machine Translation, arXiv:2309.11674 — https://arxiv.org/abs/2309.11674
14. Contrastive Preference Optimization (CPO), arXiv:2401.08417 — https://arxiv.org/abs/2401.08417

**官方博客 / model card / config**
15. SmolLM3 官方博客（2025-07-08）— https://huggingface.co/blog/smollm3
16. Qwen2.5 官方博客 — https://qwenlm.github.io/blog/qwen2.5-llm/
17. Gemma 3 开发者博客（2025-03-12）— https://developers.googleblog.com/en/introducing-gemma3/
18. Llama 3.2 官方 model card — https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/MODEL_CARD.md
19. Phi-3.5-mini-instruct model card — https://huggingface.co/microsoft/Phi-3.5-mini-instruct
20. MiniCPM3-4B 官方模型页 — https://openbmb.cn/en/model/minicpm3-4b
21. MiniCPM4-0.5B model card — https://huggingface.co/openbmb/MiniCPM4-0.5B
22. HF `config.json`：`Qwen/Qwen3-0.6B`、`Qwen/Qwen3-1.7B`、`Qwen/Qwen2.5-0.5B`、`Qwen/Qwen2.5-1.5B`、`HuggingFaceTB/SmolLM2-1.7B`、`HuggingFaceTB/SmolLM3-3B`、`microsoft/Phi-3-mini-4k-instruct`、`microsoft/Phi-3.5-mini-instruct`、`openbmb/MiniCPM-2B-sft-bf16`、`openbmb/MiniCPM3-4B`、`openbmb/MiniCPM4-0.5B`、`allenai/OLMo-2-0425-1B`、`LiquidAI/LFM2-1.2B`；Gemma/Llama 因 gated，用社区镜像 config（`unsloth/gemma-2-2b`、`unsloth/gemma-3-1b-it`、`unsloth/Llama-3.2-1B`）核对，架构字段与官方报告一致。

> 说明：第 22 项中 Gemma 与 Llama 的 config 来自社区镜像（官方仓库需授权），字段已与官方技术报告/model card 交叉核对；若需引用到对外文档，建议替换为官方仓库链接。
