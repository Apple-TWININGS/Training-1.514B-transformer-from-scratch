# UltraData-SFT-2605 未用 SFT 数据盘点：还能用什么（2026-12-30）

> 问题：MiniCPM / UltraData-SFT-2605 的 SFT 数据里，除了已用的 IF no_think、Math think、Code think，还有哪些值得用？给出精确库存、分片体检、评测重叠与下一步建议。
> 结论先行：**① 最稳的下一步是 IF think**（与已用 IF no_think 同量级、同 token 形态，直接续 IF 专项）；**② 最值得新开的是 Chinese-general no_think**（中文考试型 QA，最贴近 CMMLU / 610 knowledge，但名字里的“general”不是聊天）；**③ Knowledge split 是英文选择题**，不是 CMMLU 的对口数据；**④ Math no_think 是长解竞赛题，不是短答算术，且分片里有 ASDiv 泄漏**；**⑤ story 臂没有可用的 UltraData 数据**。
> 范围：只读盘点。未训练、未删除权重/数据；只新增本报告与 `ops/data/_profile_ultradata_unused.py`；统计数据在 `%TEMP%\ultradata_unused_profile\`（未入库）。
> 关联：[IF 数据记录](ultradata-sft-2605-if-20261229.md) · [IF 结果](../bench/ultradata-if-20261230.md) · [V41 专家](../bench/v41-v27style-experts-20261230.md) · [V42 GSM](../bench/v42-gsm-specialist-20261230.md) · [V39 负结果](../bench/v39-fullparam-experts-20261230.md)。
> 覆盖口径：每种未用 split 只体检了**本地 1 个 raw 分片（10,000 行）**；本地 9 个分片共 90,000 行 = 卡上 15,036,178 行的 **0.60%**。所有“分片级”数字精确；**不能直接外推到全量 split**。
> **更正（2026-12-30 构建时）**：原 §4/§6 的 IF think “48 行 near / 43 行 eval drop / 9,312 可用”来自只取 **top-5 候选**的近似匹配；长 IF prompt 会让 IFEval 通用指令 shingle 排在前面，漏掉真正的 610 gold 题。改用**全候选**匹配后：**45 个唯一 gold prompt（50 行 raw，含 5 个重复 prompt）命中 610-v3en；严格 clean = 9,310 行（eval drop 45）**，对应 mix = 20,690 replay + 9,310 = 30,000（见 §8）。CG no_think 不变（3 个 CMMLU near、9,814 行）。已用 IF no_think 的 32 行 gold 在全候选下不变。

## 0. 结论先行

| 优先级 | 数据 | 角色 | 是否值得 | 一句话理由 |
|---|---|---|---|---|
| **P1** | **IF think**（9,310 可用；构建时严格 all-candidate 审计） | IF 专项 / 追加数据 | **值得，先做** | 已证明 IF no_think 有 IFEval 专项信号；think 分片长度、语言、答案形态几乎一样，可直接 1:1 替换/扩量；先过严格评测筛查 |
| **P2** | **Chinese-general no_think**（9,814 可用） | 中文 knowledge / 考试型 QA | **最值得新开** | 98% 中文、约 1/3 是 A–D 四选一、4K 安全；最贴近 CMMLU-150 与 610 knowledge（均为中文）；但它是考试题不是聊天 |
| **P3** | **Chinese-general think**（9,723 可用） | 中文推理 / 与 P2 合并 | 可选 | 同族内容，长尾更长；单独做臂或与 P2 去重合并（63 个重复 prompt） |
| **P4** | **Knowledge no_think / think**（9,479 / 9,771 可用） | 英文知识 / 英文选择题或长解 | 低优先 | **100% 英文**、选项多为 8+ 项（A–J）；不是 CMMLU / 610 knowledge 的对口数据；no_think 还有 `/no_think` 模板残留；think 很重（9.14M token） |
| **P5** | **Math no_think**（7,092 可用） | 长解数学（非短答） | 不推荐 | p50 925 token、1,540/10k >4096；**4 exact + 1 near ASDiv 泄漏**；不是 GSM8K 的短答算术，不能补 V42 的缺口 |
| — | **Code think**（6,046，已用） | code | 不推荐追加 | 本地分片已用尽；33% 重复 prompt；更多 shard 很重；当前无 code 短板 |
| — | **Multi-lang-Math / Multi-lang-Knowledge** | 多语数学 / 知识 | 不优先 | 无本地分片；需 gated token；当前评测没有多语数学/知识面板；镜像的 8k–32k 切片全部 >4K |
| — | **story 臂** | 叙事 | **不适用** | 没有 story/creative split；Chinese-general 是考试题，不是故事；不要为 V44 故事臂用 UltraData |

- **总量不是瓶颈，域匹配才是**：未用的 6 个 raw 分片共 60,000 行，按现有 IF 过滤规则仍保留 **55,191 行 / 28.79M token**（约为 IF 臂实际训练位置 4.92M 的 5.9 倍）。但其中只有 Chinese-general 系列对口中文知识，IF think 对口 IF，其余大多域不对口。
- **“think / no_think”不是可靠的长度/格式标签**：IF think 的答案比 IF no_think 更短；Knowledge no_think 有 49% 的答案是“空 `<think></think>` + 长解析”；Math no_think 是长步进解。**必须按 split 体检后再定角色，不能按名字推断。**
- **已用数据里也有一个评测卫生问题**：已用的 IF no_think 9,308 行里有 **32 行**的 prompt 内嵌了 610-v3en 的同一道题（“What is the chemical symbol for gold?”，supp id 2151，english 维）；旧筛选只做 train→eval，没有抓到。详见 §4，建议后续 IF 数据统一用双向严格筛查。

## 1. 已用 vs 未用（精确）

“已用行数”= 进入过训练 mix 的**唯一 clean 行**（V39 / V41 / V42 复用同一批 clean 文件，不重复计数）。`raw` = 本地 `.cache/ultradata_sft2605/raw/` 的未过滤原始分片。

| Config / split | 卡上行数 | 已用 clean 行 | 用在哪些臂 | 本地 raw（分片 / 行数） | raw 覆盖该 split |
|---|---:|---:|---|---|---:|
| Math / think | 2,499,830 | **9,958** | V39 math_cot（45% budget，用 7,331 行 / 2.025M token）、V41 math（全部 9,958）、V42 GSM（去重后 9,690） | part-001-of-250 / 10,000 | 0.40% |
| Math / no_think | 2,999,644 | 0 | — | part-001-of-300 / 10,000 | 0.33% |
| Code / think | 2,788,465 | **6,046** | V39 tool_code（25% budget，用 1,167 行 / 1.25M token，按 token 选）、V41 tool（全部 6,046） | part-001-of-279 / 10,000 | 0.36% |
| Code / no_think | 3,000,000 | 0 | — | 无 | 0 |
| Knowledge / think | 499,667 | 0 | — | part-01-of-50 / 10,000 | 2.00% |
| Knowledge / no_think | 800,000 | 0 | — | part-01-of-80 / 10,000 | 1.25% |
| Chinese-general / think | 499,954 | 0 | — | part-01-of-50 / 10,000 | 2.00% |
| Chinese-general / no_think | 500,000 | 0 | — | part-01-of-50 / 10,000 | 2.00% |
| IF / think | 199,883 | 0 | — | part-01-of-20 / 10,000 | 5.00% |
| IF / no_think | 199,991 | **9,308** | UltraData IF arm（20,692 replay + 9,308；1,200 步） | part-01-of-20 / 10,000 | 5.00% |
| Multi-lang-Math / no_think | 549,230 | 0 | — | 无 | 0 |
| Multi-lang-Knowledge / no_think | 499,514 | 0 | — | 无 | 0 |
| **合计** | **15,036,178** | **25,312** | 3 个 clean 文件 | **9 分片 / 90,000 行** | **0.60%** |

- 已用 25,312 行 = 9,308 + 9,958 + 6,046（卡上 0.17%）；本地 90,000 raw 行中 30,000 已用、**60,000 未用**（0.40%）；未用 6 分片是 IF think、Knowledge ×2、Chinese-general ×2、Math no_think。
- V39 的两次使用是 clean 文件的子集：math_cot 取 **7,331/9,958** 行（2.025M token，45% budget），tool_code 取 **1,167/6,046** 行（1.25M token，25% budget，按 token 选）；V41 两臂才用满 9,958 / 6,046。见 `docs/bench/v39-fullparam-experts-20261230.md` §1.1。
- **口径修正（重要）**：`ultradata_code_think_clean.jsonl` 实际是 **6,046 行 / 6,278,411 token**，不是此前口径的 9,690；远程 `v41/v41_tool_code_mix.summary.json` 的 `source_rows.ultradata_code_think_clean = 6046` 可直接核对。Math think 是 **9,958** 行（V41 全用）；V42 的 `v42_gsm_domain_summary.json` 显示 UltraData 为 **9,690**（7,473 GSM-EN + 1,500 GSM-CN + 9,958，去重 268 后 = 18,663）。IF 是 9,308。
- 三条使用链的远程证据（只读）：
  - `/root/autodl-tmp/quality_new_experts/v41/v41_math_mix.summary.json`：`ultradata_math_think_clean.jsonl: 9958`；
  - `/root/autodl-tmp/quality_new_experts/v41/v41_tool_code_mix.summary.json`：`ultradata_code_think_clean.jsonl: 6046`；
  - `/root/autodl-tmp/quality_new_experts/v42/v42_gsm_domain_summary.json`：`ultradata_math_think: 9690`。
- 本地 3 个 clean 文件的 token 汇总（用于 §6 的配比估算）：IF no_think 9,308 行 / answer 1,796,105 / total 2,328,389；Math think 9,958 / 2,083,858 / 2,769,204；Code think 6,046 / 3,358,603 / 6,278,411。V41 tool mix 与 IF arm 都是把对应 clean 文件直接混入。

## 2. 未用分片体检（10k raw / split；65k tokenizer）

方法：`ops/data/_profile_ultradata_unused.py`；逐行解析 raw 分片，按 `messages` 取第一个 user 与最后一个 assistant，65k tokenizer 实测 token。**percentile 均为 raw 行**。`usable` = 沿用现有 IF 过滤规则（恰好 user+assistant 两条、非空、prompt 归一化去重、答案 ≤8,000 字符、答案 ≤2,048 token、prompt+answer+EOS ≤4,096、答案 token 重复度/长 run 退化过滤、严格评测重叠过滤）；它只是启发式长度/退化过滤，**不是答案正确性审核**。

### 2.1 结构、长度与过滤

| 分片 | raw 行 | 2 轮 / 非 2 轮 | 可用行（占 raw） | usable 减员 | prompt tok p50/p90/p99 | answer tok p50/p90/p99 | total p99 / max | >4096 token | >8k 字符 | >20k 字符 |
|---|---:|---:|---:|---|---|---|---|---:|---:|---:|
| IF think | 10,000 | 10,000 / 0 | **9,310 (93.1%)** | dup 636、degen 2、chars 6、ans_tok 1、**eval 45** | 43 / 88 / 230 | 123 / 431 / 879 | 991 / 5,993 | 2 | 7 | 0 |
| Knowledge no_think | 10,000 | 9,498 / **502** | **9,479 (94.8%)** | turn 502、dup 16、degen 3 | 142 / 307 / 527 | 290 / 550 / 778 | 1,089 / 2,719 | 0 | 0 | 0 |
| Knowledge think | 10,000 | 10,000 / 0 | **9,771 (97.7%)** | degen 203、chars 14、ans_tok 12 | 220 / 478 / 862 | 673 / 983 / 1,456 | 1,973 / 4,967 | 3 | 14 | 0 |
| Chinese-general no_think | 10,000 | 10,000 / 0 | **9,814 (98.1%)** | degen 172、**eval 3**、ans_tok 10、dup 1 | 68 / 150 / 424 | 286 / 506 / 987 | 1,306 / 3,349 | 0 | 0 | 0 |
| Chinese-general think | 10,000 | 10,000 / 0 | **9,723 (97.2%)** | degen 257、ans_tok 16、**eval 3**、dup 1 | 69 / 150 / 440 | 171 / 664 / 1,446 | 1,608 / 6,127 | 1 | 0 | 0 |
| Math no_think | 10,000 | 10,000 / 0 | **7,092 (70.9%)** | chars 1,763、ans_tok 707、degen 419、**eval 5**、dup 14 | 72 / 158 / 287 | 925 / 7,787 / 13,885 | 13,971 / 21,953 | **1,540** | **1,764** | **994** |
| Code think（已用，复核） | 10,000 | 10,000 / 0 | **6,046 (60.5%)** | dup 3,331、chars 245、ans_tok 162、degen 216 | 454 / 806 / 1,299 | 489 / 1,489 / 18,200 | 18,879 / 44,498 | 244 | 328 | 172 |

- `total` = prompt + answer + EOS；`>4096 token` 是 prompt+answer+EOS 超 4K 的行（不是只看答案）。Math no_think 另有 answer 本身 >4096 的 1,518 行。
- Code think 有 **119 行答案 >120,000 字符**，只 tokenize 了前 60,000 字符；其 answer token 的 p99/max 是下界（其余分片 cap 行 = 0）。Code think 的 `usable` 计数与既有 clean 的 6,046 / 6,278,411 token 完全一致（是同一套过滤的复现）。
- Knowledge no_think 的 502 个非 2 轮全是 `system|user|assistant`，system 内容统一为 `/no_think`（不是多轮对话）；可以丢弃 system 后救回，但现有严格 2 轮过滤会删掉。
- 以上 `usable` 没有做语义正确性/指令满足度检查；`degen` 的 unique-token-ratio 对 LaTeX/代码明显过严（见 §3）。

### 2.2 语言、内容与标签

| 分片 | prompt 语言（行数） | answer 语言（行数） | 繁体行 P/A | 选项式 MCQ | source / domain / think_type |
|---|---|---|---|---|---|
| IF think | en 9,860 / mixed 93 / zh 45 / other 2 | en 9,786 / zh 70 / other 118 / mixed 26 | 6 / 6 | 5 | UltraData-sft-2605 / IF / think（10k 全部） |
| Knowledge no_think | en 9,997 / zh 1 / mixed 2 | en 10,000 | 0 / 0 | **10,000**（A–J；按 A–H 标签统计：61% 有 8 个、11% 为 A–D；部分行还有 I/J） | UltraData-sft-2605 / Knowledge / no_think |
| Knowledge think | en 9,998 / zh 1 / mixed 1 | en 9,997 / other 2 / zh 1 | 0 / 0 | 1,566（约 84% 是开放题） | UltraData-sft-2605 / Knowledge / think |
| Chinese-general no_think | zh 9,792 / mixed 200 / other 8 | zh 9,254 / other 561 / mixed 107 / en 78 | 5 / 1 | 约 1/3 为 A–D 四选一（严格行格式计数 2,303；约 61% 无选项） | UltraData-sft-2605 / Chinese-general / no_think |
| Chinese-general think | zh 9,811 / mixed 183 / other 6 | zh 9,715 / other 53 / mixed 157 / en 75 | 3 / 1 | 约 1/3 为 A–D 四选一（严格计数 2,344） | UltraData-sft-2605 / Chinese-general / think |
| Math no_think | en 9,988 / mixed 5 / other 6 / zh 1 | en 9,980 / other 13 / mixed 6 / zh 1 | 0 / 0 | 1,706（部分题为多选/选项式） | UltraData-sft-2605 / Math / no_think |
| Code think（已用） | en 9,999 / mixed 1 | en 9,968 / mixed 28 / zh 3 / other 1 | 4 / 10 | 12 | **OpenCodeReasoning** / Code / think |

- “繁体”是 266 个**无歧义繁体专用字**的行命中（OpenCC t2s 校验过字符集，只做行级近似）；Chinese-general 基本是简体（prompt 5/10,000、answer 1/10,000），不是繁体数据。
- “other/other”主要是纯公式、LaTeX、数字或引号答案（中文 general 的 561 行 answer 被判 other，不一定是外语漂移）。
- 注意 `source`：Math/Knowledge/IF/Chinese-general 都是 `UltraData-sft-2605`；**Code think 的 source 是 `OpenCodeReasoning`**（全部 10k）。

## 3. 每个未用分片到底是什么（抽样读感 + 关键发现）

- **IF think**：和 IF no_think 同一 generator 的约束遵循题（“What year did World War II end? … start with the word 'begin' … include sapphire … all caps”），98.6% 英文，答题很短（p50 123 token）；没有真正的 think 轨迹（`think_type` 只是标签）。样例包括：为满足“所有词依次加长”把答案写成 `Alexandre-Dumas-deftly-wrote-…`；为满足关键词/字数把无关词硬塞进答案（如 “118 elements yourself”）。**这是 IF 模板数据的固有噪声，不是偶发脏行**；`refusal` 启发式 71 行、`placeholder` 11 行、`degen` 4 行、`think_tag` 4 行（残留 `</think>`）。
- **Knowledge no_think**：**100% 英文选择题**，prompt 带 A–J 选项（按 A–H 标签计，61% 出现 8 项；部分行还有 I/J），answer 是 290 token 的解析 + 最终选项。49.4%（4,936）的 answer 以空 `<think>\n\n</think>` 开头；4,832 个 prompt 含 `/no_think`（4,349 个在结尾），502 行是 system=`/no_think`。**不是 CMMLU 的同类数据**（语言不同、选项数不同；CMMLU 是中文 4 选 1），但作为英文知识/考试数据质量尚可。3 行低 unique-ratio 是行内数学记号，不代表退化。
- **Knowledge think**：**英文开放题为主**（84% 无选项），数学/物理/化学/生物等考试题的长步进解；answer p50 673 token，9,771 行共 6.72M answer token / 9.14M total token。203 行被 unique-token-ratio 过滤删掉，但抽检例是 LaTeX 密集的合法积分/线性代数解 → **这个过滤对 Knowledge think 过严**；0 行长 token run。`refusal` 72 行里有“题目没给选项，我无法选”这类**原题缺条件**，不是模型拒答。31 行有残留 `</think>`。
- **Chinese-general no_think / think**：**不是聊天语料，而是中文考试型 QA**：数学、物理、化学、生物、历史、政治、信息技术，带“分析/解析/答案”的题解；约 1/3 是 A–D 四选一，约 61% 开放题（材料题、计算题、填空/简答）。几乎全简体中文；4K 安全（no_think 无 >4096，think 仅 1 行）。think 与 no_think 答案形态相近，只是 think 里更短答案与更长长尾并存（p50 171 vs 286；p90 664 vs 506）。**这是最对口 CMMLU / 610 knowledge 的未用数据**，也可以顺便覆盖 610 reasoning 的中文题目分布；但不能当通用聊天 replay。
- **Math no_think**：**英文竞赛/奥赛风格的“长解”数学题**（p50 925 token、p90 7,787、p99 13,885），不是短答算术。1,764 行 >8k 字符、994 行 >20k 字符；1,540 行超 4K token；标准过滤后只剩 7,092 行（70.9%），且剩下的平均仍有 776 answer token（5.50M / 7,092）。`degen_low_unique` 2,502 行（25%）绝大多数是 LaTeX 重复导致的假阳性；`refusal` 196、`think_tag` 283（276 行含 `</think>`、9 行含 `<think>`、其中 2 行是成对非空）。**且分片里精确包含 4 道 ASDiv-500 题 + 1 道 0.932 近似题**（详见 §4），和卡上“benchmark decontamination”的说法不一致（至少这个分片没有干净）。
- **Code think（已用，复核）**：`OpenCodeReasoning` 英文代码题；p50 489 token，但长尾很重（p99 18,200，172 行 >20k 字符，119 行 >120k 字符）；33.1%（3,331/10,000）prompt 重复，标准过滤只剩 60.5%。本地这个分片的 6,046 行已经全部进入 V39/V41；**再用本地数据没有新增**。
- **跨 split 重复（为合并估算）**：IF think 与 IF no_think 的 shard-1 有 **1,208 个归一化 prompt 完全重复**（think 去重后 9,364、no_think 9,338、并集 17,494）；Chinese-general think/no_think 仅 63 个重复；Knowledge think/no_think 0；Math think/no_think 11。合并 IF 两 split 必须先跨 split 去重；合并 CG 基本可以直接拼（但 token 份额会过高，见 §6）。

## 4. 评测重叠（严格双向筛查）

口径：归一化（空白/大小写）exact prompt；或字符 8-gram containment ≥0.90，**两个方向都查**（train→eval 与 eval-in-train，即 eval 题面被包在更长的训练 prompt 里也算）。这是比现有 builder 更严格的规则；旧 builder 只查 train→eval，所以 IF 的 610 泄漏以前没暴露。用 65k tokenizer 的评测题面集合：

- 610-v3en：`docs/bench/bench300-v3-1123.json` 去 agent 285 + `tool_125.json` 125 + `supp_200.json` 非 domain 且排除被替换的 6 题 + `docs/bench/general140_v25.jsonl` 140 + `docs/bench/translation_en_replace6.jsonl` 6 = **610**。
- 外部：`docs/bench/external_full/` 的 CMMLU-11,582、IFEval-541、GSM8K-1,319、ASDiv-500、DeepMind-500；BFCL-v3-simple 400（`.cache/external_mbpp_bfcl/data/BFCL_v3_simple.json`，只取 user question 文本）；WMT23 200 条（100 zh→en + 100 en→zh）的 prompt 与 source（来自 002 的 `/root/autodl-tmp/eval/wmt23/base.jsonl`，临时拷到本地做筛查）。
- 合计 15,852 个题面；近重复索引只对去空白后 ≥24 字符的题面建（9,568 个；610-v3en 446/610、CMMLU 5,710/11,582、DeepMind 304/500、WMT23 prompt 189/200 & source 159/200；**短题只做了 exact**）。另对 1,436 条长度 ≥40 的参考答案（GSM8K 解与 WMT23 参考译文）做 answer side exact/8-gram；CMMLU 的 A–D 单字母答案、IFEval/BFCL/610 无参考文本，未做 answer side 检查。

| 分片 | prompt exact | prompt near（集） | answer exact/near | 因 eval 从 usable 删除 | 结论 |
|---|---:|---|---:|---:|---|
| IF think | 0 | **50 raw 行 / 45 个唯一 prompt**（610-v3en；全部 eval_in_train） | 0/0 | 45 | 都内嵌 610-v3en 的 **“What is the chemical symbol for gold?”**（supp id 2151，english 维）；是“约束变体”污染；5 个重复 prompt 行先被 dedup，其余 45 个唯一 prompt 全部由严格筛查删除。旧 top-5 近似只报 48 行/43 drop，构建时已改为全候选审计 |
| Knowledge no_think | 0 | 0 | 0/0 | 0 | 本分片未命中 |
| Knowledge think | 0 | 0 | 0/0 | 0 | 本分片未命中 |
| Chinese-general no_think | 0 | **3**（CMMLU 3；eval_in_train=1.0） | 0/0 | 3 | 3 行把 CMMLU 题干包在中文指令里；严格筛查已删 |
| Chinese-general think | 0 | **3**（CMMLU 3；2×1.0、1×0.971） | 0/0 | 3 | 同上；1 条是 0.971 近似（数学题） |
| Math no_think | **4** | **1**（ASDiv-500；0.932） | 0/0 | 5 | 4 条 ASDiv exact（如 “Jacqueline had 16 plums…”）；另 1 条 near。**真正的题面泄漏**；严格筛查已删 5 行 |
| Code think（已用） | 0 | 0 | 0/0 | 0 | 本分片未命中 |
| *参考：IF no_think（已用）* | 0 | **32**（610-v3en；eval_in_train） | 0/0 | 旧筛未删 | 32/9,308 行内嵌同一道 gold 题；旧 builder 的 train→eval-only 抓不到。**这是已用 IF 臂的卫生瑕疵**：它最多影响 610 的这 1 道 english 题（该臂 610-v3en english 30/50 vs base 31/50，总 610 也低于 base），不会解释此前的 IF 专项提升 |
| *参考：Math think / Code think（已用）* | 0 | 0 | 0/0 | 旧筛未删 | 0 命中（与既有 clean 记录一致） |

**解读 / 限制**：
1. IF think 的 50 raw 行（45 个唯一 prompt，5 个重复 prompt 行先 dedup）、CG 的 6 行都是 **eval-in-train**（不是 exact）；Math 是 **4 exact + 1 near**（near 也是 eval-in-train）。如果只用旧的 train→eval 筛查，它们会被放过；因此下一轮任何 UltraData 分片都建议用双向 8-gram 筛查（阈值 0.90 已足够抓住这些）。
2. 610-v3en 的 610 题中只有 446 题长度 ≥24 字符进入 near 索引，其余 164 题只做 exact；CMMLU 也只有 5,710/11,582 做 near。**0 near 不等于绝对无重叠**，但 exact 是全量的。
3. answer-side 只覆盖 GSM8K / WMT23 长参考答案；**没有**语义等价、改述、选项级泄漏检查；CMMLU 的短选项、IFEval 的实例级重叠都没查。因此“0 hits”是题面级证据，不是“完全无泄漏”的保证。
4. 已用 IF arm 的 gold 题是 610-v3en 的 1 道 english 题；它不可能单独解释此前观察到的 IF 专项提升，但为了后续数据卫生，建议把这类行从新 IF 数据中剔除（旧臂可不动，或在文档里标注）。
5. **审计方法更正（构建时）**：原 43/48 是“每个 prompt 只取 shingle 数 top-5 候选”的近似；长 IF prompt 有 600+ 候选，IFEval 的通用指令 shingle 计数可高于真正的 610 gold 题（24 shingle、containment 1.0），导致漏报。改为遍历全部候选后，IF think 命中 **50 raw 行 / 45 个唯一 prompt**；因此严格 clean 是 **9,310**，不是 9,312。CG 与已用 IF no_think 的全候选结果不变（3 / 32）。新脚本 `_build_ultradata_clean_strict.py` 与 `_audit_ultradata_new_mixes.py` 均已使用全候选。

## 5. 未下载的 split / 更多分片

卡上（Apache-2.0，HF `gated auto`）结构：`data/{think,no_think}/<Config>/*.jsonl`；Multi-lang 只有 `no_think`。卡上**没有列出**多语 config 的具体语种，只写“多语种数学推理 / 多语种知识/世界事实问答”。当前没有有效 HF token（旧 token 已删除；匿名 datasets-server 返回 401）；也没有在官方仓库下载任何 Multi-lang/Code no_think 分片。

| Config / split | 卡上行数 | 本地分片 | 推断分片数 | 需要什么才能用 | 评估 |
|---|---:|---|---:|---|---|
| Code no_think | 3,000,000 | 无 | 300（按 10k/片约定） | HF token + 至少 1 个 shard（`data/no_think/Code/*.jsonl`）；若与 Code think 类似，则约 33% 重复需去重 | 当前无 code 短板；Code think 已覆盖 V39/V41；Code 全量 JSONL 约 161GB（Code think 估算），**不优先** |
| Multi-lang-Math no_think | 549,230 | 无 | 55（镜像文件名 part-01-of-55） | HF token + 1 个 shard；需验证语种/长度/答案形态 | 当前没有多语数学评测；**不优先**。第三方镜像 8k–32k 切片见下 |
| Multi-lang-Knowledge no_think | 499,514 | 无 | 50 | HF token + 1 个 shard；验证是否含 zh↔en 翻译/知识 | 无多语知识评测；镜像切片提示有很长的翻译类任务；**不优先**，不要当 WMT23 的翻译训练数据（未验证） |
| 现有 split 的更多 shard | — | 各 1 片 | IF 20、CG 50、Knowledge no 80 / think 50、Math no 300 / think 250、Code think 279 | 需 HF token；按本地单片大小 × 分片数**粗估**：IF think 全量 ~1.14GB、IF no_think ~0.37GB、CG no_think ~0.83GB、CG think ~3.28GB、Knowledge no_think ~1.69GB、Knowledge think ~13.8GB、Math no_think ~19.7GB、Math think ~44.9GB、Code think ~161GB（JSONL） | 如果单分片臂有信号：**IF / Chinese-general / Knowledge no_think 扩量很便宜（<2GB）**；Math / Code / Knowledge think 很重，先不做 |

**第三方镜像抽样（非权威，仅作线索）**：公网镜像 `fxmeng/UltraData-SFT-2605-no-think-8k-32k` 看起来是**按 8k–32k token 过滤后的长上下文子集**，不是原始 UltraData；只下了 2 个 shard（~44MB，放在 temp，不进入仓库）：
- Multi-lang-Math `part-01-of-55`：**288 行**，全部英文，`source=NuminaMath-1.5`；answer p50 **9,564 token**，288/288 >4096，usable 0（全部 >8k 字符）。不能代表原 Multi-lang-Math 的长度/语种分布。
- Multi-lang-Knowledge `part-01-of-50`：**656 行**，prompt p50 **5,888 token**、answer p50 **8,433 token**，全部 >4096；一个样例是 “Convert English to German:” 的 82k 字符长转写（answer 15k 字符）。说明该 config 的长文切片里至少有翻译/转写类任务；但**这是过滤过的镜像，不能外推原数据集**。
- 因此：Multi-lang 仍然是“有 row count、无本地内容”的状态；要判断是否值得用，**必须拿到 token 后抽 1 个官方 shard**，不能拿镜像结论替代。

## 6. 推荐（配比 / 步数按 30k 行、1,200 步基准，依据实测 token）

估算基准来自已用 IF arm：30,000 行 mix 的 replay 平均约 **172.0 total token/行**、**127.7 answer token/行**；每步 4,096 token（pack 1×4096）。因此 30k 行 + N 个 domain 行时，domain 行数 = N、replay = 30,000−N；`1 epoch 步数 = 估算 total/4096`；`domain answer-token share = domain answer/(replay answer + domain answer)`。**这些是长度/质量驱动的估算，不是训练结果**；实际训练仍应同起点、同 lr/seed，并同时看 control。

| 优先级 / 数据 | 角色 | 建议配方（从 SFT-10.2 final 起，30k 行、1,200 步，lr 3e-7 等与 IF arm 一致为佳） | 实测依据 | 期望与主要风险 |
|---|---|---|---|---|
| **P1 IF think** | IF 专项（追加/替代 no_think） | **20,690 replay + 9,310 IF think；1,200 步**；约 **0.85 epoch**；IF answer share **≈39.4%**（旧 IF arm 40.7%，严格 clean 后略低） | 9,310 行；2.215M total / 1.700M answer（no EOS）；答案 p50 123（旧 IF no_think raw p50 142） | 直接续 IFEval 信号（旧 arm strict 14.0%）；风险：98.6% 英文导致 610 中文/translation/agent 漂移（旧 arm 已见 translation −4、agent −3）；过约束答案语义错误（不是只有 15 条退化，模板本身会硬塞关键词）；**45 个唯一 gold prompt（50 raw 行）含 610 gold 题，必须严格筛查**；如要更强，合并两 split：共享 1,208 个 prompt，去重后约 17.5k IF 行，配 ~25.7k replay（总 ~43.2k 行、约 2,100 步）可达 IF answer share ≈50% |
| **P2 Chinese-general no_think** | 中文 knowledge / 考试型 QA（domain） | **20,186 replay + 9,814 CG no_think；1,200 步**；约 **0.70 epoch**；CG answer share **≈51.0%**；若要 1 epoch ≈**1,700 步** | 9,814 行；3.514M total / 2.683M answer；answer p50 286、total p99 1,306、0 行 >4096；98% 中文；约 1/3 A–D | 目标 CMMLU-150、610 knowledge(112)/reasoning(82)；风险：考试题不是聊天，可能把回答风格拉向“长解析 + 折中答案”；CMMLU 是 4 选 1 短答，需处理长解释与选项格式；3 行 CMMLU 题面已由严格筛查删；没有语义正确性审核；先看 CMMLU 和 610 knowledge 是否同向，别只看总分 |
| **P3 Chinese-general think** | 中文 reasoning / 可与 P2 合并 | 单独：**20,277 replay + 9,723 CG think；1,200 步**（≈0.73 epoch；answer share ≈48.1%）；或与 P2 合并（仅 63 个重复 prompt，约 19.5k 行）但 30k 行 mix 的 CG answer share 会到 **≈79%**，偏高；合并后建议总计 ~59k 行（~40k replay、~3,300 步）才回到 ~50% | 9,723 行；3.225M total / 2.404M answer；p50 171/p90 664/p99 1,446；1 行 >4096 | 比 no_think 更长尾、更“推理”；风险：低 unique ratio 257 行被删（数学 LaTeX 假阳性）；作为 P2 的第二步/消融更合适，先看 P2 |
| **P4 Knowledge no_think** | 英文选择题知识 / 英文 replay（非 CMMLU） | 若必须做英文知识臂：**20,521 replay + 9,479；1,200 步**（≈0.60 epoch；answer share ≈54.1%）；到 1 epoch ≈2,000 步 | 9,479 行；4.668M total / 3.088M answer；100% 英文、100% MCQ、8 选项为主 | **不是 CMMLU / 610 knowledge（中文）的对口数据**；要做英文知识/MMLU 型臂才用。需先模板规范化：4,936 行空 think block、4,832 prompt `/no_think`、502 行 system `/no_think`（丢弃 system 可救回）；选项数 A–J 与 CMMLU 4 选 1 不同 |
| **P5 Knowledge think** | 英文长解知识 / 英文 reasoning | 若做英文长解臂：**20,229 replay + 9,771；1,200 步仅 ≈0.39 epoch**；1 epoch ≈3,081 步（9.14M total token）；answer share ≈72.2% | 9,771 行；6.719M answer / 9.139M total；answer p50 673；3 行 >4096；203 行被 degen 删（多为 LaTeX 假阳性） | 太重、偏英文；只有明确要英文长解知识数据才考虑。可选更严的 token 预算或只取短解子集 |
| **P6 Math no_think** | 长解数学（不是短答） | 不推荐作为下一臂；若只做长解数学研究：可用 7,092 行，但 30k 行 mix 仅 ≈0.49 epoch、answer share ≈65.3%，到 1 epoch ≈2,434 步，且需按答案长度分层；**不能替代 V42 的 GSM8K 短答数据** | 7,092 可用（70.9%）；6.028M total / 5.503M answer；raw answer p50 925、p90 7,787；1,540 >4096；1,764 >8k 字符；4 exact ASDiv | 4K 截断（raw 15.4% >4096）、长尾退化、ASDiv 泄漏（4 exact + 1 near）、`</think>` 残留 283 行；GSM8K-100/短答算术不是它的目标；不解决 math gap |

**明确回答三个 gap 与 story**：
- **IF**：**是，IF think 是直接下一步**。最稳的收益路径；先单分片 1:1 对照，再考虑扩量。不要把它当通用增益——旧 IF arm 610-v3en 331 vs base 334，说明它只适合作为 IF 专家/融合腿。
- **Knowledge**：**是，但用 Chinese-general（P2/P3），不是 Knowledge split**。CMMLU 和 610 knowledge 都是中文；Knowledge split 是英文多选，帮不到中文知识缺口。Chinese-general 的 A–D 考试题（约 1/3）是最接近的未用数据；先用严格筛查 + CMMLU-150 / 610 knowledge 同看。若目标是英文知识则另说，但当前主榜是中文知识维。
- **Math**：**否，Math no_think 不补当前 math gap**。它是长解竞赛题而非短答算术，且分片有 ASDiv 泄漏；V42 已用 GSM8K + Math think 做短答专家，继续沿 V42 路线更合理。除非要扩长解 solver，否则不值得新开臂。
- **Story**：**否**。UltraData-SFT-2605 没有 story/creative-writing split；Chinese-general 是中文考试 QA（不是叙事），IF 题是约束式知识问答，Knowledge/Math/Code 更不相关。V44 故事臂应使用现有故事语料/fiction CPT，不要把 UltraData 算进故事数据来源。
- **Translation**：当前 Multi-lang 配置没有本地 shard、没有 token；镜像 8k–32k 切片里观察到长翻译题（英→德），但那是过滤后的镜像且未见 zh↔en 证据，**不能作为 WMT23 的翻译数据**。

**不建议使用的**：Code think 追加（本地分片已尽、重复高、全量 ~161GB；无 code 短板）；Code no_think（未下载；3M 行；同样高重复风险；无缺口）；Multi-lang-Math/Knowledge（无当前评测目标；gated；镜像长上下文全部 >4K）；Knowledge split 作为 CMMLU 方案（语言/选项不匹配）；Math no_think 作为 GSM/短答方案；任何 UltraData 作为 story 数据。

## 7. 复现与产物

```bash
# 本地只读体检（输出到 --out-dir；不会改 raw/clean 数据）
python ops/data/_profile_ultradata_unused.py \
  --out-dir "%TEMP%\ultradata_unused_profile" \
  --wmt23 "%TEMP%\ultradata_unused_profile\wmt23_base.jsonl"

# 只重跑 Math no_think + Code think（重叠筛查对 >20k 字符的文本跳过，并记 skipped_long_rows）
python ops/data/_profile_ultradata_unused.py \
  --only Math_no_think,Code_think --out-dir "%TEMP%\ultradata_unused_profile" --wmt23 "...\wmt23_base.jsonl"

# 第三方镜像的 Multi-lang 抽样（非权威；--raw-dir 指向镜像 shard 目录）
python ops/data/_profile_ultradata_unused.py \
  --raw-dir "%TEMP%\ultradata_unused_profile\mirror" \
  --out-dir "%TEMP%\ultradata_unused_profile\mirror_out" \
  --only Multi-lang-Math_no_think,Multi-lang-Knowledge_no_think \
  --wmt23 "...\wmt23_base.jsonl"
```

- 脚本：`ops/data/_profile_ultradata_unused.py`（新增；默认输出到 `~/ultradata_unused_profile`，不写仓库数据）。统计 JSON：`%TEMP%\ultradata_unused_profile\profile_*.json`（7 个官方分片 + 2 个镜像分片），以及 `profile_run*.log`、`mirror_run*.log`。这些是临时产物，未提交。
- 输入：本地 raw `.cache/ultradata_sft2605/raw/`；tokenizer `tokenizer65k/tokenizer.json`。远程只读访问：`ssh -i D:/from-laptop/.ssh/a800 -p 20639 root@connect.nma1.seetacloud.com` 仅用于 `cat` V41/V42 summary 和拷出 WMT23 200 条评测 prompt；未在远程写、未训练、未删。
- 新增/修改文件：本报告 `docs/data/ultradata-sft-2605-unused-20261230.md`、`ops/data/_profile_ultradata_unused.py`；构建轮新增 `ops/sft/_build_ultradata_clean_strict.py`、`ops/sft/_build_ultradata_new_mixes.py`、`ops/sft/_audit_ultradata_new_mixes.py`（见 §8）；另在系统 temp 下载了 2 个镜像 shard（~44MB）与 WMT23 200 条（126KB）。未改 `paper/`、`README`、权重或任何数据文件。

## 8. 已构建的 30k mixes（2026-12-30，002 时间 17:12；无训练、无删除）

用户批准 IF think 与 Chinese-general no_think 后，按既有 IF arm 协议构建并上传 002；**没有启动训练**。严格 clean 用 `ops/sft/_build_ultradata_clean_strict.py`（全候选双向 exact+8-gram，阈值 0.90，eval 集 15,852 题面 + 1,436 条长参考答案）；mix 用 `ops/sft/_build_ultradata_new_mixes.py`；独立审计用 `ops/sft/_audit_ultradata_new_mixes.py`。三个脚本已复制到 `/root/repo/ops/sft/`。

| 指标 | IF think | Chinese-general no_think |
|---|---:|---:|
| clean 行数 | **9,310** | **9,814** |
| mix 行数 | **30,000** | **30,000** |
| replay 行数 | 20,690 | 20,186 |
| mix total positions | 5,763,826 | 6,976,196 |
| mix answer tokens（含 EOS） | 4,341,938 | 5,260,324 |
| domain answer share（含 EOS） | **39.37%** | **51.19%** |
| domain answer share（no EOS） | 39.43% | 51.29% |
| clean total / answer tokens（no EOS） | 2,215,100 / 1,700,215 | 3,514,226 / 2,682,717 |
| clean sha256 | `8f9841b6…d16219` | `d68f30d8…bdba94` |
| mix sha256 | `d814f853…64aea6` | `5991f4dd…87e39a` |

**002 路径**：

- `/root/autodl-tmp/quality_new_experts/ultradata_if_think/`
  - `ultradata_if_think_clean.jsonl`（9,310 行）、`ultradata_if_think_clean_stats.json`
  - `ultradata_if_think_mix.jsonl`（30,000 行）、`ultradata_if_think_mix_stats.json`
  - `ultradata_if_think_audit.json`
- `/root/autodl-tmp/quality_new_experts/ultradata_cg_no_think/`
  - `ultradata_cg_no_think_clean.jsonl`（9,814 行）、`ultradata_cg_no_think_clean_stats.json`
  - `ultradata_cg_no_think_mix.jsonl`（30,000 行）、`ultradata_cg_no_think_mix_stats.json`
  - `ultradata_cg_no_think_audit.json`
- 合并审计：`/root/autodl-tmp/quality_new_experts/ultradata_new_mixes_audit_20261230.json`（sha256 `c088712c…4cf3a`）；本地临时副本 `%TEMP%\ultradata_new_mixes\audit_20261230.json`。
- 本地完整审计：`%TEMP%\ultradata_new_mixes\audit_20261230.json`（临时，未入库）。

**协议与 1:1 校验**：

- replay 用 `random.Random(20261229).sample(sft10_2_full_mix_v1, 30000)`；两臂分别取该 30k 样本的前 20,690 / 20,186 行；再与 clean 行拼接、用 `random.Random(20261230).shuffle`。**重新计算的 control sha256 = `d96ccdf27ac1d2369faa8ac9213ca7a06ffd8f1b2046924918010e799be3fe3a`，与既有 `ultradata_if_mix_stats.json` 的 control sha256 完全一致**；control rows、total positions（5,162,679）、answer tokens（3,837,227）、tag_rows 也逐项一致（`control_check_vs_existing_if_arm` 全 True）。
- 旧 IF arm = 20,692 replay + 9,308 IF no_think；新 IF think = 20,690 replay + 9,310 IF think。旧 arm 的 replay 是新 replay 再往后 2 行；旧 IF arm 总 positions 5,877,607 / answer 4,438,265 / domain share 40.68%，新 IF think 为 5,763,826 / 4,341,938 / 39.37%（IF think clean 比 IF no_think clean 短约 113k positions，且多 2 行 IF）。
- 审计的 `replay_prefix_check`：CG replay 集合 ⊂ IF replay 集合（`cg_replay_subset_of_if_replay = true`），且两者都来自旧 control 的同一 30k 样本。

**审计结果（全候选，clean=0 / domain=0）**：

- **clean**：prompt+answer、exact+near，对 15,852 题面 + 1,436 条长参考答案均为 **0 命中**；610-v3en / CMMLU-11,582 / IFEval-541 / GSM8K-1,319 的 exact 与 near 分项均为 0。IF think clean 的 45 个 gold prompt 已在构建时删除；CG 的 3 个 CMMLU 已在构建时删除。
- **mix 的 domain 块**：与 clean 完全一致（UID 计数相等），prompt/answer eval 命中 **0/0**；rows、total positions、answer tokens、tag rows、tag_answer_share 与 stats 逐项一致。
- **mix 的 replay 块**：IF 有 **16** 行、CG 有 **15** 行 prompt near 命中 **610-v3en**（均为 `eval_in_train`，分数 0.913–0.929；IF 的 tag 为 `v5_replay` 13 + `hist_chatfix` 3，CG 为 `v5_replay` 12 + `hist_chatfix` 3；都是工具 schema/模板的公共片段，不是题目答案泄漏）；**answer side 0 命中**；对 CMMLU/IFEval/GSM8K 无命中。它们是 SFT-10.2 固定 replay 的既有内容（旧 control/IF arm 同样包含），本次未改动 replay，以保持 1:1。**因此“0 eval hits”严格只对 clean 与 domain 块成立；整个 30k mix 并非字面 0 命中。** 若要求整个 mix 0 命中，需要重采样 replay（并新增 control），会破坏旧的 1:1 对比。
- **e_creative**：replay 中仍含 `e_creative` / `e_creative_boost`（既有 IF arm 协议如此）：IF think replay **659 行 / 5.26% answer share**、boost 648 行 / 5.03%；CG replay **637 行 / 5.21%**、boost 627 行 / 5.02%。没有按“no e_creative”删除（那会改变 replay 方案与 1:1 对比）；若需要无 e_creative 的版本，应作为另一个 replay/control 变体单独构建。
- **数字偏差**：按严格 all-candidate 审计，IF think clean 是 **9,310**（删除 45 个唯一 gold prompt），不是任务预期的 9,312（旧 top-5 近似漏 2 个唯一 prompt）；因此 mix 是 20,690 + 9,310。CG 9,814 不变。若强行保留 9,312，会把 2 个 gold 碰撞 prompt 放进 clean，不能声明 0 eval hits。
- 审计还确认：`clean_rows_match_stats`、`clean_total_tokens_match`、`clean_answer_tokens_match`、`mix_rows_match_stats`、`mix_total_positions_match`、`mix_answer_tokens_match`、`mix_tag_rows_match`、`mix_tag_answer_share_match`、`domain_rows_match_clean_uids` 全部 True；mix rows 均为 30,000。
- 旧 IF arm 的 gold 行计数在全候选下仍为 **32**（9,308 行中 32 行，610-v3en，eval_in_train），与既有报告一致；新 IF think clean 已全删。

### 限制（不要过度外推）
1. **每个 split 只有 1 个分片**（10,000 行；仅占该 split 的 0.33%–5.00%，总卡 0.60%），分片不是随机抽样；上述比例/长度/重叠率只代表该分片，不代表全量。尤其 Knowledge think / Math / Code 的 shard 1 可能偏长或偏难。
2. token 数是 65k tokenizer 对已处理分片的实测；Code 119 行 >120k 字符只 tokenize 了前 60k 字符（这些行的 answer token 为下界，`usable` token 汇总也含其下界计数）。
3. 质量旗标是**启发式**：refusal 正则会误报礼貌拒绝/原题缺条件；“低 unique token 比例”在 Math/Knowledge think/Code 上大量是 LaTeX/代码重复假阳性（Math 2,502 行、Knowledge think 211 行、Code 755 行），不能当作真实退化率；没有人工逐条阅读，也没有模型/语义正确性核验、没有指令满足度审核。
4. 评测重叠：exact 是全量的；near 仅覆盖 ≥24 字符的题面；answer side 只覆盖 GSM8K/WMT23 长参考答案；BFCL 只取 question 文本（未筛查 function schema）；未检查历史 probes / HardBench / 其他内部小卷；不能宣称“无泄漏”。
5. Multi-lang 仅看了第三方过滤镜像（8k–32k token 子集），不能代表官方原件；官方 shard 需重新拿 HF token 再抽样。
6. 配比/步数是基于实测 token 的**估算**，不是训练结果；所有新臂仍应从 SFT-10.2 final 同起点、同 seed/lr 与 control 对比，并按小样本（CMMLU-150 / IFEval-150 / GSM8K-100）谨慎解读。
