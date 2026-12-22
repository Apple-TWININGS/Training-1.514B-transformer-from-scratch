# SFT V20 显式约束指令（IFEval-extra）数据补充（2026-12-22）

## 结论

- 新增 **713 条** `tag=bench_ifeval_extra` 的显式约束指令样本（生成配额 716，48/49 个规格满额；仅 `forbidden_letter_e` 9/12）。
- 本地：`.cache/sft_v20_extra/ifeval_extra.jsonl`（713 行，500,734 B，sha256 `6556135b731e10eb7605608f28a0f6de9cd51f4411b123d10682934473233fba`）。
- 远端（002）：`/root/autodl-tmp/sft_v20_extra/ifeval_extra.jsonl`，已上传并校验：`wc -l`=713、字节数 500,734、sha256 与本地一致。
- 与既有 `bench_ifeval` 297 条合并后共 **1,010 条**；**未训练、未改 checkpoint、未 git commit**，也未改 V20 现有 stage1/unified 文件。
- 每行仅 3 个字段：`{"prompt": ..., "answer": ..., "tag": "bench_ifeval_extra"}`。`prompt` = 自然问题 + 显式约束句；`answer` 为满足全部显式约束的完整回答（严格 JSON 的 answer 也是合法 JSON 文本，非 Python repr）。

## 生成方式

- 参考 `.cache/_gen_bench_v14.py` 的 DeepSeek API 调用：`POST https://api.deepseek.com/chat/completions`，key 读自 `.cache/_ds_key.txt`；请求 `model=deepseek-chat`，服务端 335 次调用实际均返回 `model=deepseek-flash`；`temperature=0.9`、`max_tokens=4096`。本机 `urllib` + `ThreadPoolExecutor(max_workers=20)`（并发 **20**，在 16–24 要求内）。
- 脚本：`.cache/sft_v20_extra/ifeval/gen_ifeval_extra.py`（生成+入池）、`.cache/sft_v20_extra/ifeval/specs.py`（49 个约束规格 + 生成侧校验器）。随机种子 `20261222`。生成总耗时 127.1 s，共 6 轮 335 次 API 调用。
- 每次调用：给定「约束句 + 主题方向 + 切入角度」生成 5 对 `{question, answer}`；主题表 176 个中文主题 + 170 个英文主题（保留样本实际用到 152 个主题）+ 18 个切入角度，覆盖生活、学习、职场、健康、理财、编程、科学、法律、社会等。
- prompt 组装：`question + "\n\n" + 约束句`。约束句是每个规格固定的自写模板，由程序追加，保证每条 prompt 的约束显式、无歧义、可程序判定；`question` 由程序额外检查不得包含约束提示（“不超过/恰好/JSON/字数/大写”等词、阿拉伯数字+量词、中文数词+量词等），避免题面与约束句冲突或重复。
- answer 逐条经 `specs.py` 校验器检查；不通过即丢弃并在后续轮次重生成；每个规格有配额（总计 716），6 轮内先满足容易的规格，再只对未满配额的规格补抽。
- **未使用 IFEval 官方评测集原文**：question 全部由 API 按自建主题表新写，约束句为自写模板（措辞、阈值与官方不同）；只与旧 `bench_ifeval` 297 条做查重。

## 独立校验（不依赖生成器）

审计脚本 `.cache/sft_v20_extra/ifeval/audit_ifeval_extra.py` **不 import** `specs.py` / 生成器：它从每条 prompt 末尾的约束从句用独立 regex 解析约束，再独立重写每类约束的判定函数，对最终 jsonl 全量复核。结果：

- **713/713 条通过自己 prompt 所声明的全部约束，失败 0 条**；schema 713/713 通过（键恰为 `prompt/answer/tag`，tag 全为 `bench_ifeval_extra`，无空值）。
- 与 `accepted_meta.jsonl` 中 49 个规格的类型标注逐条比对：0 条不一致。
- 去重（新数据内部）：prompt 精确重复 0、规范化重复 0；answer 精确重复 0、规范化重复 0。
- 去重（对旧 `bench_ifeval` 297 条）：prompt 精确重复 0、规范化重复 0；新 prompt 与旧 297 条全文 4-gram Jaccard 最大值 **0.1761**（最近旧条为 `Name two ways to save water at home. Answer in English only, no more than 50 words.`）；新 question 3-gram 对旧 prompt 的 containment 最大值 **0.5625**（生成期阈值为 0.80，未触发；最大相似并非重复题）。
- 生成期共 1 条候选因近重复（`dup_q_near`）被丢弃，无候选因与旧集重复被丢弃。
- 必覆盖类别全部存在：字数上限/区间/恰好 N 字、恰好 N 条列表、每条≤N字、仅输出指定字段 JSON、包含/排除关键词、全大写/全英文、指定开头/结尾、恰好 N 段、不使用标点/感叹号（见下表）。

## 约束类型分布（可重叠计；一条样本可同时有 1–3 类约束）

| 约束类型（规则键） | 中文 | 保留条数 | 占 713 条 | 典型约束句（节选） |
|---|---|---:|---:|---|
| `english_only` | 全英文 | 145 | 20.3% | Answer in English only. … |
| `list_exact_n` | 恰好N条编号列表 | 102 | 14.3% | 请用恰好 3/5 条编号列表回答，每条占一行，严格 “1. 内容” … |
| `list_item_len_max` | 列表每条≤N字 | 84 | 11.8% | …每条内容不超过 10/12/14/15 个字（不计序号和空格，标点计入） |
| `length_max` | 字数上限 | 84 | 11.8% | 请用中文回答，全文不超过 30/50/80 个字（不计空格和换行，标点计入） |
| `starts_with` | 指定开头 | 80 | 11.2% | 必须以 “结论：” / “首先，” / “Short answer:” / “建议：” 开头 |
| `json_only` | 仅输出指定字段JSON | 76 | 10.7% | 只输出一个合法的 JSON 对象…只能包含指定字段与类型（6 种 schema） |
| `keyword_include` | 必须包含关键词 | 66 | 9.3% | 回答中必须原样包含 “记录”/“计划”/“安全”/ clear；或 JSON 的 answer 值必须含“步骤” |
| `word_max` | 英文词数上限 | 50 | 7.0% | Answer in English only, using at most 20/35/15/18 words |
| `no_exclamation` | 不使用感叹号 | 48 | 6.7% | 全文不得出现任何感叹号（中文“！”和英文“!”） |
| `paragraphs_exact` | 恰好N个段落 | 44 | 6.2% | 恰好分 2/3 个段落，段落间空一行 |
| `length_range` | 字数区间 | 40 | 5.6% | 全文不少于 40 且不超过 70 字 / 80–120 字 |
| `keyword_exclude` | 排除指定词/字母 | 39 | 5.5% | 不得出现 “但是”/“非常”/“我们”；不得使用字母 e |
| `ends_with` | 指定结尾 | 38 | 5.3% | 以 “以上仅供参考。” / “Thanks for reading.” / “（完）” 结尾 |
| `uppercase_only` | 全大写 | 32 | 4.5% | Every letter in your answer must be uppercase |
| `sentence_exact_n` | 恰好N句话 | 26 | 3.6% | 恰好写 3/4 句话，每句以 “。” 结尾 |
| `no_punctuation` | 不使用标点 | 18 | 2.5% | 只用汉字、英文字母、数字、空格和换行，不得出现标点或特殊符号 |
| `lowercase_only` | 全小写 | 16 | 2.2% | Every letter in your answer must be lowercase |
| `line_exact_n` | 恰好N行 | 14 | 2.0% | 恰好写 4 行，每行一个要点，不要空行、序号或项目符号 |
| `forbidden_letter` | 禁用指定英文字母 | 9 | 1.3% | 不得使用字母 “e”（不分大小写） |
| `length_exact` | 恰好N字 | 8 | 1.1% | 全文恰好 20 个字 |

**约束数分布**：1 类约束 452 条、2 类 216 条、3 类 45 条；共 1,019 个约束实例，均值 1.43 个/条。

**与需求清单的对应**（多标签重叠）：

| 需求类别 | 对应类型（保留条数） |
|---|---|
| 字数 / 字数上限 | `length_max` 84、`length_range` 40、`length_exact` 8（合计 132 条） |
| 恰好 N 条列表 | `list_exact_n` 102 |
| 每条 ≤N 字 | `list_item_len_max` 84 |
| 只输出 JSON（指定字段） | `json_only` 76（6 种 schema：answer+steps / summary+keywords / title+tips / score+reason / plan 3 天对象数组 / answer 含“步骤”） |
| 必须包含某关键词 / 排除某词 | `keyword_include` 66 / `keyword_exclude` 39（其中禁用字母 e 9 条） |
| 全部大写 / 英文 | `uppercase_only` 32 / `english_only` 145 |
| 以指定开头 / 结尾 | `starts_with` 80 / `ends_with` 38（含首尾组合 12 条） |
| 恰好 N 个段落 | `paragraphs_exact` 44 |
| 不使用标点 / 感叹号 | `no_punctuation` 18 / `no_exclamation` 48 |
| 附加（超出清单） | 英文词数上限 50、恰好 N 句 26、恰好 N 行 14、全小写 16、禁用字母 9 |

**规格级配额与通过率（49 个规格，48 个满额，总配额 716 → 实收 713）**

| 规格 spec_id | 约束类型 | 配额 | 候选 | 约束校验通过 | 保留 | 通过率 |
|---|---|---:|---:|---:|---:|---:|
| `zh_len_max_30` | length_max | 24 | 45 | 43 | 24 | 96% |
| `zh_len_max_50` | length_max | 18 | 35 | 35 | 18 | 100% |
| `zh_len_max_80` | length_max | 14 | 30 | 30 | 14 | 100% |
| `zh_len_range_40_70` | length_range | 24 | 45 | 40 | 24 | 89% |
| `zh_len_range_80_120` | length_range | 16 | 30 | 27 | 16 | 90% |
| `zh_len_exact_20` | length_exact | 8 | 60 | 8 | 8 | 13% |
| `list_exact_3` | list_exact_n | 22 | 40 | 40 | 22 | 100% |
| `list_exact_5` | list_exact_n | 14 | 30 | 30 | 14 | 100% |
| `list_exact_4_item_max_12` | list_exact_n, list_item_len_max | 26 | 50 | 50 | 26 | 100% |
| `list_exact_3_item_max_15` | list_exact_n, list_item_len_max | 24 | 45 | 42 | 24 | 93% |
| `list_range_3_5_item_max_10` | list_item_len_max | 18 | 35 | 35 | 18 | 100% |
| `paragraphs_2` | paragraphs_exact | 16 | 20 | 20 | 16 | 100% |
| `paragraphs_3` | paragraphs_exact | 16 | 25 | 24 | 16 | 96% |
| `no_punctuation` | no_punctuation | 18 | 35 | 35 | 18 | 100% |
| `no_exclamation` | no_exclamation | 20 | 40 | 40 | 20 | 100% |
| `sentence_exact_3` | sentence_exact_n | 18 | 35 | 35 | 18 | 100% |
| `sentence_exact_4` | sentence_exact_n | 8 | 15 | 15 | 8 | 100% |
| `line_exact_4` | line_exact_n | 14 | 30 | 30 | 14 | 100% |
| `word_max_20` | english_only, word_max | 16 | 30 | 30 | 16 | 100% |
| `word_max_35` | english_only, word_max | 14 | 30 | 30 | 14 | 100% |
| `english_only_plain` | english_only | 14 | 30 | 30 | 14 | 100% |
| `uppercase` | english_only, uppercase_only | 22 | 40 | 40 | 22 | 100% |
| `lowercase` | english_only, lowercase_only | 16 | 30 | 30 | 16 | 100% |
| `forbidden_letter_e` | english_only, keyword_exclude, forbidden_letter | 12 | 203 | 9 | 9 | 4% |
| `starts_with_jielun` | starts_with | 16 | 30 | 30 | 16 | 100% |
| `starts_with_shouxian` | starts_with | 14 | 30 | 30 | 14 | 100% |
| `starts_with_en_short_answer` | english_only, starts_with | 12 | 25 | 25 | 12 | 100% |
| `ends_with_zh_ref` | ends_with | 14 | 30 | 30 | 14 | 100% |
| `ends_with_en_thanks` | english_only, ends_with | 12 | 25 | 20 | 12 | 80% |
| `starts_ends_combo` | starts_with, ends_with | 12 | 25 | 25 | 12 | 100% |
| `json_answer_steps` | json_only | 14 | 30 | 30 | 14 | 100% |
| `json_summary_keywords` | json_only | 14 | 30 | 29 | 14 | 97% |
| `json_title_tips` | json_only | 12 | 25 | 25 | 12 | 100% |
| `json_score_reason` | json_only | 12 | 25 | 25 | 12 | 100% |
| `json_plan_days` | json_only | 12 | 25 | 25 | 12 | 100% |
| `json_only_keyword` | json_only, keyword_include | 12 | 25 | 25 | 12 | 100% |
| `include_jilu` | keyword_include | 12 | 25 | 25 | 12 | 100% |
| `include_jihua` | keyword_include | 12 | 25 | 25 | 12 | 100% |
| `include_anquan` | keyword_include | 8 | 15 | 15 | 8 | 100% |
| `include_en_clear` | english_only, keyword_include | 10 | 20 | 20 | 10 | 100% |
| `exclude_danshi` | keyword_exclude | 10 | 20 | 20 | 10 | 100% |
| `exclude_feichang` | keyword_exclude | 10 | 20 | 20 | 10 | 100% |
| `exclude_women` | keyword_exclude | 10 | 20 | 20 | 10 | 100% |
| `combo_start_len` | starts_with, length_max | 16 | 30 | 30 | 16 | 100% |
| `combo_para_no_exclam` | paragraphs_exact, no_exclamation | 12 | 15 | 15 | 12 | 100% |
| `combo_list_no_exclam` | list_exact_n, list_item_len_max, no_exclamation | 16 | 30 | 30 | 16 | 100% |
| `combo_english_start_max` | english_only, starts_with, word_max | 10 | 20 | 20 | 10 | 100% |
| `combo_include_len` | keyword_include, length_max | 12 | 25 | 25 | 12 | 100% |
| `combo_uppercase_wordmax` | english_only, uppercase_only, word_max | 10 | 20 | 20 | 10 | 100% |
| **合计** |  | **716** | **1618** | **1352** | **713** | **83.6%** |

## 校验漏斗 / 通过率

| 轮次 | API 调用 | 解析成功调用 | 返回候选 | 约束校验通过 | 接受入池 |
|---|---:|---:|---:|---:|---:|
| 1 | 284 | 277 | 1385 | 1332 | 700 |
| 2 | 12 | 11 | 55 | 11 | 4 |
| 3 | 10 | 10 | 48 | 2 | 2 |
| 4 | 11 | 10 | 50 | 3 | 3 |
| 5 | 10 | 10 | 50 | 2 | 2 |
| 6 | 8 | 6 | 30 | 2 | 2 |
| **合计** | **335** | **324** | **1618** | **1352** | **713** |

- API 调用成功 335/335（100%，单次尝试全部成功，无重试）；响应可解析出问答数组 324/335（**96.7%**）；11 次解析失败（`forbidden_letter_e` 4、`paragraphs_2` 3、`combo_para_no_exclam` 3、`paragraphs_3` 1），主要是段落类 answer 在外层 JSON 字符串里未转义换行，已丢弃并在后续轮次补抽。
- 共返回候选 **1,618** 条（平均每次可解析调用 4.99 条）。
- **约束校验通过率 = 1352/1618 = 83.6%**；其中第 1 轮 1332/1385 = 96.2%，后 5 轮只重试难规格（`forbidden_letter_e`、`zh_len_exact_20` 等）故整体被拉低。
- 漏斗：候选 1618 → 约束通过 1352 → question 合规 1333 → answer 质量 1327 → 去重通过 1326 → 入池 713（**候选接受率 44.1%**）。未入池 905 条中：`quota_full` 613 条（超额合格候选，非质量失败）、`constraint_fail` 266 条、`q_cn_num_unit` 12 条、`a_markdown` 4 条、`q_len` 3 条、`q_meta:JSON` 2 条、`a_refusal` 2 条、`dup_q_near` 1 条、`q_meta:只给` 1 条、`q_meta:列表` 1 条。
- 低通过规格原因：`forbidden_letter_e` 4.4%（9/203，英文禁用字母 e 极难）、`zh_len_exact_20` 13.3%（8/60，精确 20 字难）、其余规格 ≥80%。
- 语言：中文 568 条、英文 145 条。

## 长度分布

**answer 非空白字符数**（去空格/换行后，标点计入）：min 17，p10 29，p25 50，中位 143，p75 227，p90 338.8，max 914，均值 168.9。

| answer 非空白字符数区间 | <20 | 20-39 | 40-59 | 60-79 | 80-119 | 120-159 | 160-239 | 240-399 | 400-799 | >=800 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 条数 | 11 | 131 | 64 | 31 | 57 | 108 | 150 | 110 | 47 | 4 |

| 指标 | min | p10 | p25 | 中位 | p75 | p90 | max | 均值 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| answer 原始字符数（含空白） | 17 | 31.0 | 55 | 149 | 234 | 385.6 | 1109 | 183.3 |
| answer 汉字数 | 0 | 0.0 | 18 | 84 | 155 | 211.8 | 420 | 92.5 |
| prompt 字符数 | 44 | 56.0 | 74 | 103 | 143 | 225.0 | 335 | 120.9 |
| question 字符数（不含约束句） | 12 | 20.0 | 26 | 36 | 53 | 99.2 | 203 | 48.7 |

说明：短答来自 `length_max 30`、`word_max 20` 等规格；长答来自编码 JSON、段落、列表等规格。answer 最小 17 字符、最长 1,109 字符，无空答；汉字数为 0 的均为英文规格，分布双峰符合规格设计。

## 20 条抽检（prompt / answer 摘要）

抽样：`random.Random(20261222).sample(range(713), 20)`，行号按最终文件 1-based 升序；完整 prompt/answer 见 `.cache/sft_v20_extra/ifeval/spotcheck_20.json`。**20/20 独立校验通过**；人工通读：全部切题、无拒答/占位符/“以下是”套话，question 不泄露约束；约束均真实生效（见“约束”列：规格不同约束句不同）。`⏎` 表示原文换行，`‖` 分隔问题与约束句。

| # | 行号 | 规格 spec_id | prompt 摘要（问题 ‖ 约束） | answer 摘要 | 独立校验 |
|---:|---:|---|---|---|---|
| 1 | 94 | `ends_with_en_thanks` | We have kids and the living r… ‖ Answer in English only, and end your answ… | Use low open bins for toys and make clean-up a short dail… | ✅ |
| 2 | 98 | `list_exact_4_item_max_12` | 给模型的提示词总是很长，最后效果反而变差，可能的原因是什么？ ‖ 请用恰好4条编号列表回答，每条占一行，格式严格为“1. 内容”“2. 内容”“3.… | 1. 重点被无关内容淹没 ⏎ 2. 指令互相矛盾 ⏎ 3. 重复要求导致混乱 ⏎ 4. 超出上下文窗口 | ✅ |
| 3 | 156 | `exclude_feichang` | 有人说“在假设之前先想象替代方案”，这到底是什么意思？ ‖ 请用中文回答，回答中不得出现“非常”两个字。 | 这句话的意思是：面对一个判断时，不要急着为它找理由，先设想几种别的可能情形，看看哪一种更站得住。具体可以这样理解：… | ✅ |
| 4 | 167 | `list_exact_4_item_max_12` | 和朋友一起看电影，口味不一样，怎么避免选片时出现分歧？ ‖ 请用恰好4条编号列表回答，每条占一行，格式严格为“1. 内容”“2. 内容”“3.… | 1. 先定共同类型范围 ⏎ 2. 列出各自雷点清单 ⏎ 3. 选节奏适中的片子 ⏎ 4. 备一部替补片救场 | ✅ |
| 5 | 169 | `zh_len_max_30` | 旅行时手机内存不够，照片怎么快速整理？ ‖ 请用中文回答，全文不超过30个字（不计空格和换行，标点计入）。 | 连拍后只留最优张，用相册按地点批量删重复。 | ✅ |
| 6 | 195 | `zh_len_max_30` | 晚上睡前总忍不住刷手机，怎么戒掉？ ‖ 请用中文回答，全文不超过30个字（不计空格和换行，标点计入）。 | 睡前把手机放客厅充电，床只用来睡觉。 | ✅ |
| 7 | 221 | `combo_para_no_exclam` | 文章写完后越改越乱，怎么安排修改顺序才不至于推倒重来？ ‖ 请用中文回答，恰好分2个段落，段落之间用空行（连续两个换行）分隔，并且全文不得出现… | 修改应当分层进行，不要在同一个回合里既调结构又抠字眼。第一遍只读不论，通读全篇后判断核心观点是否立得住、得失材料是… | ✅ |
| 8 | 237 | `combo_uppercase_wordmax` | Is there a cheaper replacemen… ‖ Answer in English only. Every letter in y… | TRY A LOW-COST VPS WITH A CONTROL PANEL AND FREE CACHE. | ✅ |
| 9 | 349 | `uppercase` | What are some practical ways … ‖ Answer in English only. Every letter in y… | CHANGE ONE VARIABLE AT A TIME SO YOU KNOW WHAT CAUSED THE… | ✅ |
| 10 | 394 | `json_summary_keywords` | 我想教小孩认识燃烧和灭火的化学原理，有哪些安全又直观的演示… ‖ 只输出一个合法的 JSON 对象，不要使用 Markdown 代码块或任何额外文字… | {"summary":"可用蜡烛演示燃烧需要可燃物、氧气和着火点，用罩杯熄灭说明隔绝氧气，用小苏打与醋产生二氧化碳… | ✅ |
| 11 | 489 | `list_exact_3` | 团队代码评审总是拖很久，有没有工具能帮忙自动分配评审人并跟… ‖ 请用恰好3条编号列表回答，每条占一行，格式严格为“1. 内容”“2. 内容”“3.… | 1. GitHub 的 CODEOWNERS 配合自动分配规则，可以按目录把 PR 直接派给对应负责人，减少人工点… | ✅ |
| 12 | 492 | `english_only_plain` | I have heard that good postur… ‖ Answer in English only. Do not use any Ch… | Yes, there is a real link. When your rib cage is stacked … | ✅ |
| 13 | 506 | `zh_len_range_80_120` | 我们是一家做门店零售的小公司，最近打算分析用户复购行为，但… ‖ 请用中文回答，全文不少于80个字且不超过120个字（不计空格和换行，标点计入）。 | 先按手机号或会员卡号做归并，生成临时用户键，再计算首单日期和累计订单数。用RFM框架划分高低价值人群，观察不同人群… | ✅ |
| 14 | 530 | `zh_len_range_80_120` | 我平时工作忙，经常点外卖，晚上总想吃重口味的东西，这种饮食… ‖ 请用中文回答，全文不少于80个字且不超过120个字（不计空格和换行，标点计入）。 | 外卖为了好吃，常常油盐糖都放得多，长期吃会让味觉变得迟钝，清淡食物就尝不出香味，于是越吃越重口。晚上压力大时，身体… | ✅ |
| 15 | 533 | `word_max_20` | How can I check whether a his… ‖ Answer in English only, using at most 20 … | Compare multiple independent sources and check the author… | ✅ |
| 16 | 559 | `zh_len_range_80_120` | 极简之后总忍不住又买新东西，怎么才能克制住购物冲动？ ‖ 请用中文回答，全文不少于80个字且不超过120个字（不计空格和换行，标点计入）。 | 可以在下单前设置冷静期，把想买的东西记在清单上，等上几天再决定。多数冲动会自然消退。同时问自己：现有物品里是否有可… | ✅ |
| 17 | 621 | `sentence_exact_4` | 我听说颈椎不舒服就自己转圈活动一下就能缓解，这种做法靠谱吗 ‖ 请用中文回答，恰好写4句话，每句话都以句号（。）结尾；全文只使用句号这一种句末标点… | 快速大幅度转圈是有风险的，尤其是中老年人可能因此诱发头晕甚至椎动脉供血问题。颈椎保健的原则是缓慢、小幅度、无痛，活… | ✅ |
| 18 | 659 | `uppercase` | I set a big goal for this yea… ‖ Answer in English only. Every letter in y… | TRY SWAPPING THE OUTCOME FOR A PROCESS GOAL: INSTEAD OF "… | ✅ |
| 19 | 674 | `word_max_20` | What are simple ways to displ… ‖ Answer in English only, using at most 20 … | Use shadow boxes and labeled shelves with UV-filtering gl… | ✅ |
| 20 | 679 | `no_punctuation` | 儿童溺水事故多发生在什么情况下 家长需要警惕哪些情况 ‖ 请用中文回答，全文只能使用汉字、英文字母、数字、空格和换行，不得出现任何标点符号或… | 儿童溺水常发生在家长短暂离开视线的时候 哪怕只有片刻 ⏎ 家中浴盆水桶和鱼缸存水没有及时倒掉也是隐患 ⏎ 浅水区玩… | ✅ |

人工抽检备注：

- 20 条覆盖 14 个不同规格、含中英文、长短答、JSON/列表/段落/标点/大写/词数等；程序逐条复算（字/词/条/段/行、JSON parse、大小写、包含/排除、首尾、感叹号）全部一致。
- 第 394 行（`json_summary_keywords`）有一处措辞小瑕疵：“用罩杯熄灭”应为“用杯子罩住熄灭”；字段、类型、约束均正确。另有少量被强制关键词的答案略生硬（如 `combo_include_len` 的“安全地推进”），属“必须包含关键词”类约束的预期代价。
- 抽检仅用于质量观察，未据此改动数据；所有保留样本以脚本判定为准。

## 产出与留存

| 文件 | 说明 |
|---|---|
| `.cache/sft_v20_extra/ifeval_extra.jsonl` | **最终交付**，713 行，sha256 `6556135b…3233fba` |
| 002 `/root/autodl-tmp/sft_v20_extra/ifeval_extra.jsonl` | 已上传；行数/字节/sha256 与本地一致（713 / 500,734 / 同 sha256） |
| `.cache/sft_v20_extra/ifeval/gen_ifeval_extra.py` | 生成脚本（API、去重、轮次配额、入池） |
| `.cache/sft_v20_extra/ifeval/specs.py` | 49 个约束规格 + 生成侧校验器（自测 49/49：`_selftest_specs.py`） |
| `.cache/sft_v20_extra/ifeval/audit_ifeval_extra.py` | **独立**解析+校验+审计（不 import 生成器） |
| `.cache/sft_v20_extra/ifeval/audit.json` | 审计明细：类型计数、长度分位/直方图、去重、漏斗、逐规格通过率 |
| `.cache/sft_v20_extra/ifeval/accepted_meta.jsonl` | 713 条入池元数据（spec_id/types/round/topic 等） |
| `.cache/sft_v20_extra/ifeval/candidates_log.jsonl` | 1,618 条候选的判定记录（保留/拒绝原因） |
| `.cache/sft_v20_extra/ifeval/raw_calls.jsonl` | 335 次 API 调用记录（调用参数摘要、usage、解析状态） |
| `.cache/sft_v20_extra/ifeval/spotcheck_20.json` | 20 条抽检的完整 prompt/answer |
| `.cache/sft_v20_extra/ifeval/state.json` | 最终状态（配额、hash、耗时） |

## 局限与备注

- 规则校验只判定**显式格式约束**是否满足；未对答案事实正确性做全量判定（仅 20 条人工抽检 + 少量随机通读）。不做 LLM judge。
- 只与旧 `bench_ifeval` 297 条做了精确+近重复查重，并与 `accepted_meta` 互相核对；未对 IFEval 官方评测集或其它公开评测文本做全量 n-gram 去泄漏扫描（生成端未使用官方原文，题面主题为自建词表）。
- 11 次响应外层 JSON 解析失败（主要段落答案换行转义问题），已重试/丢弃，未做“修复式”再清洗；`forbidden_letter_e` 只保留 9/12 条，`keyword_exclude` 类整体仍有 39 条（3 个中文禁词规格各 10 条 + 字母 e 9 条）。
- **未合入 V20 stage1/unified**：本次只产出独立文件；如要进 V20 SFT，请把 `bench_ifeval_extra` 713 条并入后按既有规则去重（与旧 297 条已查重为 0 重复，但 stage1 其它来源未查）。
- **未训练、未 git commit、未改任何 checkpoint**；未改 `docs/sft/sft-v20-prep-20261222.md` 的既有配方。

## 复现

```powershell
python -X utf8 .cache/sft_v20_extra/ifeval/gen_ifeval_extra.py --fresh
python -X utf8 .cache/sft_v20_extra/ifeval/audit_ifeval_extra.py
python -X utf8 .cache/sft_v20_extra/ifeval/_upload_ifeval.py
```

生成使用 `.cache/_ds_key.txt`，审计脚本只读最终 jsonl；随机种子 `20261222`。GPU 节点未参与生成（纯本机 API 调用）；远端仅存放最终 jsonl。
