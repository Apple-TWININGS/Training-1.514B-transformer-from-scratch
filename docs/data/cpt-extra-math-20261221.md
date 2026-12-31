# 数学/推理 replay 候选审计与清洗（cpt_extra/math，2026-12-21）

> 执行人：audit-knowledge；机器：002（`autodl-container-304c4b8481-b1c13239`）。
> 范围：`/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed2/{replay_math,new_foreign_math,new_math_zh,new_reason_zh}`、`/root/autodl-tmp/new4/reasoning_bins`、`/root/autodl-tmp/corpus-v21/megamath`（选用此过滤版；未重复使用 `/root/autodl-tmp/new4/megamath_bins` 原始版）。
> **只读源 / 新目录输出**：没有修改任何输入目录或 `cpt800m_round2`，没有训练、没有 GPU 操作、没有 git commit。新产物在 `002:/root/autodl-tmp/corpus-knowledge-cpt/cpt_extra/math/`。

---

## 0. 结论

**有可用源，不需要退回到“仅用 SFT replay 代替”。** 最终选用并清洗：

1. **`reasoning_bins`**（`/root/autodl-tmp/new4/reasoning_bins`，12 shards，555,337,279 token / 342,563 docs）：英文数学竞赛/教材风格 **`Problem: … Solution: …` 自然题解**；严格过滤后保留全部合格部分 **191,580 docs / 124,501,998 正文 token**。
2. **`new_foreign_math`**（fixed2，5 shards，492,211,157 token / 162,798 docs）：英文 OpenMathReasoning 长链推理数学题解（原格式 `问题：… 解答：…` + `\boxed{}`）。把中文模板标签改写为英文 `Problem:` / `Solution:`，保留完整推理和最终答案；清洗后池 **161,722 docs / 488,212,285 正文 token**。由于总池超过目标，按固定种子的 hash 排序无偏抽取 **38,323 docs / 115,497,188 正文 token**。

**最终交付池**（`cpt_extra/math/`，8 个 uint16 shard，EOS=1）：

| 指标 | 数值 |
|---|---:|
| 输出文档数 | **229,903** |
| 输出正文 token（不含 EOS） | **239,999,186** |
| 输出 token（含 EOS） | **240,229,089** |
| 来源构成（正文 token） | reasoning_bins 124,501,998（51.9%） + new_foreign_math 115,497,188（48.1%） |
| 分片 | 8 片，约 30.0M token/片（末片 30.22M），详见 §4 |
| 输出格式 | 英文数学 **`Problem: …` + `Solution: …`**（自然竞赛题解 / 长链 CoT 均有）；LaTeX 保留，`\boxed{}` 最终答案保留为完整解答的一部分；无中文问答标签、无 `<\|…\|>`/ChatML/`<think>` 特殊 token、无 URL/图片链接、无题解以外的广告/HTML/代码页 |

**未选用**（审计后剔除）：`replay_math`、`new_math_zh`、`new_reason_zh`、`v21_megamath`（以及未重复选的 `new4/megamath_bins` 原始版）。

---

## 1. 审计方法

### 1.1 抽样与全量统计

对六个审计源（每个候选至少 100 片段 + 全文长度）：

- **全量精确 EOS/文档长度 census**：逐个 shard `np.memmap('<u2','r')` 找 EOS，统计 token 数、文档数、长度分位（min/p1/p5/p25/p50/p75/p95/p99/p99.9/max）、<16/<50/<100/<200/<500 短文档数、≥4096/≥8192/≥32768、空文档、相邻 EOS、末尾 EOS、尾残 token。**全量扫描覆盖六源全部 87 个 shard / 4.9B token**（`v21_megamath` 67 shard + `reasoning_bins` 12 + fixed2 三源/另一源）。
- **随机片段（120/源）**：shard 按 token 数加权、片内 offset 均匀、读到下一个 EOS 为止，最多 4,096 token；固定种子 `2026122201 + 源序号`。用于 token 加权训练视角的命中率。
- **随机完整文档（100/源）**：在全部 EOS 文档中均匀无放回抽 100 篇，整篇解码（census 显示只有 megamath 1 篇 0-token 空文档，样本最大 32k 内未触顶；单篇上限 32,768 token，少数 megamath/reasoning 长文可能被 sample cap 截，但 census 全量长度是真实值）；固定种子 `2026122211 + 源序号`。
- 抽样与解码产物：`.cache/cpt-extra-math/{census.json,samples.jsonl,decoded_samples.jsonl}`；特征：`{features_math.jsonl,summary_math.json,analyze_math.log}`；人工抽读与补充脚本：`inspect_math.py`、`sim_filter_math2.py`、`peek.log`。

### 1.2 判定口径

- 答案/题解泄漏类：`qa_cn`（同时有 `问题：`/`问：` + `解答：`/`答：`/`思考：`）、`qa_en`（`Problem:/Question:/Answer Choices:` + `Solution/Proof/boxed/answer`）、`ans_any`（`\boxed{}`、`####`、`The answer is`、中文“答案/故选/解析/解答/证明”）、`hash_ans`、`ans_is`、`boxed`、`answer_cn`、`analysis_cn`、`chat_template`（`<|begin_of_thought|>`/`<think>`/`### Human/Assistant` 等）、`template_first`。
- 数学性：`math_signal` = 数学关键词/LaTeX 命令/行内 `$…$` 计数 ≥3（同时看 `math_kw_per_1k`、`tex_per_1k`）；`cot_style` = “Let me/Wait/Hmm/Therefore/First…” 等推理连接词 ≥3 且 ≥200 token。
- 噪声：PUA、U+FFFD（**内部 vs 片段边界**分开）、控制符、罕见文字脚本、HTML 标签/实体、wiki/Markdown 标记、URL、图片 URL（含 `cdn.mathpix.com`、`![](...)`）、WARC/CC-MAIN、赌博/成人词、代码行（`def/class/import/for(...){` 等；**注意**：英文数学里的 `let x =` 会被过宽 JS 正则误报，已单独人工排除，不用于 drop）。
- 语言：`pure_latin`（CJK<10 且拉丁≥80）、`chinese_dominant`（CJK/字母≥0.5）。
- 重复：token-20gram `rep20>0.3`、空白归一后的重复句/重复段；抽样未见整篇重复（megamath 2%）。

> 注意：`wiki_any`/`gross_junk` 初版把 LaTeX 的 `{{`、`}}` 误当 wiki 标记；经人工抽读（`inspect_math.py`）确认数学源真实 wiki/HTML 极低（reasoning_bins 1% HTML 文档、new_foreign_math 0），因此最终清洗以**人工确认的 HTML/URL/图片/chat/garbage**为准，不使用被 LaTeX 污染的 composite flag。`new_foreign_math` 的 `code_any=9%` 也全是 `js_css` 对 “let k = …” 的误报；按行首代码行 `n_code_like≥2` 计数为 **0**。

---

## 2. 逐源审计结果

### 2.0 全量 census（精确；长度=正文 token 不含 EOS）

| 源 | shards | token | docs | mean | p50 | p95 | p99 | max | <100 | <200 | <500 | ≥4096 | EOS/尾 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `replay_math` | 1 | 831,588,252 | 1,510,194 | 549.7 | 215 | 1,326 | 10,082 | 31,184 | 64,654 | 681,730 | 1,261,962 | 38,497 | 全 EOS，0 尾残，0 空 |
| `new_foreign_math` | 5 | 492,211,157 | 162,798 | 3,022.5 | 3,017 | 4,848 | 5,387 | 7,015 | 0 | 0 | 96 | 30,732 | 全 EOS，0 尾残，0 空 |
| `new_math_zh` | 1 | 96,263,686 | 1,256,294 | 75.6 | 37 | 227 | 607 | 65,270 | **1,030,030** | **1,177,826** | 1,237,254 | 75 | 全 EOS，0 尾残，0 空 |
| `new_reason_zh` | 1 | 62,675,417 | 50,000 | 1,252.5 | 1,246 | 1,762 | 2,060 | 33,945 | 0 | 33 | 720 | 29 | 全 EOS，0 尾残，0 空 |
| `reasoning_bins` | 12 | 555,337,279 | 342,563 | 1,620.1 | 544 | 9,395 | 13,705 | 31,184 | 11,532 | 54,282 | 160,096 | 38,501 | 全 EOS，0 尾残，0 空 |
| `v21_megamath`（过滤版） | 67 | 2,998,322,510 | 4,593,663 | 651.7 | 501 | 1,588 | 3,377 | 33,431 | 217,741 | 809,107 | 2,288,102 | 31,212 | 全 shard 末 EOS；有 1 篇 0-token 空文档/1 对相邻 EOS；0 尾残 |
| 参考：`new4/megamath_bins`（未用） | 67 | —（原始版文件合计 6.3G bytes；未审计，不猜 token） | — | — | — | — | — | — | — | — | — | — | 原始版；已被 `ops/corpus/_megamath_blockdedup.py` 指出含块内长重复，选 v21 过滤版，未重复使用 |

> `v21_megamath` 为本地 `ops/corpus/_megamath_blockdedup.py` 过滤后的 `corpus-v21/megamath`（`ops/eval/_ab_filter_test.py` 注释“过滤后”；`new4/megamath_bins` 为“原始（含重复）”）。两者同名 bin 但字节数不同（new4 6.3G vs v21 5.6G），只审/只选 v21。`v21_megamath` 的 1 篇空文档在清洗时会被 `short_after_clean`/empty drop。

### 2.1 `replay_math`（fixed2，830.1M token / 1.51M docs）— **剔除**

审计（100 docs / 120 frags；片段 token 均值 1,293 / 中位 426；文档均值 699 / 中位 228.5；纯英文 100%）：

| 问题 | doc% | frag% | 说明 |
|---|---:|---:|---|
| `qa_template` | **100%** | 20% | 95% 文档以 `问题：`/`问题：…解答：` 等模板开头；片段从中间命中率低是随机 offset 造成 |
| `qa_cn`（问题：+解答：） | 75% | 0% | 其余多为英文 CoT/其他 QA 模板或 `<\|begin_of_thought\|>` |
| `qa_en` | 40% | 4.2% | 含 `Answer Choices:`/`The answer is`/`Solution` |
| `ans_any` / `ans_is` / `hash_ans` / `boxed` | **78% / 62% / 26% / 20%** | 41.7% / 30% / 10.8% / 19.2% | **确认上一轮“100% 指令/答案泄漏”方向成立**：几乎全部是“问题→答案/解答”格式，且大量直接答案行 |
| `chat_template`（`<\|begin_of_thought\|>` 等） | 5% | 19.2% | 5% 文档是 DeepSeek 风格 thinking 模板 |
| 短碎片（<200 / <500 token） | **42% / 79%** | 32.5% / 54.2% | 均值/中位极短；多为小题+短答 |
| `code_like≥2`（Python 解） | ~1%（抽样；宽 code_any 5% 含误报） | — | 可见 `解答：import math…` 等代码解混入；不适合作为自然语言数学 replay |
| `math_signal` | 66% | 80% | 有数学；但模板/答案问题为主 |

代表性原文（`decoded_samples.jsonl` 可回查；均来自 `replay_math` 抽样）：

- `replay_math_doc_0000`：`问题：A reduction of 35% in the price of oil enables a house wife to obtain 5kgs more for Rs.800… Answer Choices: (A) 42 … (E) 70 ⏎ 解答：Let's solve the multi-choice question step by step. … The answer is C`
- `replay_math_doc_0095`：`<|begin_of_thought|> ⏎ Okay, I need to solve this problem where Leo is trying to make either a or b exceed n with the minimum number of operations…`（Chat 模板 token 残留）
- `replay_math_doc_0012`：`…解答：import math ⏎ word = 'LEADING' …`（Python 代码解）
- `replay_math_frag_0000`（offset 等见样本）：`...`.45^{\circ}$ with $k=0,1,2,…$, …`，片段中仍有 `The answer is: 5` 等结尾。

**判定**：不进入 cpt_extra/math。即使过滤长文档/去代码，它仍是 100% 问题-答案/模板 QA 池，短碎片和答案泄漏浓度高，价值低；对 replay 不如 reasoning_bins/new_foreign_math。

### 2.2 `new_foreign_math`（fixed2，492.2M token / 162,798 docs）— **选用（清洗模板标签后）**

审计（100 docs / 120 frags；片段均值 1,807 / 中位 1,584.5；文档均值 3,130 / 中位 3,252 / min 512 / max 5,704；纯英文 100%）：

| 问题 | doc% | frag% | 说明 |
|---|---:|---:|---|
| `qa_cn`（问题：+解答：） | **100%** | 0% | 全部文档是 `问题：`+`解答：` 模板；片段级命中低只因片段从中间开始 |
| `boxed` / `ans_any` / `cot_style` | **99% / 100% / 100%** | 97.5% / 98.3% / 85.8% | 完整 OpenMathReasoning 英式 CoT：`Okay, so I need to… Hmm…`，结尾 `\boxed{}` 或 `The answer is` |
| `chat_template`/PUA/内部 U+FFFD/URL/图片 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 没有特殊 token、乱码或网页残留；`code_like≥2` = 0（宽 `code_any` 9% 是 `let x =` 误报） |
| 短文档（<200/<500 token） | 0 / 0 | —（frag 2.5% 随机落在末段可短） | 全量最短 306 token；无语料短页问题 |
| `rep_any`（内部重复句/段/rep20） | 1% | 1.67% | 抽样仅 1 例，不构成系统复读 |
| 数学信号 | `math_signal` 99%；`math_kw/1k=19.4`，`tex/1k=17.8` | — | 数学密度高，长解完整 |

代表性原文：

- `new_foreign_math_doc_0000`：`问题：⏎ Solve the inequality: $\max(\log_{3}{x},\log_{\frac{1}{2}}{x}) \leq 3$. ⏎ 解答：⏎ Okay, so I need to solve the inequality max(log base 3 of x, log base 1/2 of x) ≤ 3. Hmm, let me start by understanding what this max function means here…`
- `new_foreign_math_doc_0001`：`问题：⏎ A jar has 10 red candies and 10 blue candies. … ⏎ 解答：⏎ Okay, so I need to find…`
- `new_foreign_math_doc_0013`：`问题：⏎ Find the residue of the function \( f(z)=e^{-e^{1/z}} \) at \( z=0 \). ⏎ 解答：⏎ Okay, so I need to find the residue…`

**判定**：数学质量与完整性最好、无 OCR/网页噪声，唯一问题是 `问题：/解答：` 模板与最终答案泄漏形式；通过把标签改写为英文 `Problem:`/`Solution:`、保留完整解法与 `\boxed{}` 最终答案，符合“可用的英文数学题解（说明格式）”要求。清洗后 **161,722 docs / 488,212,285 正文 token** 可用（本包抽取 38,323 docs / 115,497,188 token）。**注意**：这批是英文 CoT 合成题解；若需求严格限定中文或禁止任何最终答案，可只使用 reasoning_bins（124.5M 正文 token），或另行掩码最终答案（本包未做答案掩码）。

### 2.3 `new_math_zh`（fixed2，95.0M 可用 token / 96.26M census token / 1,256,294 docs）— **剔除**

审计（100 docs / 120 frags；文档均值 71.1 / 中位 37.5，min 23，max 631；片段均值 190.9 / 中位 63.5；中文主导 98%）：

- **`qa_cn` 100%**、`template_first` 100%：`问：… 答：…` 模板；`chat_template` 6%。
- **极短**：`short_100` 83% / `short_200` 94% / `short_500` 98%；全量 **<100 token 1,030,030 篇（82.0%）**、<50 885,307 篇（70.5%）；中位仅 37 token。
- 内容以合成算术/解方程/小数值问答为主：`new_math_zh_doc_0000`：`问：解方程 -99x + -19 = 0 ⏎ 答：方程的解为：-0.1919191919191919`；`new_math_zh_frag_0000`：`66.21 = -6273.15`。
- `ans_any` 8% doc / 24% frag（答案行）；`rep_any` 1% doc（小样本）；`math_signal` 仅 13% doc（多数只有算术数字，没有自然语言数学关键词）。
- 英文/乱码/HTML/PII/赌博：0。

**判定**：不进入；它是合成低阶算术问答（短碎片 + 模板 QA），不是数学/推理 replay；<100 token 占 82%，与 CPT 自然语言目标不符。

### 2.4 `new_reason_zh`（fixed2，62.68M token / 50,000 docs）— **剔除**

审计（100 docs / 120 frags；文档均值 1,241.7 / 中位 1,231；中文主导 100%）：

- **`qa_cn` 100% / `template_first` 100%**：`问：… ⏎ 思考：…` 是 DeepSeek 式“用户问了什么→我该怎么做”的思考模板，不是数学解题推理。
- 内容为通用观点/规划/故事续写/生存策略等：`new_reason_zh_doc_0004` `问：你认为未来10年科技行业最有可能出现哪些变化？ ⏎ 思考：嗯，用户问的是未来10年科技行业…可能他们是对科技趋势感兴趣，或者想投资…`；`doc_0000` 给故事开头；`doc_0005` `…如何利用有限的资源和知识来寻找和创造新的机会…`。
- 数学性很低：`math_kw/1k=2.18`（reasoning_bins 21.8、new_foreign_math 19.4），`tex/1k=0.07`；`cot_style` 0%；`math_signal` 42% 只是文中出现“计算/证明”等词的偶然命中。
- 文本中夹带不可验证的数字/自造推理链（见 `new_reason_zh_frag_0000`：`…年均复合增长率达37.6%…德雷福斯技能获取曲线…`），不是可靠数学知识。
- 噪声：U+FFFD 内部 1/100 文档；其余无 HTML/URL/乱码；`rep_any` 0。

**判定**：不进入数学/推理 replay；若 SFT 需要通用中文思考语料可另议，但不属于数学源。

### 2.5 `reasoning_bins`（new4，555.3M token / 342,563 docs）— **选用（清洗后全留合格子集）**

审计（100 docs / 120 frags；文档均值 1,445.5 / 中位 627 / min 82 / max 12,876；片段均值 2,278.3 / 中位 2,449.5；纯英文 100%）：

| 问题 | doc% | frag% | 说明 |
|---|---:|---:|---|
| `qa_en` / `qa_template` | **94% / 100%** | 10.8% / 30% | 多数为 `Problem: … Solution: …`；是“题解格式”而非中文模板 QA |
| `chat_template`（`<\|begin_of_thought\|>`/`<think>`/`###` 等） | **15%** | **22.5%** | 主要是模型生成 CoT 的额外文档；这些文档很长，**占了相当大 token 份额**；按“不要模板/特殊 token”整篇丢 |
| 短碎片（<100 / <200 / <500 token） | 6% / 18% / 46% | 6.7% / 10.8% / 23.3% | 很多仅题面/短解；<200 整篇丢 |
| `url_any` / `image_any`（`cdn.mathpix.com`/`![](...)`） | 6% / 5% | 2.5% / 3.3% | Mathpix 图像链接；缺图几何题不可用；整篇丢 |
| `code_any`（行首代码行） | 6%文档（全部与 chat 模板重叠） | 14.2% | 模型 CoT 里的 Python 代码解；随 chat 文档一起丢 |
| 内部 U+FFFD / PUA / HTML | 1% / 0 / 1% | 0 | 少量 OCR 乱码/HTML；丢 |
| `math_signal` / `cot_style` | 100% / 49% | 95% / 75.8% | 数学密度高（`math_kw/1k=21.8`，`tex/1k=61.5`）；大量自然推理连接词 |
| `rep_any` | 1% | 0 | 抽样仅 1 例重复，无系统复读 |

代表性原文：

- `reasoning_bins_doc_0063`：`Problem: Suppose, medians $m_a$ and $m_b$ of a triangle are orthogonal. Prove that: (a)… (b)… ⏎ Solution: 1. *…`
- `reasoning_bins_doc_0058`：`Problem: Let $A$ be a finite set of positive reals, let $B = \{x/y\mid x,y\in A\}$ and let $C=\{xy\mid x,y\in A\}$. Show that $|A|\cdot|B|\le|C|^2$. … Solution: 1. **Define the sets…`
- `reasoning_bins_doc_0047`：`Problem: 3. We are given values of differentiable real functions f,g,h and derivatives of pairwise products at x=0… Find value of (fgh)'(0). ⏎ Solution: …`
- `reasoning_bins_doc_0085`：`<|begin_of_thought|> ⏎ Okay, I need to solve this problem where given an encrypted string…`（被 drop 的 chat 模板例）
- `reasoning_bins_doc_0002`：`… ![](https://cdn.mathpix.com/cropped/2024_05_06_e03b48fad60e6548aec7g-03.jpg?height=523…)`（被 drop 的图片链接例）

**判定**：**采用**，按 §3 规则清除 chat/模板特殊 token、Mathpix 图片/URL、短碎片、乱码、代码/无解文档后，保留 **191,580 docs / 124,501,998 正文 token**（保留率 **55.93% 文档 / 22.42% token**；token 保留率低是因为被丢的 chat/模型 CoT 文档长，虽然只占 15% 文档但占大量 token）。保留的文档是自然英文数学题解，质量高，作为本包“自然语言数学题解”主体。

### 2.6 `v21_megamath`（及 `new4/megamath_bins` 原始版）— **本轮不选用**

- 采用 `corpus-v21/megamath`（既有 block-dedup 过滤版；未用 `new4/megamath_bins` 原始版，避免重复/块内重复）。全量：67 shards、**2,998,322,510 token / 4,593,663 docs**，均值 651.7、中位 501、max 33,431；<100 token 217,741、<200 809,107、<500 2,288,102；有 **1 篇 0-token 空文档/1 对相邻 EOS**（其余 EOS 正常，0 尾残）。
- 审计（100 docs / 120 frags；文档均值 621.2 / 中位 449；片段均值 729.4 / 中位 440.5；纯英文 100%）：
  - `warc_any` **60% doc / 56.7% frag**：正文末尾/文中带 `CC-MAIN-2024-46/segments/…/warc/…warc.gz` 抓取路径；
  - `url_any` **56% doc / 55% frag**、图片 2%、HTML 1%，Markdown/wiki 粗旗标 27%（含 LaTeX 误报）；`qa_en` 39% doc（许多网页是数学 Q&A），`cot_style` 16%；
  - `code_any` 5% doc / 13.3% frag（代码/堆数据结构、Java 教程等混在数学里）；`gambling_any` 0% doc / 0.83% frag（peek 见 `baccarat` 等网页）；`pii_any` 1% doc（web 页联系方式/邮箱）；
  - 主题高度混杂：peek/样本可见球谐函数/雷达方程等自然数学，也有**银屑病“顺势疗法”**、水泥/管道计算、WARC 页脚、Baccarat 赌场软文、Java/堆代码等非数学或低质量网页；
  - 数学信号 77% doc / 63.3% frag，`math_kw/1k=17.8`、`tex/1k=4.56`（远低于 reasoning_bins 61.5 的 LaTeX 密度）；
  - 短页多（<200 21% doc / 25.8% frag；<500 51% / 56.7%）；`rep_any` 2% doc / 10% frag。
- **判定**：未选入最终 clean replay。优点是量大（约 3B token）且是自然语言数学网页；缺点是需要同时清洗 WARC 页脚、URL、HTML、代码、Q&A、赌场/广告、混合主题，且纯数学比例/质量明显低于 reasoning_bins。若后续需要更多“自然语言数学文章”可以单独用更严格规则（去 WARC footer、要求 math_kw 高、去 URL/代码/广告）再做一轮；但本轮目标 100–250M 已由 reasoning_bins+new_foreign_math 满足，不引入这份高噪声大源。

---

## 3. 采用的清洗规则与产出

### 3.1 选源

- **保留/清洗**：`reasoning_bins`、`new_foreign_math`
- **整源丢弃**：`replay_math`（模板 QA/答案泄漏/短碎片）、`new_math_zh`（合成算术短 QA）、`new_reason_zh`（非数学通用中文思考）、`v21_megamath`（本轮不采，见 §2.6）；`new4/megamath_bins` 原始版未使用（避免重复过滤版）。
- 因此不需要以“SFT replay 代替”；两源合计清洗后合格 353,302 docs / 612.7M 正文 token，足够支撑 150–250M replay。

### 3.2 规则（`math_clean_core.py`，可执行）

| 优先级 | 规则 | 适用源 | 动作/正则摘要 | 命中（全量精确） |
|---|---|---|---|---:|
| R1 | **Chat/special token 模板** `<\|begin_of_thought\|>`, `<\|end_of_thought\|>`, `<\|im_start\|>`, `<think>`, `### Human/Assistant`, `Human:/Assistant:` | 两源 | **整篇丢** | `chat_template` **56,991** 篇 |
| R2 | 清洗后 **<200 token** | 两源 | **整篇丢** | `short_after_clean` 50,956 篇 |
| R3 | Mathpix 图片/URL/原图 | reasoning_bins | 含 `https?://`、`cdn.mathpix.com`、`![](...)`、图片扩展名 → **整篇丢**（缺图/出处噪声，避免保留坏几何题） | `url_or_image` 38,246 篇 |
| R4 | 非数学/无数学信号 | 两源 | `math_score <2`（数学关键词 + LaTeX 命令 + `$…$` + `\(`/`\[`）→ 丢 | `no_math_signal` 2,778 篇 |
| R5 | OCR/乱码 | 两源 | 内部 U+FFFD、PUA、罕见脚本、控制符 → 丢 | `ocr_garbage` 1,112 篇 |
| R6 | 赌博/成人词 | 两源 | `baccarat/casino/betting/…/赌博/博彩/色情…` → 丢 | `gambling_or_adult` 1,032 篇 |
| R7 | HTML | 两源 | HTML 标签/实体/注释 → 丢（保真 LaTeX 不受影响） | `html` 665 篇 |
| R8 | 代码解 | 两源 | 行首代码行 `def/class/import/#include/…` ≥2 → 丢（**不**用 “let x =” 误报） | `code_solution` 274 篇 |
| R9 | reasoning_bins 无解答 | reasoning_bins | 无 `Answer/Solution/Proof/boxed/答案/解析/推理连接词` → 丢 | 0（全量实际未命中；经前面过滤后的合格样本均含解答/推理词） |
| R10 | new_foreign_math 必需标签 | new_foreign_math | 要求同时含 `问题：` + `解答：`；非此格式丢弃（抽样 100% 满足） | —（保留 161,722 篇） |
| T1 | **模板标签改写** | new_foreign_math | 开头 `问题：` → `Problem: `；`解答：` → `Solution: `（保留内容；共 161,722 篇） | `qa_labels_to_en` 161,722 篇 |
| T2 | Bbcode / 标题标记 / 空白归一 | 两源 | 去 `[i]`/`[b]` 等 BBCode、去 Markdown `#` 标题前缀（保留标题文字）、去零宽字符、压空行 | 少量 |
| D1 | **精确去重** | 两源合并 | 清洗后 token 序列 blake2b-128，全局保留首次出现 | **5 篇** |
| B1 | **目标池预算** | 两源合并 | 全部 reasoning_bins（124.50M <150M cap）+ 按 hash 排序无偏抽 new_foreign_math 至总正文 240M | new_foreign 161,722 → 38,323 篇（115.50M） |

### 3.3 各源 drop/保留（全量精确）

| 源 | input docs | input token | 清洗去重后 docs | 清洗后 token | 保留率 doc/token | 进入最终池 docs/token（正文） |
|---|---:|---:|---:|---:|---:|---:|
| reasoning_bins | 342,563 | 555,337,279 | 191,580 | 124,501,998 | 55.93% / 22.42% | **191,580 / 124,501,998**（全部合格者） |
| new_foreign_math | 162,798 | 492,211,157 | 161,722 | 488,212,285 | 99.34% / 99.19% | **38,323 / 115,497,188**（hash 随机子抽样） |
| 合计 | **505,361** | **1,047,548,436** | **353,302** | **612,714,283** | 69.91% / 58.49% | **229,903 / 239,999,186** |

**全量 drop 原因 Top**（合计丢弃 152,054 篇；另有 5 篇精确重复）：

| 原因 | 篇数 | 占输入文档 |
|---|---:|---:|
| `chat_template` | **56,991** | 11.28% |
| `short_after_clean` | **50,956** | 10.08% |
| `url_or_image` | **38,246** | 7.57% |
| `no_math_signal` | 2,778 | 0.55% |
| `ocr_garbage` | 1,112 | 0.22% |
| `gambling_or_adult` | 1,032 | 0.20% |
| `html` | 665 | 0.13% |
| `code_solution` | 274 | 0.05% |

（152,054 + 5 去重 + 353,302 保留 = 505,361；精确对账成立。`reasoning_bins` 的 doc 保留率低于 token 保留率，是因为被丢的 `chat_template` 模型 CoT 文档通常很长；所有数字来自全量任务 bin 汇总，不是外推。）

### 3.4 输出格式/保留理由

- 输出全部为**英文数学题解**：`reasoning_bins` 为自然竞赛题解（`Problem:`/`Solution:`/`Proof:` 格式）；`new_foreign_math` 为长链推理 CoT（原 `问题：/解答：` 已改为 `Problem:/Solution:`，保留“Okay, so I need to… Hmm…”自然思考与 `\boxed{}` 最终答案）。
- 符合任务“保留自然语言数学/推理文本或可用的英文/中文数学题解（说明格式）”：最终格式是 **English problem + worked solution**，LaTeX 保留，无中文模板标签；**没有短答案/Q&A-only 文档**（<200 token 全丢；replay_math/new_math_zh/new_reason_zh 整源剔除）。
- **`\boxed{}`/最终答案保留**：作为完整数学题解的结尾（而非“只看答案”的模板泄漏）；如果下游要求答案掩码，可在 mix 时再对 `\boxed{…}`/`The answer is …` 做替换，但本包按“可用的数学题解”保留。
- **未做答案正确性验证**：这些是源数据自带解答（reasoning_bins 来自竞赛题解，new_foreign_math 为 OpenMathReasoning CoT）；本审计只做格式/完整性/污染过滤，没有重新求解验证每条答案。建议下游若用于数学评测质量检查，抽 100 条人工核算或与标准答案比对。

---

## 4. 输出、EOS 校验与 10 条抽检

### 4.1 输出目录与文件

- 目录：`002:/root/autodl-tmp/corpus-knowledge-cpt/cpt_extra/math/`
- shards：`clean__part-000.bin` … `clean__part-007.bin`（8 片，uint16 little-endian，EOS=1）
- 元数据：`_math_extra_stats.json`、`_math_extra_validation.json`、`_math_extra_sample10.json`、`_math_extra_run.log`

| shard | tokens（含 EOS） | docs | bytes == tokens×2 | 末 EOS |
|---|---:|---:|---|---|
| clean__part-000.bin | 29,999,968 | 28,655 | ✓ | ✓ |
| clean__part-001.bin | 30,004,837 | 28,617 | ✓ | ✓ |
| clean__part-002.bin | 30,000,696 | 29,018 | ✓ | ✓ |
| clean__part-003.bin | 30,000,244 | 28,653 | ✓ | ✓ |
| clean__part-004.bin | 30,001,319 | 28,460 | ✓ | ✓ |
| clean__part-005.bin | 30,000,124 | 28,872 | ✓ | ✓ |
| clean__part-006.bin | 30,000,419 | 28,695 | ✓ | ✓ |
| clean__part-007.bin | 30,221,482 | 28,933 | ✓ | ✓ |
| **合计** | **240,229,089** | **229,903** | ✓ | 8/8 |

### 4.2 全量校验（`_math_extra_validation.json`）

- `VALIDATE ... shards 8 docs 229903 tokens 240229089 ALL_OK`
- 每 shard：**EOS 数 == docs**；**文件字节数 == tokens × 2**；每 shard 末尾为 EOS；**无空文档、无开头 EOS**；`first_is_eos=False`；`empty_docs=0`。
- 输出正文 token = 240,229,089 − 229,903 = **239,999,186**；与目标 240M 对齐（误差 814 token，来自按整篇文档截止预算）。

### 4.3 10 条输出抽检（固定种子 2026122301+99 随机取 10 篇；`_math_extra_sample10.json`）

| #（全局doc） | shard / doc | tokens | starts `Problem:` | 中文QA标签 | chat token | URL/图片 | math_score | 摘录（首 100 字符左右） |
|---:|---|---:|---|---:|---:|---:|---:|---|
| 13142 | 000 / 13142 | 617 | ✓ | 0 | 0 | 0 | 61 | `Problem: Let $ABC$ and $DEF$ be two triangles such that $A+D=120^{\circ}$… Prove they have the same…` |
| 35581 | 001 / 6926 | 702 | ✓ | 0 | 0 | 0 | 75 | `Problem: Calculate the sum $1+3+X+\cdots+15+17$. The answer is 81. What is the value of unknown variable…` |
| 60942 | 002 / 3670 | 307 | ✓ | 0 | 0 | 0 | 28 | `Problem: Solve the equation $3^m+7=2^n$ in integers. ⏎ Solution: The left side is not less than 7…` |
| 66122 | 002 / 8850 | 596 | ✓ | 0 | 0 | 0 | 84 | `Problem: 【Example 6】In $\triangle ABC$, prove: $h_a+h_b+h_c\geqslant 9r$ …` |
| 98237 | 003 / 11947 | 264 | ✓ | 0 | 0 | 0 | 13 | `Problem: 1. Prove that for any odd number $x$ the expression $x^3+3x^2-x-3$ is divisible by 48. ⏎ Solution: …` |
| 156077 | 005 / 12674 | 1,620 | ✓ | 0 | 0 | 0 | 173 | `Problem: Fix a function $f:\mathbb{N}\to\mathbb{N}$ and for any $m,n…$ define …` |
| 162052 | 005 / 18649 | 753 | ✓ | 0 | 0 | 0 | 65 | `Problem: Determine all pairs of positive integers $(x,y)$ such that: $x^4-6x^2+1=7\cdot 2^y$ …` |
| 181670 | 006 / 9395 | 3,152 | ✓ | 0 | 0 | 0 | 193 | `Problem: Evaluate the integral $\int_0^{1/2}\frac{x^3+2x^2-3}{x^2-1}\,dx$. ⏎ Solution: Okay, so I need to evaluate…` |
| 206870 | 007 / 5900 | 4,604 | ✓ | 0 | 0 | 0 | 501 | `Problem: How many positive integers $n\leq 2003$ satisfy … there exists an angle $\theta$…` |
| 215182 | 007 / 14212 | 677 | ✓ | 0 | 0 | 0 | 73 | `Problem: Which of the following statements is correct? ⏎ A: In the formula for the area of a circle $S=\pi r^2$…` |

- 10/10 均以 `Problem:` 开头，0 个中文模板标签，0 个 chat/special token，0 个 URL/图片，math_score 13–501；长度 264–4,604 token（含 1 个 reasoning_bins 短题解与 1 个长 CoT），均为完整问题+解答。
- 抽样 cjk_ratio=0.0（纯英文数学）；这是源语言决定的，**本包是英文数学/推理 replay**，不含中文数学。若要与中文 CPT 混料，建议作为英文数学 replay 桶独立加权（例如 1–3% 总权重），不要当作中文知识。

---

## 5. 耗时、产物、局限

### 5.1 耗时

- 全量清洗+编码：48 CPU worker、002，最终运行 `12:27:44 → 12:29:42`，约 **118 秒（1 分 58 秒）**（含 merge/选择/校验/10 篇抽检；`POOL_DONE 114.5s`）。审计 census+抽样 ~5.4s；无 GPU；临时工作目录已清理。源目录未写。

### 5.2 本地复现产物（`.cache/cpt-extra-math/`）

| 文件 | 用途 |
|---|---|
| `census.json` / `remote_census_sample_math.py` | 六源全量 census + 120 frags + 100 docs 抽样 |
| `samples.jsonl` / `decoded_samples.jsonl` / `decode_samples_math.py` | 抽样 token 与本地解码文本 |
| `analyze_math.py` / `features_math.jsonl` / `summary_math.json` / `analyze_math.log` | 六源特征/命中率/长度 |
| `inspect_math.py` / `inspect_math.log` / `peek.log` / `debug_code.py` / `sim_filter_math2.py` | 人工抽读、误报排查、过滤模拟 |
| `math_clean_core.py` / `remote_math_clean.py` / `test_math_clean.py` | 最终清洗规则、002 清洗脚本与本地规则测试 |
| `_math_extra_stats.json` / `_math_extra_validation.json` / `_math_extra_sample10.json` / `full_math.log` | 最终输出机器可读统计/校验/抽检/log 副本 |

### 5.3 局限/注意

- 未做 **与全部既有 SFT 数据的全量 hash/去重对照**：002 上 SFT JSONL 约 2–3GB（`sft021/`、`ladder_sft_*` 等），本轮审计未逐条比对；抽样输出无 `<|user|>`/`### Human`/`<think>`/中文 QA 模板；建议最终合并前对 SFT 数学题做 64-token hash/题干 hash 去重（尤其 new_foreign_math 来自 OpenMathReasoning，若 SFT 也用了同源题目需去重）。如果严格“不允许与 SFT 同题”，请把此包与 SFT 题干做 MinHash/精确 hash 对照后再混料。
- **英文占比**：本包 100% 英文；是符合任务“可用的英文/中文数学题解”的英文数学 replay，不是中文数学。若需要中文数学，只能从 reasoning_bins/new_foreign_math 之外找；本轮 `new_math_zh`/`new_reason_zh` 均不合格。
- **最终答案保留**：new_foreign_math 的 `\boxed{}` 与少数 `The answer is` 作为完整解法结尾保留；未做答案掩码。如需禁止最终答案，请对最终文本再做 `\boxed{…}`/`The answer is …` 掩码，并重新评估。
- **未验证解答正确率**：源自带解答，本审计只做格式/污染/完整性筛选；没有逐题重算。
- 输入中 `new4/megamath_bins` 原始版未审（按用户“选一个、别重复”）；按本地已知文档它含块内长重复，已选 v21 过滤版并审计。若 v21 过滤版内容与预期不符，需另做 megamath 单独深审。

---

## 附录 A：最终清洗判定（可直接运行）

完整实现 `math_clean_core.py`（关键正则已随报告版本保留）；核心顺序：

```python
# common
if CHAT.search(t): return None, "chat_template"          # <|begin_of_thought|>/<think>/### Human...
if "\ufffd" in t or PUA.search(t) or RARE.search(t) or has_ctrl(t): return None, "ocr_garbage"
if WARC.search(t): return None, "warc"
if GAMBLING.search(t) or ADULT.search(t): return None, "gambling_or_adult"
if HTML.search(t): return None, "html"
if len(CODE.findall(t)) >= 2: return None, "code_solution"
# source-specific
if source == "reasoning_bins":
    if URL.search(t) or IMAGE.search(t): return None, "url_or_image"
    if not (ANS.search(t) or SOLWORD.search(t) or COT.search(t)): return None, "no_solution_text"
if source == "new_foreign_math":
    if not ("问题" in t and "解答" in t): return None, "no_qa_labels"
if math_score(t) < 2: return None, "no_math_signal"
# rewrite new_foreign_math labels
t = re.sub(r"^\s*问题\s*[：:]\s*", "Problem: ", t, count=1)
t = re.sub(r"\n\s*解答\s*[：:]\s*", "\n\nSolution: ", t, count=1)
t = BBCODE.sub("", t)                 # reasoning_bins
t = re.sub(r"(?m)^\s*#{1,6}\s+", "", t)  # only markdown heading marks
# encode with tokenizer65k; if len(ids) < 200: short_after_clean; else token hash dedup + budget selection
```

**输出池构成选择**：`max_reasoning=150M`，目标正文 240M（`reasoning_bins` 124.50M 全取；`new_foreign_math` 从 488.21M 合格池按 `blake2b(hash|source|seed)` 排序无偏取前 ~115.50M）；两源合并后按 `blake2b(hash|'mix'|seed)` 混排，打包成 8 个均衡 shard。

**接入建议**：最终 manifest 可将 math replay 作为独立 profile/桶，`tokens=240,229,089`（含 EOS）、`sample_weight` 按总配比另定（例如给 1–3%，即 8–24M sample weight ≈ 0.03–0.1 遍）；不要和中文知识 wiki 直接混在一个 profile 里，保留英文数学来源标记更便于监控。

---

*报告完成：2026-12-21（Asia/Bangkok）；审计+清洗只写新目录 `cpt_extra/math`，未改源/cpt800m_round2，未训练，未 commit。*
