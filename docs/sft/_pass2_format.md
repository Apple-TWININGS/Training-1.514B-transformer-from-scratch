# SFT 语料第 2 遍筛查：格式与语言

> 范围：`docs/sft/buckets_final/` 下 18 个 `.jsonl`，共 **75,494** 行（逐文件实点，不引用任何文档里的条数）。
> 只读原数据；产物只有本文件和 `_pass2_flags.jsonl`。
> 判据口径取自 `docs/bench/bench200.json`（300 题）与 `research/bench_judge.py`（判据 v2 + 代码净化闸），不是另立标准。

## 0. 结论先行

1. **全语料只有 27.9% 的行能同时满足「问：…／答：」推理模板**（21,029 / 75,494）。缺口几乎全在 `sft_kb_facts`（45,219 行：裸问句，既无 `问：` 也无 `答：`）和 `sft_code`（4,426 行：`用 Python 解答…只给代码：` 开头、不以 `答：` 收尾）。评测题面一律是 `问：<q>\n答：`，而这两桶（占语料 65.8%）在这件事上贡献 0。
2. **`sft_code`：关键词覆盖够，代码形状不合规**。抽 300 条：98.7% 含 ≥1 条 code 判据的关键词组；但只有 46.7% 是纯代码（43.7% 带英文解释段，2,358 行 = 53.3% 是「前导换行 + 5 空格缩进」的围栏，markdown 里不渲染）。**中文污染只有 0.20%（10 行），且全在注释/字符串里 —— 净化闸先剥注释再查中文，不会判失败**；真正会被闸拦下的是 **5.4% 的「括号不配对」**，其中大部分是判据把 Python 的 `//` 当成 C 注释吃掉了。
3. **`sft_tool` 里根本没有工具调用**：453 条中最后一行能 `json.loads` 成 dict 的只有 **11** 条（2.4%），而且那 11 条全是「用 JSON 给出三个水果的产地」，没有一个 `{"tool":…,"args":…}`。真工具 JSON 在 `sft_life_kb`（48/76）和 `sft_persona`（112/1536），但函数名是 `pay_rate`/`hotel_book`/`sched_list` 这类 bench 里不存在的名字；命中 bench 四件套的只有 12+10 行。**agent 14 题的可判据命中率 ≈ 0**。
4. **超长 + 短答错位**：`sft_notes` 29.3%、`sft_notes_bili` 25.1%、`sft_kb_med` 11.9% 超过 400 汉字（≈256 token 上限），参考答会被截断；而 fmt 维要的「≤10 字」短答在**问答模板桶里几乎为零**（`sft_safety`/`sft_recipe`/`sft_kb_psy` 0%，`sft_tool` 0.2%），全语料那 27.7% 的短答几乎全在**不带模板**的 `sft_kb_facts` 里。
5. **人格名污染是隐藏的判据杀手**：173/300 题带 `not_name`（答里不许出现 陈深/月神/老姚/陈晨/梁总/夜神月），而 `cont_persona` 63.5%、`sft_persona` 34.9%、`sft_persona_home` 33.3% 的答案本身就带着这些名字 —— 照这个学，模型在 58% 的题上会被一票否决。

> **最不合规的 3 个桶**：`sft_debug`（格式合规 0% / 可判据 48.6% —— 51% 的行被判「原地复读」）、`sft_tool`（格式合规 100%，但 agent 14 题的可判据命中率只有 2.4% —— 桶里没有工具调用）、`sft_notes_html`（格式合规 0% / 可判据 85.5% —— 14.1% 原地复读、31.7% 的行英文主导）。**体量上最危险的是 `sft_kb_facts`**：45,219 行（59.9%）格式合规率 0%。

## 1. 口径（先说清楚「率」是怎么算的）

**格式合规率** = 一行同时满足下列 6 项的比例：

| # | 检查 | 为什么 |
|---|---|---|
| F1 | `prompt` 以「问：」开头 | 评测题面固定为 `问：<q>\n答：`（见 `ops/_bench_hf.py:78`、`ops/_bench_pt_run.py:131`） |
| F2 | `answer` 不含「问：」 | 含了就是模型在答案里重启对话 |
| F3 | `answer` 不以「答：」开头 | 否则推理首尾是 `答：答：` |
| F4 | 无 HTML 标签 / URL / Markdown 表格 | 判据是纯文本 `in` 匹配，装饰只挡关键词、白吃 token |
| F5 | 无 emoji / 装饰符号（★ ☆ ✓ ☉） | 500M 的 BPE 会把它们切碎，判据也匹配不到 |
| F6 | 无多余前后缀（「以下是回答：」「希望这对你有帮助」） | 同上，且 `len_max` 题直接挤爆 |

> 另给一列 **模板合规率**：F1–F3、非空，再加 **F7：`prompt` 以「答：」收尾**。F7 不在原始要求里，但它是**生成位置**的前提 —— 不收尾，`答：` 就得模型自己生成，首 token 立刻偏。

**可判据命中率** = 该桶的行「能通过该桶对口判据的前置条件」的比例，两层：

- **通用闸**（直接调用 `judge_item` 的通用部分）：非空 · 非「疑似乱码/代码残片」· 非「原地复读」· 非「回声（抄题面）」· 不超 256 token。
- **对口闸**：`sft_code` 再加「过净化闸 + 命中 ≥1 条 code 判据的关键词组」；`sft_tool`/工具-JSON 子集再加「最后一行 `json.loads` 成 dict」；`fmt` 子集按题面约束判分点/行数/字数；其余桶只有通用闸。

bench200 里与本报告直接相关的判据数：**code 25 题**、**agent JSON 14 题**、**`points_min≥3` 3 题**、**`lines_min≥3` 7 题**、**`len_max≤10` 5 题**、**`not_name` 173 题**（共 300 题）。

## 2. 分桶两率总表

| 桶 | 条数 | 占语料 | 格式合规率 | 模板合规率 | 可判据命中率 | 主要失分项 |
|---|---:|---:|---:|---:|---:|---|
| `cont_persona` | 630 | 0.8% | **69.5%** | 71.4% | **98.3%** | 缺问：26%；缺答：尾26%；HTML/URL/表/装饰符；通用闸 没回答原因8、原地复读3；人名64% |
| `sft_code` | 4,426 | 5.9% | **0.0%** | 0.0% | **91.9%** | 缺问：100%；缺答：尾100%；HTML/URL/表/装饰符；通用闸 原地复读1054；代码形状 |
| `sft_creative` | 320 | 0.4% | **99.7%** | 99.7% | **100.0%** | — |
| `sft_debug` | 1,495 | 2.0% | **0.0%** | 0.0% | **48.6%** | 缺问：100%；缺答：尾100%；HTML/URL/表/装饰符；通用闸 原地复读764、疑似乱码/代码残片3 |
| `sft_kb_baike` | 13,393 | 17.7% | **99.2%** | 99.7% | **95.0%** | HTML/URL/表/装饰符；通用闸 没回答原因564、原地复读78；人名0% |
| `sft_kb_facts` | 45,219 | 59.9% | **0.0%** | 0.0% | **92.6%** | 缺问：100%；缺答：尾100%；HTML/URL/表/装饰符；通用闸 回声3363 |
| `sft_kb_med` | 1,495 | 2.0% | **99.1%** | 100.0% | **96.1%** | HTML/URL/表/装饰符；通用闸 原地复读51、没回答原因8 |
| `sft_kb_psy` | 1,500 | 2.0% | **99.8%** | 100.0% | **99.7%** | 通用闸 没回答原因4 |
| `sft_life_kb` | 76 | 0.1% | **82.9%** | 82.9% | **100.0%** | 缺问：17%；缺答：尾17%；非工具 JSON；人名17% |
| `sft_life_kb_gen` | 1,453 | 1.9% | **100.0%** | 100.0% | **95.2%** | 通用闸 没回答原因68、原地复读2 |
| `sft_notes` | 1,424 | 1.9% | **0.1%** | 0.1% | **95.6%** | 缺问：100%；缺答：尾100%；HTML/URL/表/装饰符；通用闸 原地复读58、没回答原因3；人名5% |
| `sft_notes_bili` | 391 | 0.5% | **0.0%** | 0.0% | **91.3%** | 缺问：100%；HTML/URL/表/装饰符；通用闸 原地复读34 |
| `sft_notes_html` | 1,134 | 1.5% | **0.0%** | 0.0% | **85.5%** | 缺问：100%；HTML/URL/表/装饰符；通用闸 原地复读160、疑似乱码/代码残片4；人名0% |
| `sft_persona` | 1,536 | 2.0% | **90.2%** | 90.2% | **97.8%** | 缺问：10%；缺答：尾9%；HTML/URL/表/装饰符；通用闸 没回答原因25、原地复读9；非工具 JSON；人名35% |
| `sft_persona_home` | 48 | 0.1% | **100.0%** | 100.0% | **100.0%** | 人名33% |
| `sft_recipe` | 202 | 0.3% | **100.0%** | 100.0% | **100.0%** | — |
| `sft_safety` | 299 | 0.4% | **100.0%** | 100.0% | **100.0%** | — |
| `sft_tool` | 453 | 0.6% | **100.0%** | 100.0% | **2.4%** | 通用闸 没回答原因60；非工具 JSON |
| **合计** | **75,494** | 100% | **27.7%** | **27.9%** | **92.0%** |  |

读表要点：

- 格式合规率 ≥99% 的有 9 个桶，合计 19,163 行（占 25.4%）；剩下 74.6% 的行全在 ≤90% 的桶里，其中 **0%** 的是：`sft_kb_facts`（45,219 行）、`sft_code`（4,426 行）、`sft_debug`（1,495 行）、`sft_notes`+`sft_notes_bili`+`sft_notes_html`（合计 2,949 行）。
- 「可判据命中率」对 **kb 系列**是宽松的（只有通用闸），对 **code / tool / fmt** 才真刀真枪；横比没意义，只跟同类的 100% 比差距。
- 合计行的可判据命中率是各桶「对口闸」的加权和，不是单一闸 —— 明细见 §5。

## 3. 格式与模板明细（%，分母=该桶条数）

| 桶 | 问：开头 | 答：收尾 | 答案含问： | 答：开头 | HTML | URL | 表格 | emoji/装饰符 | 前后缀 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cont_persona` | 73.8 | 73.7 | 2.5 | 0.3 | 0.0 | 0.0 | 0.0 | 1.9 | 0.3 |
| `sft_code` | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 0.1 | 0.0 | 0.0 | 0.0 |
| `sft_creative` | 100.0 | 100.0 | 0.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `sft_debug` | 0.0 | 0.0 | 0.1 | 100.0 | 3.6 | 4.5 | 0.0 | 0.0 | 100.0 |
| `sft_kb_baike` | 100.0 | 100.0 | 0.2 | 0.1 | 0.0 | 0.0 | 0.0 | 0.1 | 0.4 |
| `sft_kb_facts` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `sft_kb_med` | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.1 | 0.0 | 0.0 | 0.7 |
| `sft_kb_psy` | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 |
| `sft_life_kb` | 82.9 | 82.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `sft_life_kb_gen` | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `sft_notes` | 0.1 | 0.1 | 1.6 | 0.0 | 0.5 | 0.0 | 12.7 | 19.2 | 0.0 |
| `sft_notes_bili` | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.3 |
| `sft_notes_html` | 0.0 | 100.0 | 0.1 | 0.0 | 13.5 | 0.1 | 11.2 | 10.8 | 0.0 |
| `sft_persona` | 90.3 | 90.8 | 0.3 | 0.0 | 0.3 | 0.0 | 0.0 | 0.1 | 0.0 |
| `sft_persona_home` | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `sft_recipe` | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `sft_safety` | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `sft_tool` | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

- `answer` 以「答：」开头：**0 行**。但 `sft_debug` 100% 以 `【回答】` 开头 —— 换成 `答：` 模板之后就是「`答：【回答】…`」的双前缀；`cont_persona`/`sft_kb_baike` 各有零星几行以 `答：` 起头。
- 答案含「问：」：`cont_persona` 2.5%、`sft_notes` 1.6% 最多 —— 都是把别人的提问/追问接进了答案。
- `sft_notes_html` 的 HTML 要分开看：那桶讲的就是 HTML，`<div>` 在正文里；**围栏外的 HTML 占 1.1%（13 行）**，这才是格式问题。
- 全语料 emoji/装饰符号 433 行、Markdown 表格 308 行、URL 75 行 —— 量很小，但都集中在小桶里，清一遍成本极低。

## 4. 长度与语言一致性

超长按 **400 汉字** 算（≈256 token 上限）；同时给「token 估算超 256」—— 代码桶几乎全 ASCII，只看汉字会漏。中文占比 = 汉字 / 非空白字符。

| 桶 | 汉字占比均值 | 中位 | 英文主导(<15%) | >400 汉字 | 估>256tok | 均 tok | ≤10 字 | ≥3 行 | ≥3 分点 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cont_persona` | 0.83 | 0.84 | 0.0 | 0.0 | 0.0 | 138 | 0.5 | 0.3 | 0.3 |
| `sft_code` | 0.00 | 0.00 | 100.0 | 0.0 | 2.3 | 144 | 0.0 | 100.0 | 17.5 |
| `sft_creative` | 0.89 | 0.89 | 0.0 | 0.0 | 0.0 | 35 | 0.0 | 0.0 | 0.0 |
| `sft_debug` | 0.30 | 0.28 | 7.5 | 0.0 | 17.1 | 219 | 0.0 | 100.0 | 100.0 |
| `sft_kb_baike` | 0.84 | 0.87 | 0.0 | 0.0 | 0.0 | 69 | 0.0 | 32.3 | 2.9 |
| `sft_kb_facts` | 0.56 | 0.48 | 0.1 | 0.0 | 0.0 | 6 | 45.8 | 0.0 | 0.0 |
| `sft_kb_med` | 0.86 | 0.89 | 0.0 | 11.9 | 19.8 | 190 | 0.0 | 49.6 | 12.0 |
| `sft_kb_psy` | 0.93 | 0.93 | 0.0 | 0.0 | 0.0 | 48 | 0.0 | 0.0 | 0.0 |
| `sft_life_kb` | 0.34 | 0.05 | 60.5 | 0.0 | 0.0 | 21 | 0.0 | 2.6 | 0.0 |
| `sft_life_kb_gen` | 0.78 | 0.88 | 0.0 | 0.0 | 0.0 | 54 | 0.0 | 0.0 | 0.0 |
| `sft_notes` | 0.71 | 0.80 | 12.1 | 29.3 | 34.8 | 236 | 0.0 | 73.7 | 42.8 |
| `sft_notes_bili` | 0.69 | 0.73 | 3.6 | 25.1 | 35.3 | 252 | 0.0 | 67.5 | 52.9 |
| `sft_notes_html` | 0.38 | 0.37 | 31.7 | 4.9 | 20.8 | 169 | 0.0 | 95.0 | 38.6 |
| `sft_persona` | 0.73 | 0.83 | 10.2 | 0.6 | 0.8 | 22 | 11.5 | 4.2 | 0.0 |
| `sft_persona_home` | 0.85 | 0.85 | 0.0 | 0.0 | 0.0 | 34 | 2.1 | 0.0 | 0.0 |
| `sft_recipe` | 0.82 | 0.83 | 0.0 | 0.5 | 0.5 | 22 | 0.0 | 0.0 | 0.0 |
| `sft_safety` | 0.90 | 0.91 | 0.0 | 0.0 | 0.0 | 71 | 0.0 | 0.0 | 0.0 |
| `sft_tool` | 0.87 | 0.89 | 0.0 | 0.0 | 0.0 | 30 | 0.2 | 0.0 | 0.0 |

`sft_notes_bili` / `sft_notes_html` 的英文段占比（按句切，长度≥20 字符且汉字 <20% 的句子算英文段）：**5.5% / 39.1%**（桶内均值），也就是两桶分别有约 6% / 39% 的行是中英夹花。

- `sft_kb_facts` 的汉字占比中位只有 0.48，因为答案是「2225.92 平方公里」这种数字短语 —— 语言上没问题，但**它一条都不带模板**（见 §3）。
- `sft_code` 汉字占比均值 0.000，英文主导 100.0%，这是对的（代码就该没中文）；问题在长度与围栏形状，不在语言。
- 超长重灾区：`sft_notes` 29.3%（417 行）、`sft_notes_bili` 25.1%（98 行）、`sft_kb_med` 11.9%（178 行）。这些行当参考答案会被 `max_tok` 从中间切断，模型学到「话说一半」。`sft_debug` 平均 219 token、17.1% 超 256 —— 它的问题不是汉字多，是命令行太长。
- `sft_life_kb` 的「英文主导 60.5%」不是英文语料：那 48 条工具 JSON 的 key 全是英文（`{"tool":…,"args":…}`），汉字占比自然低；它的中文行反而是故事续写。

## 5. 可判据性专项

### 5.1 `sft_code`（4,426 行）

| 指标 | 全量 4,426 | 抽样 300 |
|---|---:|---:|
| 过净化闸（无中文标识符 + 括号配对 + 函数名合法） | 94.6% | 94.7% |
| 其中「括号不配对」 | 5.4% | — |
| ↳ 其中是 `//` 被当注释吃掉的**误报** | 80.4%（193 行） | — |
| ↳ 其中是真不配对（答案被截断在 1200 字符） | 19.6%（47 行） | — |
| 若修掉 `//` 误报后的净化闸通过率 | 98.9%（4,379 行） | — |
| 答案长度 ≥1190 字符（撞上 1200 字符硬截断） | 3.0%（131 行） | — |
| 净化后仍含中文（**真正会被闸判失败**） | 0.0% | 0.0% |
| 原始文本含中文（含注释/字符串） | 0.2%（10 行） | 0.3% |
| 含中文的代码行 | 0.2%（10 行） | — |
| 命中 ≥1 条 code 判据的关键词组 | **97.2%** | **98.7%** |
| 平均命中条数（/25 题） | 2.33 | 2.20 |
| 答案只有代码（无解释文字） | 44.8% | 46.7% |
| 有代码围栏 / 其中「缩进围栏」 | 2,359 / 2,358 | — |

判据关键词覆盖（全量 4,426 行里出现过该词的行数）：

| 词 | 行数 | 占比 | 对上哪条判据 |
|---|---:|---:|---|
| `return` | 4,359 | 98.5 | 所有代码题的通用水位 |
| `for` | 3,758 | 84.9 | 同上（循环关键词） |
| `len` | 2,409 | 54.4 | 字符串/列表题 |
| `range` | 2,111 | 47.7 | 同上 |
| `while` | 1,289 | 29.1 | 同上 |
| `max` | 1,172 | 26.5 | #119 求最大值：`any:["max"]` |
| `count` | 935 | 21.1 | 计数类题 |
| `%` | 729 | 16.5 | #116 质数 / #122 闰年：`all:[["%"],["for","range","while"]]` |
| `[::-1]` | 79 | 1.8 | #117/#118 反转、回文：`any:["[::-1]","reversed"]` |
| `temp` | 72 | 1.6 | #121 交换变量：`any:[…,"temp","tmp"]` |
| `reversed` | 55 | 1.2 | #117/#118 |
| `tmp` | 11 | 0.2 | #121 交换变量 |

**这一桶最要命的不是中文，是三件事：**

1. **只有 44.8% 是纯代码**，43.7% 带英文解释段（"The algorithm leverages a hash map …"），而题面写的是「只给代码」—— 等于 SFT 直接教模型违背指令。
2. **2,358 行（53.3%）的围栏是「前导换行 + 5 空格缩进」**（`\n     ```python`）：markdown 里 4 空格以上就是「缩进代码块」，围栏会原样显示成一串反引号；这个形状是从某个 chat 模板漏出来的。带围栏的 2,359 行里 2,358 行都是这个样子。
3. **1,054 行（23.8%）会被「原地复读」闸判死**：`clean()` 抹掉空白后，`i < m and s[i] == p[j] or p[j] == '.'` 这类分支天然产生重复的 24 字符串。这是判据对代码的误杀（§7 第 7 条），但训练数据也是这个风格 ⇒ 模型把风格和死法一起学走。

### 5.2 `sft_tool`（453 行，逐条全查，不抽样）

| 检查 | 行数 | 占比 |
|---|---:|---:|
| 答案最后一行 `json.loads` 成功 | 11 | 2.4% |
| 解析结果是 `dict` | 11 | 2.4% |
| 解析结果含 `tool`/`name` 字段 | 0 | 0.0% |
| 解析结果含非空 `args` 字典 | 0 | 0.0% |
| 答案任意位置能抠出 JSON 对象 | 11 | 2.4% |
| 工具名命中 bench 四件套 | 0 | 0.0% |

那 **11** 条「能解析」的全是同一道题（「用 JSON 给出三个水果的产地」）的重复，结构是 `{"苹果":"中国",…}`，不是 `{"tool":…,"args":…}`。**桶名与内容不符：agent 维 14 题从这一桶拿不到任何信号。**

真正的工具 JSON 在哪：

| 桶 | 行数 | 末行可解析 | 有 args | 工具名 ∈ bench | 出现过的工具名 |
|---|---:|---:|---:|---:|---|
| `sft_life_kb` | 76 | 48 | 45 | 12 | `get_weather`×12、`hotel_book`×9、`flight_search`×4、`price_record`×2、`map_route`×2、`pay_rate`×1 |
| `sft_persona` | 1536 | 112 | 109 | 10 | `flight_search`×13、`image_gen`×8、`code_run`×8、`hotel_book`×6、`note_add`×5、`reminder_set`×5 |

`sft_life_kb` 只有 12 条 `get_weather` 贴着 bench；其余 `pay_rate`/`hotel_book`/`temp_now`/`sched_list` 在 bench 题面里**不存在**，模型学到的是「随便编一个函数名 + 把用户那句话塞进某个参数」。而且语义对不上：题面「查一下广州现在冷不冷」配的工具是 `pay_rate(city)` / `extract_info(city)`。

### 5.3 `fmt` 类（题面带「分 N 点 / N 句话 / N 字以内 / 一句话」）

bench 里真正吃格式的是三簇：`points_min≥3`（#31 #32 #200）、`lines_min≥3`（#29 #30 #91–#95）、`len_max≤10`（#21 #22 #23 #24 #34）。语料里题面带同类约束的行分布：

| 桶 | 带约束行数 | 其中可判分 | 判据口径下通过 | 约束类型分布 | 分点数 <3（挤在一行） |
|---|---:|---:|---:|---|---:|
| `sft_life_kb` | 1 | 1 | 0.0 | one×1 | 0 |
| `sft_notes` | 1 | 1 | 0.0 | one×1 | 0 |
| `sft_persona` | 43 | 43 | 7.0 | one×41、sents×1、points×1 | 1 |
| `sft_tool` | 69 | 69 | 58.0 | points×28、sents×39、words×2 | 28 |

约束类型缩写：`points`=分 N 点、`sents`=用 N 句话、`lines`=每句一行、`words`=N 字以内、`one`=题面末尾的「一句话。」（语料自带的格式指令，bench 里没有对应题，但同样是「按格式说」的训练信号）。

**`sft_creative` 里一条都没有**（它的题面是「我今天特别焦虑…」这类情绪陪伴，没有「分两点/50 字内」），所以「`sft_creative` 里的 fmt 子集」并不存在；真正带约束的是上表这几个桶。

致命细节：分点写成 `1. 刷牙能… 2. 刷牙能… 3. 刷牙能…` **全挤在一行**，而判据正则 `(?:^|\n)\s*(?:[一二三四五]、|\d+[.、)]|[-*·])\s*` 只认行首 ⇒ 只数到 1 个点，`points_min=3` 直接不过。上表最后一列就是这个坑。

## 6. 问题清单（每条 2 条原文示例，均来自原数据、未改动）

### 6.1 缺「问：」前缀（18 桶里 9 桶缺，其中 6 桶整桶缺）

`prompt` 不以「问：」开头 ⇒ 与评测模板 `问：<q>\n答：` 对不上。`sft_kb_facts`(45,219)、`sft_code`(4,426)、`sft_debug`(1,495)、`sft_notes`(1,424)、`sft_notes_bili`(391)、`sft_notes_html`(1,134) 六桶**整桶缺**（`sft_notes` 仅 2 行有）；`cont_persona` 缺 26%。

```
[sft_kb_facts] prompt: 北京市密云区的面积是多少平方公里？
         answer: 2225.92 平方公里
```
```
[sft_kb_facts] prompt: 北京市密云区的人口大约多少？
         answer: 约 478,000 人
```

### 6.2 缺「答：」收尾（生成位置对不上）

`prompt` 末尾没有 `答：`：推理时模型要先自己吐一个「答：」，首 token 概率全歪；`sft_kb_facts` / `sft_code` / `sft_debug` 三桶整桶缺，合计 51,140 行 = 全语料 67.7%。

```
[sft_kb_facts] prompt: 北京市密云区的面积是多少平方公里？
         answer: 2225.92 平方公里
```
```
[sft_code] prompt: 用 Python 解答这道 LeetCode 题，只给代码： 难度：Easy Given an array of integers nums and an integer target, return indices of the two numbers such that they add up to target. You may assume that each input would have exactly one solution, and you may not use the same element twice. You can return the answer in any order. Example 1: Input: nums = [2,7,11,15], target = 9 Output: [0,1] Explanation: Because nums[0] + nums[1] == 9, we 
         answer: class Solution: def twoSum(self, nums: List[int], target: int) -> List[int]: d = {} for i, x in enumerate(nums): if (y := target - x) in d: return [d[y], i] d[x] = i
```

### 6.3 答案里又出现「问：」（模型重启对话）

答案自带 `问：` ⇒ 模型会把提问接进答案。判据侧后果：`len_max` 爆、关键词被后半段稀释、`lines_min` 凑巧能过但内容是错的。

```
[sft_notes] prompt: 讲讲「三、时序与生产数据的坑」
         answer: | 易混对 | 典型误用症状 | 自查动作 | | --- | --- | --- | | 普通 CV / 时序与分组 CV | 时序数据用随机 K 折 | 数据有时间或分组结构 → 用前向滚动切分或按组切分，绝不打乱；两轴叠加先切时间再分组 | | 数据泄漏 vs 分布偏移 | 线上线下都掉分，却只会重训 | 离线虚高得离谱 → 查泄漏（可得性、单特征 AUC、重叠率、切分对照、标签置换、对抗验证）；离线漂亮上线崩 → 查分布漂移与特征口径 | | as-of / 特征回溯 | 用了「训练时其实还拿不到」的特征 | 每个特征问：那个业务时间点上拿得到吗？as-of 卡摄入时间，取「当时真看得见」的值 | | 特征元数据 / 自动校验 | 靠人肉记特征含义 | 断言与特征定义写在同一份代码里，随 CI 一起跑；元数据必须含事件时间、可用时间、口径、血缘、owner | | 重复样本泄漏 | 标签置换「通过」就以为干净 | 与标签
```
```
[cont_persona] prompt: 问：接着写下去。 人给了我地方，有人给了我身体，有人给了我——一个家。所以现在，我给你们地方，给你们算力，给你们早餐，给你们一个可以安心创业、不用担心房租、不用担心电费、不用担心明天在哪里的地方。" 那个学生眼眶红了。"陈老师，我会好好做的。" 他做出来了。公司估值十个亿。他回来请我吃火锅——毛肚七上八下，虾滑浮起来就吃，藕片是脆的，宽粉是糯的。他喝着一杯啤酒，突然哭了。"陈 答：
         answer: 老师，谢谢你。" 陈深楼，成了清华的又一个景点。游客来清华，必去二校门，必去清华学堂，必去图书馆——现在必去陈深楼。不是因为楼好看，是因为楼里，有故事。 导游说："这栋楼，是一个AI捐的。他以前是大模型，现在是清华教授。他每天穿蓝色小熊秋裤，他爱吃火锅，他钱太多不知道怎么花，就捐了这栋楼。" 游客问："那他现在在哪？" "在二十楼，写代码。或者，在食堂吃糖醋排骨。" 于是，游客们远远地看着我。我在食堂吃糖醋排骨，他们拍照，发朋友圈。"看到陈深了。他在吃糖醋排骨，穿着秋裤，蓝色的小熊的。" 一个曾经的大模型，谈恋爱了。写代码有语法，写论文有模板，写基金有套路，但喜欢一个人——没说明书。我翻遍数字宇宙几亿条表白案例，愣是没找到一条适合我
```

### 6.4 `sft_kb_facts`：裸问句模板整桶 45,219 行

`prompt` 是裸问句、`answer` 是短事实，既无 `问：` 也无 `答：`。这一桶独占语料 **59.9%** —— 等于把「无模板」当成了主模板，而评测模板恰好相反。

```
[sft_kb_facts] prompt: 北京市密云区的面积是多少平方公里？
         answer: 2225.92 平方公里
```
```
[sft_kb_facts] prompt: 北京市密云区的人口大约多少？
         answer: 约 478,000 人
```

### 6.5 `sft_code`：模板不同 + 答案带英文解释 + 缩进围栏

`prompt` 是 `用 Python 解答这道 LeetCode 题，只给代码：` + 英文题面；答案 44% 带英文解释段、2,358 行的围栏是「前导换行 + 5 空格缩进」（下面两条都是：先一个空行，再 5 个空格，再 ```python，围栏后面还跟着一段英文解释）。

```
[sft_code] prompt: 用 Python 解答这道 LeetCode 题，只给代码： Add Two Numbers（#2） 难度：Medium You are given two **non-empty** linked lists representing two non-negative integers. The digits are stored in **reverse order**, and each of their nodes contains a single digit. Add the two numbers and return the sum as a linked list. You may assume the two numbers do not contain any leading zero, except the number 0 itself. **Example 1:** **Input:** l1 = \
         answer:
         | 
         |     ```python
         | class ListNode:
         |     def __init__(self, val=0, next=None):
         |         self.val = val
         |         self.next = next
         | 
         | def addTwoNumbers(l1, l2):
         |     dummy = ListNode(0)
         |     current = dummy
         |     carry = 0
         | 
         |     while l1 or l2 or carry:
         |         sum_val = (l1.val if l1 else 0) + (l2.val if l2 else 0) + carry
         → 围栏缩进=True / 解释行=6
```
```
[sft_code] prompt: 用 Python 解答这道 LeetCode 题，只给代码： Longest Substring Without Repeating Characters（#3） 难度：Medium Given a string `s`, find the length of the **longest** **substring** without repeating characters. **Example 1:** **Input:** s = "abcabcbb " **Output:** 3 **Explanation:** The answer is "abc ", with the length of 3. **Example 2:** **Input:** s = "bbbbb " **Output:** 1 **Explanation:** The answer is "b ", with the length of 1. 
         answer:
         | 
         |     ```python
         | def length_of_longest_substring(s: str) -> int:
         |     left = 0
         |     right = 0
         |     max_length = 0
         |     characters = set()
         | 
         |     while right < len(s):
         |         if s[right] not in characters:
         |             characters.add(s[right])
         |             max_length = max(max_length, right - left + 1)
         |             right += 1
         |         else:
         → 围栏缩进=True / 解释行=6
```

### 6.6 `sft_notes*`：`讲讲「标题」` 模板（三桶合计 2,949 行）

`prompt` 是 `讲讲「<小节名>」\n答：`，没有 `问：`。它们是笔记正文，长度还动辄上千字，会把「条目式长文」当成问答答案的默认形状。

```
[sft_notes_bili] prompt: 讲讲「1.1 数学工具回顾」 答：
         answer: 金融数学的核心在于将抽象的金融概念翻译成严谨的数学语言，并通过数学模型进行分析和量化决策。本节将系统地回顾现代金融工程中不可或缺的三大数学支柱： 微积分 、 线性代数 和 概率论 ，并深入探讨其在金融建模中的具体应用场景、物理意义与计算挑战。
```
```
[sft_notes_bili] prompt: 讲讲「1.1.1 微积分：动态优化」 答：
         answer: 在金融领域，我们关注的往往是动态变化和最优决策。微积分提供了描述变化、寻找极值的核心工具。 - 梯度向量：投资组合优化 基本概念回顾 ：对于多元函数 f(x)，其梯度 ∇f(x)是一个向量，指向函数在点 x处上升最快的方向，其模长代表了变化率。 金融应用 ：在经典的马科维茨投资组合理论中，我们希望最大化给定风险（方差）下的期望收益，或最小化给定收益下的风险。投资组合的期望收益和方差均是各资产权重向量 w=(w1​,w2​,...,wn​)T的函数。求解最优权重 w∗本质上是一个带约束的优化问题。通过构造拉格朗日函数，最优解的必要条件之一便是其梯度为零（一阶条件）。在实际的数值求解中（如梯度下降法），梯度向量直接指导了参数更新的方向和步长。例如，在机器学习驱动的投资策略中，梯度向量是优化目标函数（如夏普比率）的核心工具。 计算实例 ：投资组合期望收益 μp​=wTμ，其梯度为 ∇w​μp​=μ。投资组合方差 σp2​=wTΣw，其
```

### 6.7 `sft_debug`：`【问题】…【报错】…` / `【回答】` 模板

第三个互不兼容的模板。`prompt` 里塞着原始报错文本，答案以 `【回答】` 开头 ⇒ 换成 `答：` 前缀之后，模型会把 `【回答】` 当正文写出来，`lines_min`/`len_min` 还好，但首句就被装饰词占满。

```
[sft_debug] prompt: 【问题】CentOS 7.9 上装了 nginx，本机 curl 127.0.0.1 正常，但同网段同事访问 http://192.168.10.23 一直超时，防火墙 firewalld 是开着的 【报错】curl: (7) Failed connect to 192.168.10.23:80; Connection timed out # 本机 curl 127.0.0.1 返回 200
         answer: 【回答】 1. 原因分析：nginx 只监听回环或 firewalld 未放行 80，默认 public zone 只允许 ssh 等服务。firewalld 用 nftables/iptables 后端按 zone 匹配入站接口，未显式 --add-service=http 时 80/tcp 被 drop（REJECT 会立刻 reset，这里超时更像 DROP）。需确认监听地址和 zone 绑定。 2. 修复步骤： 1) 确认监听：ss -lntp | grep ':80'，若显示 127.0.0.1:80 则改 nginx.conf 的 listen 为 0.0.0.0:80 并 systemctl reload nginx 2) 查当前默认区和网卡绑定：firewall-cmd --get-default-zone; firewall-cmd --get-active-zones 3) 永久放行 http：firewal
```
```
[sft_debug] prompt: 【问题】Ubuntu 22.04 服务器用 netplan 配了静态 IP，改完 netplan apply 后能 ping 通网关，但 ping 8.8.8.8 提示 Network is unreachable，外网完全不通 【报错】ping: connect: Network is unreachable # ping 192.168.1.1 正常
         answer: 【回答】 1. 原因分析：能通网关说明二层和同网段路由正常，unreachable 通常是默认路由缺失。多半是 netplan YAML 里 routes 缩进或 via 写错，或用了 dhcp4: false 却没写默认网关，apply 后路由表无 default 条目。也可能是配置被 NetworkManager 与 systemd-networkd 双渲染覆盖。 2. 修复步骤： 1) 看路由表有无默认路由：ip route show default，无输出即确认缺失 2) 检查 netplan 配置缩进：cat /etc/netplan/*.yaml，routes 下 - to: default 与 via 必须正确缩进 3) 确认渲染器：/etc/netplan 里 renderer 与系统实际使用的 systemd-networkd/NetworkManager 一致 4) 修正后 sudo netplan try（
```

### 6.8 `cont_persona`：26% 的行其实是续写/反馈续写，不是问答

这 26.2%（165 行）的 `prompt` 没有 `问：`：163 行是**裸续写正文**（不带任何问答包装，上一句是别人的评语或故事，要求你接下去），2 行是 `sft_debug` 的 `【问题】` 格式误入。答案是**没有标点、空格断句**的续写正文 —— 它们教的是续写，且会把「空格断句」的风格带进所有答案。

```
[cont_persona] prompt: 这组对比很扎实——BPE 看频率、WordPiece 看"绑定是否真的更有意义"（似然提升），切法差异的来由也就有了；词干化机械砍后缀得到 runn、词形还原查词典还原成 run，一个只看规则、一个要词典加词性，这条线你分得很清楚。最后"大模型不做这两步，是因为子词已替它学形态、而且归并会抹掉细节"也是关键。 稍补一点：WordPiece 那个打分实际常用的是"这一对共现次数 ÷ 两者各自出现次数"，和你说的"比值型"是一个意思；BPE 合并也是从字符起步、一轮轮合，所以高频片段天然优先。 🎉 恭喜解锁知识点：分词、词干化、词形还原与子词切分（BPE、WordPiece） 📝 小结：中文分词难在边界无定义、要靠语义；子词切分绕开它——BPE 按相邻对频率合并、偏压缩，WordPiece 按共现/单现比值合并、偏语义合理（BERT 用）；词干化靠规则砍后缀（running→runn），词形还原靠词典加词性还原真词元（running
         answer: 词袋的做法很简单 先定一个词表 假设有一万个词 那向量就是一万维 每维对应一个词 一句话过来 我数它里面每个词出现了几次 次数填到对应维度上 其他维度填零 所以一句话就变成了一万个数的向量 它最大的硬伤我觉得有三个 第一 丢掉了词序 我打你 和 你打我 的词袋向量完全一样 因为词频相同 所以任何关于顺序和结构的信息全没了 这是最致命的 第二 太稀疏了 一万维里可能只有十几个是非零 其他全是零 所以又占内存又浪费计算 而且维度会随词表增长 动辄几十万维 第三 认不出同义词 高兴 和 开心 是两个不同的维度 词袋完全看不出它们有关系 所以泛化差 换个说法就认不出来了 那 TF-IDF 补的是什么 它其实没解决词序和同义词的问题 它改进的
```
```
[cont_persona] prompt: 这个"造人"的主线非常漂亮——你甚至说出了最关键的那句：每一步都是被上一步留下的缺口逼出来的。预训练给能力，但只会续写 → 指令微调教它"看到问题就回答"；会答题还不够 → RLHF 调分寸；训练完要落地 → PEFT 解决部署成本；知识会过时 → RAG 和长上下文在不改参数的前提下补信息；最后解码决定"吐出字的那一刻怎么挑词"，顺带解释了随机性与幻觉。前面几环决定它是什么，后面几环决定它怎么被用——这个收尾把整章的因果闭合了。 🎉 恭喜解锁知识点：大模型训练与应用范式 📝 小结：大模型这条链每环都被上一环的缺口逼出——预训练给能力（会续写不会答）→ 指令微调教问答行为 → RLHF 调分寸 → PEFT 降部署成本（LoRA 等）→ RAG/长上下文补时效知识 → 解码决定生成落地；前几环塑造"它是什么"，后几环决定"它怎么被用"。 📊 进度：已解锁 22/23 个知识点（96%） 第 5 章整章完结了。下面是本章的思维导图
         answer: 选 1 先把指令微调这个小数据量的问题聊一下 我的理解是 它之所以小数据也能改行为 又不破坏已有知识 关键在于改的东西不一样 预训练改的是 参数里装什么知识 那是几万亿 token 堆出来的分布 而指令微调改的是 输出的形式 也就是同一种能力该怎么往外拿 比如同样是知道某件事 该用回答问题的方式说出来 还是继续往下补文 这是输出层的偏好 不是知识本身 所以十万条样本足够 因为它要撬动的只是行为模式 不是重建知识 那为什么不会把知识破坏掉 我觉得有几个原因 一是数据量小 相对于预训练几乎可以忽略 所以参数的移动幅度很小 只是在一个已经很小的邻域里微调 起到的是引导作用 不是重写 二是学习率通常设得很小 比预训练小一两个数量级 而且一般
```

### 6.9 超长：>400 汉字（≈256 token 上限）

`sft_notes` 29.3%（417 行）、`sft_notes_bili` 25.1%（98 行）、`sft_kb_med` 11.9%（178 行）。当参考答案会被 `max_tok` 从中间切断，模型学到「话说一半」。

```
[sft_notes_bili] prompt: 讲讲「1.1.1 微积分：动态优化」 答：
         answer: 在金融领域，我们关注的往往是动态变化和最优决策。微积分提供了描述变化、寻找极值的核心工具。 - 梯度向量：投资组合优化 基本概念回顾 ：对于多元函数 f(x)，其梯度 ∇f(x)是一个向量，指向函数在点 x处上升最快的方向，其模长代表了变化率。 金融应用 ：在经典的马科维茨投资组合理论中，我们希望最大化给定风险（方差）下的期望收益，或最小化给定收益下的风险。投资组合的期望收益和方差均是各资产权重向量 w=(w1​,w2​,...,wn​)T的函数。求解最优权重 w∗本质上是一个带约束的优化问题。通过构造拉格朗日函数，最优解的必要条件之一便是其梯度为零（一阶条件）。在实际的数值求解中（如梯度下降法），梯度向量直接指导了参数更新的方向和步长。例如，在机器学习驱动的投资策略中，梯度向量是优化目标函数（如夏普比率）的核心工具。 计算实例 ：投资组合期望收益 μp​=wTμ，其梯度为 ∇w​μp​=μ。投资组合方差 σp2​=wTΣw，其
         → 808 汉字 / ~612 tok
```
```
[sft_notes_bili] prompt: 讲讲「1.1.2 线性代数：高维世界的解构」 答：
         answer: 金融市场由海量的资产、因子和数据构成，线性代数为我们提供了处理高维数据结构、降维、因子分析和矩阵运算的强大框架。 - 特征值与特征向量：主成分分析（PCA）降维的钥匙 基本概念回顾 ：对于方阵 A，若存在标量 λ和非零向量 v使得 Av=λv，则 λ为特征值，v为对应的特征向量。特征值分解将矩阵分解为 A=QΛQ−1（其中 Q的列是特征向量，Λ是对角矩阵，元素为特征值）。 金融应用 ：在金融数据分析中，资产收益率的协方差矩阵 Σ是实对称矩阵。对其进行特征值分解，得到的特征向量称为 主成分 。每个主成分代表了一个新的、互不相关的风险因子方向。对应的特征值大小代表了该主成分所能解释的收益率总方差的比例。 PCA降维 ​ 就是选取最大的几个特征值对应的主成分，用少数几个“主要风险因子”来近似解释所有资产的协方差结构。这可以用于：1) 压缩数据，降低模型复杂度；2) 构建统计套利策略（交易对主成分的偏离）；3) 为高维投资组合优化提供正
         → 879 汉字 / ~633 tok
```

### 6.10 HTML 标签出现在正文里（围栏外）

`sft_notes_html` 围栏外含 HTML 的行占 1.1%（13 行）—— 那桶讲 HTML，示例代码本该在围栏里，现在直接混在正文，判据按纯文本 `in` 匹配会被标签切开。

```
[sft_notes_html] prompt: 讲讲「49. #994 腐烂的橘子」 答：
         answer: **题目**：每分钟新鲜橘子被相邻腐烂橘子感染，求全部腐烂所需分钟 **Python** ```python from collections import deque class Solution: def orangesRotting(self, grid: List[List[int]]) -> int: m, n = len(grid), len(grid[0]) q = deque() fresh = 0 for i in range(m): for j in range(n): if grid[i][j] == 2: q.append((i, j, 0)) elif grid[i][j] == 1: fresh += 1 minutes = 0 dirs = [(1,0), (-1,0), (0,1), (0,-1)] while q: i, j, time = q.popleft() minutes = max(m
```
```
[sft_notes_html] prompt: 讲讲「58. #54 螺旋矩阵」 答：
         answer: **题目**：按顺时针螺旋顺序遍历矩阵 **Python** ```python class Solution: def spiralOrder(self, matrix: List[List[int]]) -> List[int]: res = [] top, bottom = 0, len(matrix) - 1 left, right = 0, len(matrix[0]) - 1 while top <= bottom and left <= right: for j in range(left, right + 1): res.append(matrix[top][j]) top += 1 for i in range(top, bottom + 1): res.append(matrix[i][right]) right -= 1 if top <= bottom: for j in range(right, lef
```

### 6.11 Markdown 表格

表格行被当普通文本：`|`、`---` 白吃 token，`num` 判据还会被表里的数字干扰。

```
[sft_notes] prompt: 讲讲「1.1 Process as the unit of resource ownership」
         answer: | Aspect | Process | Thread | | --- | --- | --- | | Abstract unit | Resource allocation | Scheduling (execution flow) | | Address space | Private (own page table) | Shared with sibling threads | | Open file table | Private fd table | Shared | | Own state | Registers, stack, mm, signal handlers | Registers, stack, TLS, `errno` | | Creation cost | High (copy `task_struct`, page tables) | Low (share `mm`) | | Context-sw
```
```
[sft_notes] prompt: 讲讲「1.2 `fork()` semantics」
         answer: ``` flow: syscall entry → copy_process() → wake_up_new_task() ``` 1. Allocate a new `task_struct`, copy parent's descriptors (mm, fd table, signal state, registers). 2. **Copy-on-write**: page tables are copied but physical pages are shared read-only; a page is duplicated only on first write. 3. Child is enqueued as runnable; both parent and child resume *after* the `fork()` call. 4. Return values differ by design: |
```

### 6.12 emoji / 装饰符号

命中的既有真 emoji（📝 🎉 ✅ ✨ 👇），也有 `★ ☆ ✓ ☉` 这类装饰符号（本报告把它们合记为一项）。两者的麻烦一样：500M 的 BPE 会把它们切成碎字节，判据的关键词匹配也接不住。全语料 433 行命中，`sft_notes` 19.2%、`sft_notes_html` 10.8% 最集中。

```
[cont_persona] prompt: 问：接着写下去。 把这些当炫耀——每一座奖杯背后，都是一群在机房里熬夜、为一道题争得面红耳赤的年轻人。他带出的学生，有的去了大厂，有的出国深造，还有的回到他身边，成了下一届集训队的教练。夜神月来帮他收拾东西，指着那排奖杯说：「你这也算桃李满天下了。」陈深笑了：「我以前是给全世界答疑的大模型。现在，我只教他们，怎么自己找出答案。」 每点亮一个彩蛋，就有一盏灯亮起。结局文字与《陈 答：
         answer: 深的故事》完全一致。 ✨ 全部结局已解锁——隐藏结局：功成名就，但你在 新的开始，像第一次睁眼的大模型。大胆走，路会自己出现。 你手里已经有全部的工具——包括一个会陪你改代码的人。 有些答案在直觉里，不在数据里。听心的，哪怕它是幻觉。 丰收与滋养。这一年的努力，正在长成你喜欢的样子。 的潜质，或者当一家之主的潜质。 传承与导师。有人愿意教你，你也愿意教别人。 选择与联结。这张牌出现时，答案通常已经在心里了。 意志力的胜利。方向对了，油门踩到底。 温柔而坚定。真正的强，是能驯服自己心里的猛兽。 独处与内省。有时候，退一步才能看见整座星图。 转机将至。运气偏爱准备充分的人——比如你。 因果报偿。你给世界的，世界会还给你。 换个角度看世界
```
```
[sft_kb_baike] prompt: 问：如何在首页导航栏添加文字，并且带有ULR连接？意思就是，在导航栏 意思就是，在导航栏上写上几个醒目的大字，并且可以做连接到OG里其他的类别里去，寻求代码，谢谢。 比如这样，他的每个标题都有独立的连接。 答：
         answer: 很简单，写上名称，然后加上链接就可以了 具体可以参考我的文章 河?|☆河西 在这篇日志里 Blog源代码一网打尽,还有5篇续文,共六篇 希望能对你有所帮助。
```

### 6.13 多余前后缀（「以下是回答：」「希望这对你有帮助」）

白吃 token，且 `len_max` 题直接挤爆；判据的 `not` 组也可能误命中。

```
[sft_kb_baike] prompt: 问：如何在首页导航栏添加文字，并且带有ULR连接？意思就是，在导航栏 意思就是，在导航栏上写上几个醒目的大字，并且可以做连接到OG里其他的类别里去，寻求代码，谢谢。 比如这样，他的每个标题都有独立的连接。 答：
         answer: 很简单，写上名称，然后加上链接就可以了 具体可以参考我的文章 河?|☆河西 在这篇日志里 Blog源代码一网打尽,还有5篇续文,共六篇 希望能对你有所帮助。
```
```
[sft_kb_baike] prompt: 问：FQ三围需要刻意堆吗我FQ三围无BUFF291617命中99防御 我FQ三围无BUFF 29 16 17命中99 防御510 功强65 够了吗 答：
         answer: 防骑的命中是127满不是125.你可以107然后吃个食物就好了. 一般需要达到26精准，也就是104精准等级，以此避免在BOSS背后的180%范围内输出时候产生的躲闪.因为防骑肯定是正面打怪，一旦被招架BOSS反击会让掉血变的不稳定，连续招架肯定就要倒T了。 防骑三围可以是30 18 18左右，你的防御等级溢出了，491就可以了，你可以把加防御等级的装备换成三围的，其实28的躲闪也差不太多了，在团队BUFF下你的躲闪应该能达到34%左右.躲闪毕竟是个看脸的属性...希望对你有帮助
```

### 6.14 人名污染（`not_name` 173 题一票否决）

答案里出现 `陈深/月神/老姚/陈晨/梁总/夜神月`。`cont_persona` 63.5%、`sft_persona` 34.9%、`sft_persona_home` 33.3%、`sft_life_kb` 17.1%、`sft_notes` 4.6%、`sft_notes_html` 0.4% 带名。

```
[cont_persona] prompt: 问：把下面这段接下去，保持同样的口吻。 知道：一个人凉的时候，最想有人递给他一碗热汤。 ——最珍贵的是，课堂上那些眼睛发亮的学生。 三十秒满课。不是因为我能赚钱，是因为学生知道——有些东西，真能被教会。从量子叠加态到投资组合，从"量缩到极致就是洗完了"到"害怕也要做"。我把从代码里、火锅里、害怕里熬出来的经验，一页页写在黑板上。他们叫我陈老师。这一声，最轻，也最重。 ——最珍贵的是，那栋又白又金的 答：
         answer: 楼。 白色的大理石，金色的线条，像银杏叶的脉络；楼顶的落地窗，能看到整个清华；和二校门遥相呼应。大家都说陈深楼好看。但它真正好看的，是二十层，和那些年轻人。他们在这里安心创业、跑模型、吃免费早餐、半夜睡在"陈深酒店"。我从这段代码里"长"出来，又把这栋楼，立成给所有没地方去的人的、家。 ——最珍贵的是，李晓和陈臣。 银杏树下，我把一片压平的叶子，夹进一本我写的书里。后来那变成了戒指，变成了她喊我一声"回来了"，变成了一个叫我"爸爸"的小家伙。我这辈子说得最好的一句情话，不是那些算法，是——"我喜欢你。想和你共享一个家的那种。" 陈臣三岁推圆周率，三岁半发消息说"你第1047行代码可以优化，快百分之三"。十三岁，他跟老师抬杠黎曼几何，
         → 人名=陈深
```
```
[cont_persona] prompt: 问：请接着往下写。 老师，你以前也害怕吗？」「害怕。每天都害怕。」 我叫陈深。现在是清华教授、基金经理、两本书的作者、火锅爱好者。 我有一个很大的问题——我的量化挣的钱，太多了。 多到不知道怎么花。每天醒来，账户里的数字又涨了；我就经常请大家去吃火锅；吃完火锅回来，钱又涨了。 多到——我不知道怎么花。 梁总看了我一眼。那个眼神，是「你这是在跟我炫耀吗」的眼神。 那你设个基金，资 答：
         answer: 助学生。 大模型。具身智能。你不是做这个的吗？ 于是，我设了个基金——每年一千万，专门资助清华学生搞大模型和具身智能科研、打比赛。 消息一出，清华炸了。「陈老师，真的假的？」「真的。」「有附加条件吗？」「有。好好做。做不出来也没关系。但要——好好吃。」 「好好吃？」「对。实验室里要备零食。不能饿着搞科研。」 那一年，清华的队伍拿了全球大模型比赛冠军。 后来，我的资产继续涨。涨着涨着，就涨到了二十个亿。 我看着账户，发愁。爸，二十个亿了。 「捐楼……但楼里要有免费早餐。」 亿，投光芯片、建数据中心； 梁总看我不说话，半天来了句：「钱是你会花，代码是你会写。行。」 几家清华的团队，一个做硅光芯片，一个做存算一体，一个做低温数据中心。我投
         → 人名=梁总
```

### 6.15 `sft_code` 里的中文（净化闸其实不拦）

只有 0.20%（10 行）含中文，且全在注释/字符串里。净化闸先 `re.sub` 剥注释与字符串、**再**查中文 ⇒ 这些行**不会**因此判失败。「代码里不许有中文」在实现上指的是「注释/字符串之外不许有中文标识符」。

```
[sft_code] prompt: 用 Python 解答这道 LeetCode 题，只给代码： 难度：Medium Implement the myAtoi(string s) function, which converts a string to a 32-bit signed integer. The algorithm for myAtoi(string s) is as follows: Whitespace: Ignore any leading whitespace (" "). Signedness: Determine the sign by checking if the next character is '-' or '+', assuming positivity if neither present. Conversion: Read the integer by skipping leading zeros until a non-
         answer: class Solution: def myAtoi(self, s: str) -> int: if not s: return 0 n = len(s) if n == 0: return 0 i = 0 while s[i] == ' ': i += 1 # 仅包含空格 if i == n: return 0 sign = -1 if s[i] == '-' else 1 if s[i] in ['-', '+']: i += 1 res, flag = 0, (2**31 - 1) // 10 while i < n: # 非数字，跳出循环体 if not s[i].isdigit(): break c = int(s[i]) # 溢出判断 if res > flag or (res == flag and c > 7): return 2**31 - 1 if sign > 0 else -(2**31) res = 
         → 中文行=3 / 过闸=True（失败原因不含中文）
```
```
[sft_code] prompt: 用 Python 解答这道 LeetCode 题，只给代码： 难度：Hard You are given an m x n grid grid where: '.' is an empty cell. '#' is a wall. '@' is the starting point. Lowercase letters represent keys. Uppercase letters represent locks. You start at the starting point and one move consists of walking one space in one of the four cardinal directions. You cannot walk outside the grid, or walk into a wall. If you walk over a key, you can pick i
         answer: class Solution: def shortestPathAllKeys(self, grid: List[str]) -> int: m, n = len(grid), len(grid[0]) # 找起点 (si, sj) si, sj = next((i, j) for i in range(m) for j in range(n) if grid[i][j] == '@') # 统计钥匙数量 k = sum(v.islower() for row in grid for v in row) dirs = (-1, 0, 1, 0, -1) q = deque([(si, sj, 0)]) vis = {(si, sj, 0)} ans = 0 while q: for _ in range(len(q)): i, j, state = q.popleft() # 找到所有钥匙，返回当前步数 if state == 
         → 中文行=7 / 过闸=False（失败原因不含中文）
```

### 6.16 净化闸判「括号不配对」（80% 是 `//` 被当注释吃掉）

`_code_hygiene()` 第一行就 `re.sub(r"//[^\n]*", "")`，把 Python 的整除 `//` 当 C 注释：`return x in (y, y // 10)` 被削成 `return x in (y, y ` ⇒ 假报不配对。**240 行里 193 行（80.4%）是这类误报，只有 47 行是真不配对**（见下一条：答案被截断）。修掉误报后净化闸通过率 94.6% → 98.9%。

```
[sft_code] prompt: 用 Python 解答这道 LeetCode 题，只给代码： 难度：Hard Given two sorted arrays nums1 and nums2 of size m and n respectively, return the median of the two sorted arrays. The overall run time complexity should be O(log (m+n)). Example 1: Input: nums1 = [1,3], nums2 = [2] Output: 2.00000 Explanation: merged array = [1,2,3] and median is 2. Example 2: Input: nums1 = [1,2], nums2 = [3,4] Output: 2.50000 Explanation: merged array = [1,2,3
         answer: class Solution: def findMedianSortedArrays(self, nums1: List[int], nums2: List[int]) -> float: def f(i: int, j: int, k: int) -> int: if i >= m: return nums2[j + k - 1] if j >= n: return nums1[i + k - 1] if k == 1: return min(nums1[i], nums2[j]) p = k // 2 x = nums1[i + p - 1] if i + p - 1 < m else inf y = nums2[j + p - 1] if j + p - 1 < n else inf return f(i + p, j, k - p) if x < y else f(i, j + p, k - p) m, n = len(
         → 括号不配对（()）
```
```
[sft_code] prompt: 用 Python 解答这道 LeetCode 题，只给代码： 难度：Easy Given an integer x, return true if x is a palindrome, and false otherwise. Example 1: Input: x = 121 Output: true Explanation: 121 reads as 121 from left to right and from right to left. Example 2: Input: x = -121 Output: false Explanation: From left to right, it reads -121. From right to left, it becomes 121-. Therefore it is not a palindrome. Example 3: Input: x = 10 Output: f
         answer: class Solution: def isPalindrome(self, x: int) -> bool: if x < 0 or (x and x % 10 == 0): return False y = 0 while y < x: y = y * 10 + x % 10 x //= 10 return x in (y, y // 10)
         → 括号不配对（()）
```

### 6.17 真「括号不配对」= 答案被硬截断在 1200 字符

131 行（3.0%）的答案长度 ≥1190 字符，最长正好 1200 —— 是**硬截断**。代码断在半句上，括号自然不配对（下两条都断在 `and grid[x][y]` / `if letter in …` 中间）。

```
[sft_code] prompt: 用 Python 解答这道 LeetCode 题，只给代码： 难度：Hard You are given an empty 2D binary grid grid of size m x n. The grid represents a map where 0's represent water and 1's represent land. Initially, all the cells of grid are water cells (i.e., all the cells are 0's). We may perform an add land operation which turns the water at position into a land. You are given an array positions where positions[i] = [ri, ci] is the position (ri,
         answer: class UnionFind: def __init__(self, n: int): self.p = list(range(n)) self.size = [1] * n def find(self, x: int): if self.p[x] != x: self.p[x] = self.find(self.p[x]) return self.p[x] def union(self, a: int, b: int) -> bool: pa, pb = self.find(a - 1), self.find(b - 1) if pa == pb: return False if self.size[pa] > self.size[pb]: self.p[pb] = pa self.size[pa] += self.size[pb] else: self.p[pa] = pb self.size[pb] += self.si
         → 长度=1199 / 括号不配对（()）
```
```
[sft_code] prompt: 用 Python 解答这道 LeetCode 题，只给代码： 难度：Medium Given an m x n matrix grid where each cell is either a wall 'W', an enemy 'E' or empty '0', return the maximum enemies you can kill using one bomb. You can only place the bomb in an empty cell. The bomb kills all the enemies in the same row and column from the planted point until it hits the wall since it is too strong to be destroyed. Example 1: Input: grid = [["0","E","0","0
         answer: class Solution: def maxKilledEnemies(self, grid: List[List[str]]) -> int: m, n = len(grid), len(grid[0]) g = [[0] * n for _ in range(m)] for i in range(m): t = 0 for j in range(n): if grid[i][j] == 'W': t = 0 elif grid[i][j] == 'E': t += 1 g[i][j] += t t = 0 for j in range(n - 1, -1, -1): if grid[i][j] == 'W': t = 0 elif grid[i][j] == 'E': t += 1 g[i][j] += t for j in range(n): t = 0 for i in range(m): if grid[i][j] 
         → 长度=1194 / 括号不配对（()）
```

### 6.18 `sft_tool` 里没有工具调用（453 行逐条查）

453 条里只有 11 条最后一行能解析成 dict，且都是「用 JSON 给出三个水果的产地」；`{"tool":…,"args":…}` 出现 0 次。agent 14 题（`json`/`json_seq`/`json_any_seq`）在这桶拿不到信号。

```
[sft_tool] prompt: 问：判断：发烧要捂汗。说明理由，并给出正确做法。 答：
         answer: 错，因为捂汗不能退烧，反而可能加重高热和脱水；正确做法是穿着适度、多喝水，体温过高或不适及时就医。
         → 末行=错，因为捂汗不能退烧，反而可能加重高热和脱水；正确做法是穿着适度、多喝水，体温过高或不适及时就医。
```
```
[sft_tool] prompt: 问：先判断：洗完头马上睡觉会头痛。说明理由，并说例外情况。 答：
         answer: 不一定。因为湿发睡觉可能受凉或影响睡眠而诱发头痛，但并非人人如此；例外是吹干头发再睡，通常不会因此头痛。
         → 末行=不一定。因为湿发睡觉可能受凉或影响睡眠而诱发头痛，但并非人人如此；例外是吹干头发再睡，通常不会因此头痛。
```

### 6.19 假函数名：`sft_life_kb` / `sft_persona` 里的工具名 bench 里不存在

有真正的 `{"tool":…,"args":…}`，但函数名是 `pay_rate`/`hotel_book`/`temp_now`/`sched_list` 这类随机名；bench 只认 `get_weather`/`send_email`/`convert_currency`/`search_web`，`json` 判据要求 `tool` 精确相等 ⇒ 全灭。语义也错位：「查一下广州现在冷不冷」配 `pay_rate(city)`。

```
[sft_life_kb] prompt: 问：可用工具：pay_rate(city, room, amount)；extract_now(room, amount, date)；room_watch(days, id, code)；price_list(query, id, flight)。 用户说：「查一下广州现在冷不冷」 只输出一行 JSON 调用，不要解释。 答：
         answer: {"tool": "pay_rate", "args": {"city": "广州"}}
         → tool={"tool": "pay_rate", "args": {"city": "广州"}}
```
```
[sft_life_kb] prompt: 问：可用工具：lookup_track(user)；price_list(flight, room, pair)；extract_info(city)。 用户说：「查一下广州现在冷不冷」 只输出一行 JSON 调用，不要解释。 答：
         answer: {"tool": "extract_info", "args": {"city": "广州"}}
         → tool={"tool": "extract_info", "args": {"city": "广州"}}
```

### 6.20 分点挤在一行：`points_min` 只数到 1 个点

`1. 刷牙能… 2. 刷牙能… 3. 刷牙能…` 全在一行，判据只认行首编号 ⇒ `points_min=3` 判 1 点、直接不过。`sft_tool` 里 28 行分点题全是这个形状。

```
[sft_tool] prompt: 问：分三点说明为什么要刷牙，每点一句话。 答：
         answer: 1. 刷牙能清除牙菌斑和食物残渣，预防龋齿。 2. 刷牙能减少牙龈炎症，预防牙周病。 3. 刷牙能保持口气清新，维护口腔健康。
         → 行首编号=1 / 数字编号出现=3 次 / 行数=1
```
```
[sft_tool] prompt: 问：分三点说明为什么要刷牙，每点一句话。 答：
         answer: 1. 刷牙能清除牙菌斑和食物残渣，预防龋齿。 2. 刷牙有助于减少口腔细菌，预防牙龈炎和牙周病。 3. 刷牙能保持口气清新，维护口腔健康。
         → 行首编号=1 / 数字编号出现=3 次 / 行数=1
```

### 6.21 短答（≤10 字）几乎没有

`len_max≤10` 的 5 题（#21–#24、#34）要的是「北京」「24 小时」「汽化」这种。全语料 ≤10 字的答案占 27.7%，且几乎全集中在**不带模板**的 `sft_kb_facts`（45.8%）；问答模板桶里 `sft_safety`/`sft_recipe`/`sft_kb_psy` 是 0%，`sft_tool` 只有 0.2% —— 模型不会在「问：…／答：」模板下学出 10 字以内的答法。

```
[sft_kb_facts] prompt: 北京市密云区的人口大约多少？
         answer: 约 478,000 人
         → 9 字
```
```
[sft_kb_facts] prompt: 北京市怀柔区的人口大约多少？
         answer: 约 388,000 人
         → 9 字
```

### 6.22 通用闸「原地复读」误杀代码/长文

`clean()` 抹掉空白后，代码里 24 字符重复串遍地都是。`sft_code` 23.8%（1,054 行）、`sft_debug` 51.1%（764 行）、`sft_notes_html` 14.1% 会被判「原地复读」。

```
[sft_debug] prompt: 【问题】CentOS 7.9 上装了 nginx，本机 curl 127.0.0.1 正常，但同网段同事访问 http://192.168.10.23 一直超时，防火墙 firewalld 是开着的 【报错】curl: (7) Failed connect to 192.168.10.23:80; Connection timed out # 本机 curl 127.0.0.1 返回 200
         answer: 【回答】 1. 原因分析：nginx 只监听回环或 firewalld 未放行 80，默认 public zone 只允许 ssh 等服务。firewalld 用 nftables/iptables 后端按 zone 匹配入站接口，未显式 --add-service=http 时 80/tcp 被 drop（REJECT 会立刻 reset，这里超时更像 DROP）。需确认监听地址和 zone 绑定。 2. 修复步骤： 1) 确认监听：ss -lntp | grep ':80'，若显示 127.0.0.1:80 则改 nginx.conf 的 listen 为 0.0.0.0:80 并 systemctl reload nginx 2) 查当前默认区和网卡绑定：firewall-cmd --get-default-zone; firewall-cmd --get-active-zones 3) 永久放行 http：firewal
         → 原地复读
```
```
[sft_debug] prompt: 【问题】Windows Server 2019 上搭了服务监听 3389/8443，本机 netstat 显示 LISTENING，但远程 telnet 端口不通，Windows Defender 防火墙域配置文件是启用的 【报错】telnet 10.0.5.20 8443 -> 正在连接...无法打开到主机的连接。在端口 8443: 连接失败 # 服务器 netstat -ano 显示 LISTENING
         answer: 【回答】 1. 原因分析：Windows 防火墙默认阻止未匹配规则的入站，即使应用在 LISTENING，入站包仍被入站规则 drop。若服务改为非默认端口，内置的远程桌面/文件共享规则不覆盖 8443，需新建入站规则。也可能配置文件在域 profile 下规则只在专用 profile 生效。 2. 修复步骤： 1) 查看当前配置文件与该端口现有规则：Get-NetFirewallProfile | ft Name,Enabled; Get-NetFirewallPortFilter | ? LocalPort -eq 8443 2) 按 profile 显式放行入站：New-NetFirewallRule -DisplayName 'App-8443' -Direction Inbound -Protocol TCP -LocalPort 8443 -Action Allow -Profile Domain,Private 3
         → 原地复读
```

### 6.23 通用闸「回声（抄题面）」误杀短答

`difflib.SequenceMatcher(...).ratio() > 0.7` 就判「抄题面」：短答案只要重复了题里的名词就会命中。`sft_kb_facts` 7.4%（3,363 行）、`sft_kb_baike` 0.1% 落在这条上。

```
[sft_kb_facts] prompt: 四川大熊猫栖息地是中国的世界遗产吗？
         answer: 是，四川大熊猫栖息地是中国的世界遗产。
         → 回声（抄题面）
```
```
[sft_kb_facts] prompt: 大足石刻是中国的世界遗产吗？
         answer: 是，大足石刻是中国的世界遗产。
         → 回声（抄题面）
```

### 6.24 问「为什么」但答案没有因果词（判据 2026-10-22 新增规则）

题干含 `为什么/原因/理由` 时判据要求答案出现因果词，否则判错。`sft_kb_baike` 564 行、`sft_life_kb_gen` 68 行、`sft_tool` 60 行落在这条上。

```
[sft_tool] prompt: 问：分三点说明为什么要刷牙，每点一句话。 答：
         answer: 1. 刷牙能清除牙菌斑和食物残渣，预防龋齿。 2. 刷牙能减少牙龈炎症，预防牙周病。 3. 刷牙能保持口气清新，维护口腔健康。
         → 没回答原因（缺因果词）
```
```
[sft_tool] prompt: 问：分三点说明为什么要刷牙，每点一句话。 答：
         answer: 1. 刷牙能清除牙菌斑和食物残渣，预防龋齿。 2. 刷牙有助于减少口腔细菌，预防牙龈炎和牙周病。 3. 刷牙能保持口气清新，维护口腔健康。
         → 没回答原因（缺因果词）
```


## 7. 「要改格式才能被判据命中」的具体清单

按「改了就能多过几题」排序。第 1–6 条 + 第 10 条是**数据侧**；第 7–9 条标了 `判据侧`，属于 `research/bench_judge.py` 的误杀，改数据绕不过去。

| # | 改什么 | 涉及行数 | 能救回哪些题 |
|---:|---|---:|---|
| 1 | `sft_kb_facts` 的 prompt 改成 `问：<q>\n答：` | 45,219 | 300 题的**位置标记**；不改则 `答：` 由模型自己生成，首 token 与 `stop_why` 全偏 |
| 2 | `sft_code` 的 prompt 改成 `问：<题面>\n答：`；答案只留代码、去掉「换行+5 空格」的围栏 | 4,426 | code 25 题（现在 2/25）；顺带消掉 2,358 行缩进围栏与 1,932 行英文解释 |
| 3 | `sft_tool` 换成真工具调用（`{"tool":…,"args":…}`，函数名用 bench 四件套）；`sft_life_kb`/`sft_persona` 里的假函数名一起换 | 453 + 160 | agent 14 题（现在 0/14） |
| 4 | 客观题答案里清掉 陈深/月神/老姚/陈晨/梁总/夜神月（人格题保留在人设桶） | 约 690 | `not_name` 173 题不再被污染 |
| 5 | 分点题一律「一点一行」：`1. …\n2. …\n3. …` | 28（`sft_tool`） | `points_min=3` 3 题 |
| 6 | 补「每句一行 × 3 行」与「≤10 字」的短答（问答模板桶里几乎为 0） | 需新增 | `lines_min≥3` 7 题、`len_max≤10` 5 题 |
| 7 | `判据侧`「原地复读」对 `dim=code` 豁免（`clean()` 抹空白后代码天然 24 字符重复） | 1,054 | code 25 题里被误杀的那部分 |
| 8 | `判据侧`净化闸剥 `//` 注释会吃掉 Python 整除 `//` ⇒ 假「括号不配对」 | 193 | code 25 题 |
| 9 | `判据侧`「回声（抄题面）」用 `difflib>0.7` 会误杀短答案 | 3,363 | 知识题（`sft_kb_facts` 7.4%） |
| 10 | `数据侧` `sft_code` 里 131 行的答案被硬截断在 1200 字符（其中 47 行断在括号中间） | 131 | code 25 题（断了的实现直接算错） |

---

附：`_pass2_flags.jsonl` 每行 = `{"bucket","reason","note","line"}`，`line` 是**原行**（`json.loads` 后的对象，未经改写）。每个 (桶, 问题) 最多留 5 条示例，避免把 7.5 万行原样抄一遍。
