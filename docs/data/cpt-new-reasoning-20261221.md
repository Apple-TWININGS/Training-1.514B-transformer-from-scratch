# cpt_new/reasoning：OpenMathReasoning CoT 新料（2026-12-21）

> 执行人：audit-knowledge；机器：002。**只读源 + 新目录输出**：下载的新料放在 `/root/autodl-tmp/_new_reasoning/raw/`，清洗产物写 `/root/autodl-tmp/corpus-knowledge-cpt/cpt_new/reasoning/`；没有修改 V17 / cpt_extra / fixed2 / fixed6 / 旧料目录，没有训练，没有 commit。
> 用户新指示：只加新料；`ultrafine_clean` / `ladder_10b` 都不做。本报告只覆盖新推理/数学源；ultrafine/ladder 的停止与排除另见 `docs/data/cpt-new-ultrafine-20261221.md`（不产任何 bin）。

---

## 0. 结论

**来源：`nvidia/OpenMathReasoning` 的 `cot` split 前 6 个 parquet 分片（`cot-00000-of-00144` … `cot-00005-of-00144`）**，CC-BY-4.0，英文数学长链 CoT。另下载 00006–00008 作为备选，但**未纳入**本批（只统计/输出 00000–00005）。

| 项 | 数值 |
|---|---:|
| 下载/使用的 parquet | 6 个，约 **1.328 GB**（hf-mirror） |
| 原始行数（问题-解答行） | **133,380**（6 × 22,230） |
| 原始问题 unique（problem 文本 hash） | **99,040** |
| 原始 token（估算） | **≈1.03–1.05B**（见 §2；未逐行 tokenize 全部原表） |
| 过滤后有效候选（去旧料前） | 82,263 行 / 877,710,817 正文 token |
| 按 problem 去重（每题保留最长有效解） | 丢弃 19,439 行；保留 **62,824 篇 unique problems** |
| 与旧 `new_foreign_math` problem-hash 重叠剔除 | **51,030 行**（原始 6 片中含 36,172 个 old problems / 51,049 行） |
| 与 V17 / cpt_extra 全文 hash 重叠 | **0 篇**（V17 全量索引 3,345,491 篇 / 2,695,545,085 正文 token） |
| **最终输出** | **62,824 篇 / 698,766,337 正文 token / 698,829,161 token（含 EOS）** |
| 分片 | 8 片 `clean__part-000..007.bin`，每片约 87.35M token（含 EOS） |
| 输出格式 | 英文 `Problem: <题干>\n\nSolution: <DeepSeek-R1/QwQ-32B CoT>`；`<think>` wrapper 已去除；LaTeX 保留；最终 `\boxed{}` 保留为完整解答一部分；无 chat/special token |

**目标达成：0.699B clean token，落在 0.5–1.0B 目标内**；占用户 2.5B 新料预算的约 **28.0%**（不是全部 2.5B，需其他新源补足）。

---

## 1. 源与审计方法

### 1.1 为什么选 OpenMathReasoning cot、而非 OpenR1-Math

- 在 hf-mirror 检查了两个仓库：
  - `nvidia/OpenMathReasoning`：`cot` split 3,201,061 行、解压文本约 71.6GB、144 个 parquet（每个 ~220MB）；字段含 `problem`、`generated_solution`、`problem_type`、`generation_model`、`problem_source`、`expected_answer` 等。前 6 片已足够产出 ~0.7B clean token。
  - `open-r1/OpenR1-Math-220k`：`all` 10 片 ×~214MB（225,129 行，download 4.22GB）；`default` 94k 行，`extended` 131k 行；有 `problem/solution/answer/generations/messages` 等。
- 本轮选 **OpenMathReasoning cot 前 6 片**（下载快、单行长 CoT 足够、目标 0.5–1.0B 直接满足）；OpenR1-Math 作为备选，本次未下载/未使用。
- 原始文件：`/root/autodl-tmp/_new_reasoning/raw/cot-00000.parquet` … `cot-00005.parquet`（另有 00006–00008 下载备选，未入统计）。
- 版本/来源线索：HF `nvidia/OpenMathReasoning`，README 说明 CoT 由 DeepSeek-R1 与 QwQ-32B 生成，问题来自 AoPS 论坛（并含少量 MATH_training_set）。

### 1.2 审计样本

- **源级 300 全文 + 300 片段**：
  - 300 行跨 6 片均匀抽（每片 50 行；固定种子 2026122166）；每行渲染成清洗后格式、tokenizer65k 编码后统计；从同一篇的 token 序列随机取 ~1024-token 片段（300 片段）。
  - 另对 shard 0 抽 300 行做原始字段审计（含 `<think>` wrapper、字段分布、原始 token 长度；固定种子 2026122130；`inspect_cot0.log`）。
- 结果（详细 JSON：`.cache/cpt-new-reasoning/audit_sample.json`；原文样本 `audit_docs.jsonl`、`audit_frags.jsonl`）：

| 审计指标 | 300 全文（跨 6 片，去 think 后） | 300 随机片段（~1024 token） |
|---|---:|---:|
| token 均值 / 中位 / min / max | **7,854.2 / 7,277.5 / 583 / 20,416** | 1,017.8 / 1,024 / 583 / 1,024 |
| CJK/字母比值均值 | 0.0（`cjk_ratio>0.1`：0/300） | 0.0 |
| U+FFFD / PUA / 控制符 | **0 / 0 / 0** | FFFD 8/300（**片段从任意 token 边界 decode 的边界替换符**；同篇全文 FFFD=0） |
| `<think>`/`</think>`、chat/special token | 0 / 0（已全部剥离 wrapper） | 0 / 0 |
| URL / HTML / code fence | 0 / 1 / 0 | 0 / 0 / 0 |
| `\boxed` 计数（篇均） | 2.95（`boxed==0` 仅 1/300） | — |
| token-20gram 重复率 `rep20` 最大 | **0.0514**（>0.3：0；>0.1：0） | 最大 0.119（>0.1：1/300） |

- shard 0 原始字段抽样（300 行）：`problem_type` = has_answer_extracted 13,203 / no_answer_extracted 5,735 / converted_proof 3,292（全 22,230 行分布）；`generation_model` = DeepSeek-R1 19,176 / QwQ-32B 3,054；`used_in_kaggle` True 15,075 / False 7,155（跨 6 片原始 True 90,458/133,380=67.8%）；原始 `<think>` 标签 2 个/行（全部 133,380 行均有）。原始 shard0 300 行 token 均值 7,748.8 / 中位 6,847 / min 918 / max 19,055；`expected_answer` 为空仅 1/300，FFFD/PUA/ctrl 0，chat token 0，URL 1/300，HTML 0，1 篇 `rep20>0.3`（0.349，属于可过滤的重复解）。
- 结论：该源总体**干净、英文、长 CoT、数学密度高**；主要问题不是乱码/SEO，而是：① 与旧 `new_foreign_math`（同一上游 OpenMathReasoning，已入旧训练）**problem 重叠很大**；② 同一 problem 有多条不同解（需 problem 级去重）；③ `<think>` wrapper 需去除；④ 极少量 HTML/special token/重复/短例需过滤。

---

## 2. 去重与清洗规则（实际执行脚本 `remote_reasoning_clean.py`）

### 2.1 旧料重叠（先剔除）

- 旧 `fixed2/new_foreign_math`（5 片，162,798 篇 / 492,211,157 含 EOS；旧格式 `问题：\n…\n\n解答：\n…`）解析出 **68,489 个 unique problems**（162,798 篇；平均 2.38 解/题），保存为 `old_new_foreign_problem_hashes.txt`（problem 文本空白归一后的 blake2b-128）。
- OpenMathReasoning 6 片原始 133,380 行 → **99,040 unique problems**；其中 **36,172 个 problems（51,049 行）在旧 new_foreign_math problem 集合中**（旧池约 52.8% 的 problems 出现在这 6 片；旧池子本身是从同一 OpenMathReasoning 的 3.2M rows/306k problems 中筛出的 68,489 problems）。
- 清洗中按 **problem 文本 hash 命中旧集合即整行丢**：`old_new_foreign_problem` **51,030 行**（另有 19 行先因 html/special/garbage 等被丢）。因此最终输出 **62,824 个 problems 全部不在旧 new_foreign_math 的 68,489 problems 中**（按归一化 problem 文本比对）。
- 说明：旧 `new_foreign_math` 已用于 v8i 主训/code18d/fixed6（见 `docs/data/cpt-unseen-old-audit-20261221.md`），V17 math 也包含其中 38,323 篇（115.5M clean token）；旧料问题必须剔除，不能当新料重复。

### 2.2 过滤规则（按行，先于输出）

| 规则 | 动作 | 丢弃/命中（6 片全量） |
|---|---|---:|
| `problem` 或 `generated_solution` 为空 | 整行丢 | 0 |
| `<think>`/`</think>` wrapper | 去掉标签（保留 CoT 正文）；所有 133,380 行均有 | keep trim 82,263 篇 |
| `<\|…\|>` / `<｜…｜>` / 其他 `<think>` 残留 | 整行丢 `special_token` | 32 |
| 内部 U+FFFD、PUA、控制字符（非 `\n\t\r`） | 整行丢 `garbage` | 15 |
| HTML 标签 ≥3 个 | 整行丢 `html` | 37 |
| CJK>30 或 CJK/字母 >0.10 | 整行丢 `non_english_cjk` | 3 |
| problem 文本哈希命中旧 `new_foreign_math` | 整行丢 `old_new_foreign_problem` | **51,030** |
| `<200` token（clean target） | 整行丢 `short_after_clean` | 0（源短篇最少 583 token；实际由后续 problem 去重/旧料去重为主） |
| token-20gram `rep20>0.35`（stride 8 计算） | 整行丢 `repetitive_rep20>0.35` | 0（原始样本 max 0.349；源整体重复极低） |

### 2.3 构造 target（英文数学题解格式）

```
Problem: <problem 空白归一为单行>
\n\n
Solution: <generated_solution 去掉 think wrapper + 空白归一，保留完整 CoT/LaTeX/最终 \boxed{} >
```

- `generated_solution` 中的 DeepSeek-R1/QwQ-32B CoT 完整保留（不截断、不改写、不替换公式）；`expected_answer` 仅用于审计，不单独拼入；最终答案本来就在 CoT 末尾（`\boxed{}`）保留。
- 所有 82,263 篇有效候选均记录 `model`、`ptype`、`source`、`used_in_kaggle`，但**不按 used_in_kaggle 排除**（它是 NVIDIA 的 Kaggle 训练标记，不是我们的训练泄漏标记）；只记录分布。

### 2.4 全局去重（merge 阶段）

1. **exact 全文 hash**：对 82,263 篇 target token 做 blake2b-16 全文 hash；**0 篇完全重复**。
2. **同 problem 去重**：99,040 unique problems；过滤后剩 82,263 合法行 / **62,824 unique valid problems**；同 problem 多解 **丢弃 19,439 行**。规则：**每个 problem 保留 token 最长的有效解**；等长优先 DeepSeek-R1（不按模型硬性过滤；QwQ 解仍保留 11,081 篇）。
3. **V17 / cpt_extra 全量 hash 去重**：重建 V17 manifest 全部 6 个 profile 的全文 hash：`wiki` 700,641,205 body token、`mnbvc` 826,067,194、`core_code` 619,113,811、`math` 239,999,186、`en` 159,798,174、`multicode` 149,925,515；合计 **3,345,491 篇 / 2,695,545,085 正文 token**（V17 `total_train_tokens` 2,698,890,576 含 EOS，差 3,345,491 正好 EOS 数）。对这 62,824 篇做全量 hash 查询：**重叠 0 篇**（`v17_cpt_extra_overlap_drop=0`）；V17 的 math 包含本批之前的 `cpt_extra/math`（240.23M，其中 old new_foreign_math 115.5M）没有与本批新料重复（old new_foreign 问题已按 §2.1 剔除）。
4. 目标上限 `REASON_MAX_TOKENS=1,000,000,000`：本次 698,766,337 未触发 cap（`cap_drop_docs=0`）。

### 2.5 全量账目（可复算）

| 步骤 | 文档/行 | 正文 token |
|---|---:|---:|
| OpenMathReasoning cot 原始 6 片 | 133,380 行；99,040 unique problems | ≈1.03–1.05B（估算；原始 chars 2,936,902,745） |
| 基本过滤后（剔除旧 problem 51,030 / html 37 / special 32 / garbage 15 / cjk 3） | 82,263 行 | **877,710,817** |
| exact 全文重复 | −0 | — |
| 同 problem 去重（每题保留最长解） | −19,439 | — |
| **V17/cpt_extra hash 重叠** | **−0** | — |
| cap | −0 | — |
| **最终输出** | **62,824 篇** | **698,766,337 正文 / 698,829,161 含 EOS** |

**Drop Top（按原始行/最终口径）**：

| 原因 | 行数 | 占原始 133,380 行 |
|---|---:|---:|
| `old_new_foreign_problem`（旧 new_foreign_math 的 problem 重叠，必须先剔） | **51,030** | 38.26% |
| `dup_same_problem`（同 problem 去重；保留最长解） | **19,439** | 14.57% |
| `html` | 37 | 0.03% |
| `special_token` | 32 | 0.02% |
| `garbage` | 15 | 0.01% |
| `non_english_cjk` | 3 | 0.002% |
| `dup_exact` / `short_after_clean` / `repetitive_rep20>0.35` / `V17 overlap` / `cap` | **0** | 0 |

最终保留率为原始行 **47.1%**；但这是**去重后新料**的比例，主要损失来自旧料 problem 重叠（38.3%）和同题多解（14.6%），不是乱码/污染造成的。

---

## 3. 输出、EOS 校验与抽检

### 3.1 输出目录

- `002:/root/autodl-tmp/corpus-knowledge-cpt/cpt_new/reasoning/`
- `clean__part-000.bin` … `clean__part-007.bin`（8 片，uint16 LE，EOS=1；每片约 87.3M token）
- `_reasoning_stats.json`、`_reasoning_validation.json`、`_reasoning_sample20.json`、`_reasoning_run.log`

| shard | tokens（含 EOS） | docs |
|---|---:|---:|
| clean__part-000.bin | 87,346,704 | 7,815 |
| clean__part-001.bin | 87,347,025 | 7,861 |
| clean__part-002.bin | 87,350,600 | 7,798 |
| clean__part-003.bin | 87,350,070 | 7,810 |
| clean__part-004.bin | 87,350,555 | 7,878 |
| clean__part-005.bin | 87,352,636 | 7,865 |
| clean__part-006.bin | 87,346,806 | 7,877 |
| clean__part-007.bin | 87,384,765 | 7,920 |
| **合计** | **698,829,161** | **62,824** |

### 3.2 EOS/结构校验（全量，全部通过）

`VALIDATE /root/autodl-tmp/corpus-knowledge-cpt/cpt_new/reasoning shards 8 docs 62824 tokens 698829161 ALL_OK`

- 8/8 shard：文件字节数 == tokens×2；每片末尾 token 为 EOS；首 token 非 EOS；**empty_docs=0**、**无相邻 EOS**、**EOS 数 == docs == 62,824**；末篇完整无尾残。
- 输出正文 token = 698,829,161 − 62,824 = **698,766,337**。
- 8 片按 62,824 篇混合排序均匀切分；无重复 problem、无重复全文。

### 3.3 输出格式/选解分布

- 8 片全部为 `Problem: …\n\nSolution: …`；无 `<think>` wrapper、无 chat/special token、无 U+FFFD/PUA/控制符（sample20 0/20；全量 worker 过滤保证）。
- 保留解来源：`DeepSeek-R1` 51,743 篇（82.4%）、`QwQ-32B` 11,081 篇（17.6%）。
- 题型：`has_answer_extracted` 26,483；`converted_proof` 17,199；`no_answer_extracted` 19,142。
- 题目来源：`aops_c6_high_school_olympiads` 39,793；`aops_c4_high_school_math` 11,106；`aops_c7_college_math` 10,210；`aops_c5_contests_amp_programs` 1,182；`MATH_training_set` 533。

### 3.4 20 条抽检（固定种子 2026122131+77；`_reasoning_sample20.json`）

20/20：`Problem: ` 开头、含 `\n\nSolution: `、`think_tag=0`、`chat_token=0`、`ufffd=0`、`cjk_ratio_letters=0.0`；token 均值 **11,955.5** / 中位 12,402 / min 4,724 / max 18,326；`\boxed` 总计 54 处（部分解有中间多个 boxed，最终答案在完整解中）。

| #（全局 doc） | shard / doc | token | boxed | 开头摘录（~80 字符） |
|---:|---|---:|---:|---|
| 869 | 000 / 869 | 8,317 | 6 | `Problem: Find the value of \( c \) that satisfies the equation \( \int_{c}^{0} \lvert x^2-1\rvert \, dx = …` |
| 8,905 | 001 / 1,090 | 18,101 | 2 | `Problem: Let \( x_k > -3 \) for \( k=1,2,\ldots,n \). Define the function \[ f(n)=…` |
| 13,027 | 001 / 5,212 | 13,155 | 1 | `Problem: For what values of $k \in \mathbb{N}$ does there exist a real-valued continuous function…` |
| 18,484 | 002 / 2,808 | 14,952 | 2 | `Problem: Let \( a,b,c>0 \) such that \( a+b+c=1 \). Find the maximum value of \( P=…` |
| 19,135 | 002 / 3,459 | 15,700 | 1 | `Problem: Let \( S(n)=\frac12+\sum_{k=1}^{n-1}\sqrt{1-\frac{k^2}{n^2}} \). Find the smallest integer…` |
| 20,947 | 002 / 5,271 | 10,129 | 3 | `Problem: In triangle $ABC$ with orthocenter $H$, let $P,Q,R$ be the reflections of $H$…` |
| 24,136 | 003 / 662 | 6,535 | 2 | `Problem: Let $\mathcal{P}$ be the parabola in the plane determined by the equation $y=x^2.$…` |
| 27,584 | 003 / 4,110 | 8,013 | 3 | `Problem: In triangle ABC, let the internal and external bisectors of angle A meet side BC…` |
| 29,505 | 003 / 6,031 | 14,366 | 3 | `Problem: Consider an increasing sequence \((a_n)\) defined by \(a_0=a_1=47\) and the recurrence…` |
| 31,132 | 003 / 7,658 | 16,992 | 1 | `Problem: Let \( x,y,z \) be positive integers such that \( \frac{x}{y}+\frac{y}{z}+\frac{z}{x}=6 \)…` |
| 35,079 | 004 / 3,795 | 4,724 | 2 | `Problem: Let $N$ be the largest positive integer such that each pair of consecutive digits of $N$ forms…` |
| 38,390 | 004 / 7,106 | 11,649 | 3 | `Problem: Let $ABCD$ be a cyclic quadrilateral inscribed in circle $(O)$…` |
| 44,976 | 005 / 5,814 | 9,283 | 5 | `Problem: Let $\alpha$ be an algebraic number with a minimal polynomial $m(x) \in \mathbb{Q}[X]$…` |
| 47,197 | 006 / 170 | 18,326 | 0 | `Problem: How many times does $01101$ appear as a not necessarily contiguous substring of $0101…` |
| 50,081 | 006 / 3,054 | 14,313 | 2 | `Problem: Find all triples \((a,p,b)\) of positive integers such that \(p\) is prime…` |
| 50,522 | 006 / 3,495 | 17,843 | 2 | `Problem: Joe has an unbalanced 20-sided die where a side with the number $k$ on it has probability…` |
| 53,132 | 006 / 6,105 | 5,478 | 9 | `Problem: Points $M,N,K$ belong to sides $AB,BC,CA$, respectively. Given that $AM:MB=1:4$…` |
| 55,724 | 007 / 820 | 8,831 | 2 | `Problem: In triangle \( \Delta ABC \), given that \( P \) is the center of its inscribed circle…` |
| 59,137 | 007 / 4,233 | 9,199 | 3 | `Problem: Point P is given in square ABCD such that AP:BP:CP = 1:2:3. Find the measure of angle APB…` |
| 62,509 | 007 / 7,605 | 13,204 | 2 | `Problem: Let \( F \) and \( G \) be two power series such that the formal composition \( F \circ G \) is…` |

- 20 条中 19 条含 `\boxed`；47,197 那条（`boxed=0`）是计数题，答案以普通文字给出，不影响“保留题解/COT”；未按 boxed 强制过滤（避免误杀 proof/枚举题）。
- 全量 62,824 篇中，题目全是英文；无中文；α 型英文数学/推理 OK（用户明确允许）。

---

## 4. 与旧料/现有池去重证据

| 对比池 | 规模（全量 hash index） | 本批处理 | 结果 |
|---|---:|---|---:|
| 旧 `fixed2/new_foreign_math` | 162,798 篇 / 68,489 unique problems / 492.2M token | 按 problem 文本 hash 剔除 | 原始 6 片 36,172 个 problems（51,049 行）重叠；drop **51,030 行**（另 19 行先因其他坏项丢）；输出 0 个旧 problem |
| V17 `cpt_v17_mix` 全部 6 profiles | 3,345,491 篇 / 2,695,545,085 正文 token（wiki + mnbvc + core_code + math + en + multicode；含现有 `cpt_extra/math` 240.23M） | 对 62,824 篇逐 doc blake2b-16 全文 hash | **0 篇重叠**（drop 0） |
| `cpt_extra` 目录（math 240.23M、general/en 160M、general/code 150M） | 包含在 V17 上述 6 profiles 内 | 已由 V17 全量 hash 覆盖 | **0 篇重叠** |
| 本批内部 | 82,263 有效行 | exact full hash + problem hash | exact dup **0**；同 problem 去重 **19,439 行**；输出 62,824 unique problems |

> 注：OpenMathReasoning 里同一 problem 有多条不同 CoT（3.2M rows / 306k problems）；本批**按 problem 文本精确相同去重、只留最长有效解**，不做语义近重复/Minhash；因此“输出无重复 problem”是按 normalized problem 文本 hash 的口径。旧 `new_foreign_math` 去重也是 problem 文本 hash（旧 68,489 unique problems），不是 162k 旧 doc 的逐 doc full-hash；但 V17 全文 hash 0 直接验证了与 V17 池无同一完整文档。

---

## 5. 耗时/产物/局限

- 下载：6 片使用 + 3 片备选；6 片约 1.328GB，hf-mirror 下载约数分钟（两个下载批各约 1–3 分钟；下载不计入清洗时长）。
- 清洗/去重：48 CPU worker；`POOL_DONE 136.3s`（138 个 row-group task，133,380 行，~1.04B token）；V17 全量 hash 建索引 17.2s；merge/写 8 片/校验/20 篇抽检到 15:34:04；finalize/抽检到 15:34:25。**从启动到 finalize 约 177 秒（≈3 分钟）**；无 GPU。
- 本地证据（`.cache/cpt-new-reasoning/`）：`_reasoning_stats.json`、`_reasoning_validation.json`、`_reasoning_sample20.json`、`clean.log`、`finalize.log`、`inspect_cot0.log`、`audit_sample.json`、`audit_docs.jsonl`、`audit_frags.jsonl`、`old_problem_meta.json`。清洗脚本在 `.cache/cpt-new-ultrafine/remote_reasoning_clean.py`（同一批执行），审计/下载相关脚本也在该目录（`remote_inspect_math_parquet.py`、`remote_sample_new.py` 等）。
- 002 原始新料/中间：`/root/autodl-tmp/_new_reasoning/raw/`（6 用 + 3 备选 parquet，约 2.0GB）、`work/`（task bin/meta，~?）、`audit_samples/`；最终只保留 `/root/autodl-tmp/corpus-knowledge-cpt/cpt_new/reasoning/`。未修改任何旧料、V17、cpt_extra、fixed2、fixed6；未训练；未 commit。
- 局限：
  1. 原始 token 数是按 300 行审计样本外推（shard0 原始 7,748.8 token/行；跨 6 片目标格式 7,854.2 token/行；133,380 行 →≈1.03–1.05B），不是逐行 tokenize 全原表；输出 token/文档/EOS 是**全量精确**。
  2. problem 去重只做 normalized problem 文本**精确 hash**，不做语义近重复/Minhash；同一题不同措辞可能残留（源本身 3.2M rows/306k problems，精确 problem 文本已能去掉 19,439 条重复行）。
  3. 未做外部 benchmark（MATH/AIME/GSM8K）污染检查；NVIDIA 源 README 说明做过 benchmark decontamination，但本批未独立复核；未重算解答正确性，源自带 CoT 可能有错解；本批是在保存完整 CoT 的前提下做格式/脏数据/重复过滤。
  4. 未处理 reasoning trace 中的长输出安全过滤（恶意/越狱内容概率低，数学题为主）；未对题面做 PII 扫描（纯数学题面，样本无 PII）。
  5. 只用了 `cot` split 的前 6/144 片；如需要 >1B 或更多样，可继续用 00006–00008（已下载备选）或 00009–00143；但需重新做与旧料的 problem 去重（旧 new_foreign_math 覆盖的 68,489 problems 必须先剔除）。

---

## 6. 预算判断

- 本批贡献 **698,766,337 正文 token（≈0.699B） / 62,824 篇**，**在 0.5–1.0B 目标内**，可作为 2.5B 新料预算的 **≈28.0%**。
- **不是 2.5B 的全部**：还需其他新源约 **1.8B**（与 lead 其他新料负责人：CWT/英文/其他）。本批没有把 old `new_foreign_math`（已吃 492M 池）、V17、cpt_extra 的已有内容计入新料；counted 的 0.699B 是剔除旧 problem overlap（51,030 行）+ 同题重复（19,439 行）+ V17 overlap（0）后的新料。
- 如果 2.5B 中希望 reasoning 再多占，可加下 3 个备选片（00006–00008）；但当前已满足“约 0.5–1.0B clean token”，且质量已验证，建议先把本批作为最终新料一部分冻结。
- 另：`corpus-v23/ultrafine_clean` 按用户新指示 **不要、不清洗、不产 bin**；`ladder_10b` 已停止、按 hash/来源核实为已用/同源旧料，也不产 bin（详见下一节/单独报告）。

---

## 附录：ultrafine_clean / ladder_10b 的停止与排除（交接）

本轮收到用户新指示后，**停止 ultrafine 与 ladder_10b，均未清洗、未产任何 bin**。核实记录见 `docs/data/cpt-new-ultrafine-20261221.md`，摘要：

- `corpus-v23/ultrafine_clean`：259 个 8MB bin、2.0GB、1,051,691,017 token、513,521 个 2048-token window（**源无 EOS**，需按 window 重建 EOS）；抽样 300 篇中**农技 183/300（61%）**、医疗/健康 281/300（93.7%，大量中医/养生/药品/疾病内容）、SEO/广告/模板等命中高，FFFD 8/300（2.7%）。更重要的是：**它是旧 `corpus-v22/ultrafine_zh` 的再过滤版**（旧 9 片、1,061,945,662 token、518,525 windows；候选 300/300 的 128-token 前缀都能在旧 raw 里按 token 精确 substring 找到；仅 6/300 全文 window hash 相同因重新切窗）；旧 `ultrafine_zh` 已在 **36B run 的 `ultrafine_zh` 配额 0.89B（≈0.84 遍）** 中消费（`corpus-v21/ultrafine_zh` 直接 symlink 到 `corpus-v22/ultrafine_zh`）。所以不仅用户不要，本身也不是“未入训新料”。
- `ladder_10b/part-000.bin`：`/root/clean_10b.py` 在 002 用 `cwt2_hq/*.parquet`（CWT2.0-HQ）+ `opencsg_v2/*.parquet`（OpenCSG v2）新建 `ladder_10b` 的首片（500M target，构建在 `_clean_10b.log` 的 cwt part-000011 后中断；299,901,194 token / 793,730 篇，1 个 bin 599,802,388 B，无 manifest）。来源/构建与 `ladder_10b_final`（v7/v8 的 `new_zh` 10B，权重 7.08–7.13B≈0.71 遍；v8i2_zh_clean/fixed2 new_zh 4.511B 为其过滤子集）同源同配方；与 fixed2 `new_zh` 全量 hash 比对：**full 240/300=80.0%，p13 243/300=81.0%，token 重叠 77.89%**（87,844/112,775 sample token）；V17 全部 6 profile 0/300；旧 ultrafine_zh 0/300。剩余 60/300 未匹配多为短新闻/文章（46/60 <500 token），无法证明相对已删除的 `ladder_10b_final` raw 是未用内容，且整体明显属“已用/同源旧 CWT”。因此按用户指示整源剔除，不产 bin，不计入新料预算。

*报告完成：2026-12-21（Asia/Bangkok）。*
