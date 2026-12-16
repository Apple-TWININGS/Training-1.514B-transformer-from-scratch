# v3 推理/代码专项数据包（2026-12-16）

> 目标：从**已造过的老 SFT/API 数据**里找高价值推理/代码数据，清洗成下一版 SFT 的专项加权重/加块数据。
> 范围：只写 `.cache/v3_data/**` 与本文件；**051/002 未改任何训练、ckpt 或数据文件**（002 仅只读抽取）。
> 产物：
> - `.cache/v3_data/reasoning_clean.jsonl`：**5,000 行 / 3.41 MB**（3,410,680 字节）
> - `.cache/v3_data/code_clean.jsonl`：**5,000 行 / 4.82 MB**（5,049,160 字节）
> - 审计/统计：`.cache/v3_data/audit_final.json`、`reasoning_stats.json`、`code_stats.json`、`in_mix_stats.json`、`verify_code.json`
> - 构建与复核脚本：`.cache/v3_data/tools/`（`build_reason.py`、`build_code.py`、`verify_code.py`、`audit_final.py`、`add_in_mix.py`）

## TL;DR

| 项 | reasoning_clean.jsonl | code_clean.jsonl |
|---|---:|---:|
| 行数 | 5,000 | 5,000 |
| 大小 | 3.41 MB | 4.82 MB |
| 与评测集 exact/near/contain | **0 / 0 / 0** | **0 / 0 / 0** |
| 内部 exact / near(≥0.5) 重复 | 0 / 0 | 0 / 0 |
| 与 mix_v7 exact/near 重合 | 1,807 条（36.1%） | 5,000 条（100%，预期） |
| 执行/程序校验 | 等式校验 2,406 条 0 错；sft_reason_cot 序列 72/72 | 4,200 条真执行 100% 通过；800 条 pytest 语法+结构 |
| 抽样 30 条 | 29/30 无问题（1 条含 U+FFFD 乱码） | 代码 30/30 正确（2 条 SQL 思路句与 SQL 不一致） |

**最重要结论**：
1. 高代码分臂（legal/safety 23/25、V10/V9 16–17/25）**不是靠专门的代码数据包堆出来的**：legal/safety 是法务/安全单目标续训，V9/V10 的 code_exec 被大体量混料稀释。真正可用的代码资产是 `code_sft_v2`（7,024 条 100% 执行）与 `code610_v1`（1,806 条 100% 执行）；但 2026-12-12 实验显示**函数实现类** `code_sft_v2` 对 610 代码维无效（8→2），后续专门造了「判输出/补函数」型 `code610_v1`。
2. 推理自研最高仍是 legal-boost 18/47，外部 Qwen 23–26/47；**没有证据表明老推理包把自研推理推到高位**。老包里边际价值最高的是 `gsm8k_cn`（与 mix_v7 仅 0.5% 重合）与 `sft_reason_cot`（6.4% 重合）；`cot_zh` 77% 已在 mix_v7，更多是“加权重/加剂量”而非新信息。
3. 本次专项包是**在 v2（196,165 行）基础上加权重/加块**用的；不替代主 SFT。代码/推理合计建议占 10–15% 权重，或做主 SFT 之后的 300–600 步低 lr 专项 boost，避免重演“代码/长答/工具 ~50% 稀释知识/安全”。

## 一、数据考古：来源盘点与高分臂对应

### 1.1 实际拿到的来源（已核实）

| 来源 | 位置 | 原始行数 | 本次使用 | 证据/备注 |
|---|---|---:|---:|---|
| `cot_zh` | `E:\backup_api_gen\cot_zh.jsonl` | 13,133 | 2,117 | 8.93 MB；题面/答案 `{prompt,answer,tag}`；答案中位 216 字；API 生成中文 CoT |
| `math_phys_cs` | `E:\backup_api_gen\math_phys_cs.jsonl` | 23,383 | 150 | 20.99 MB；中位 377 字；数学/物理/CS 概念题 |
| `code_test` | `E:\backup_api_gen\code_test.jsonl` | 3,000 | 800 | 2.41 MB；写 pytest；语法通过 2,981/3,000 |
| `cs408` | `E:\backup_api_gen\cs408.jsonl` | 5,000 | 0（备用） | 3.78 MB；408 题，可作下一轮推理/知识备用 |
| `sft_reason_cot` | 002:`/root/autodl-tmp/data/buckets_final4/sft_reason_cot.jsonl` | 2,446 | 1,234（去重后） | 文档 `docs/sft/_reason_cot.md` 写 2,268 条，实际文件 2,446；tag：arith 1,168 / count 805 / common 298 / seq 72 / logic 60 / doc 43；序列 72/72 已程序复算（修复后版本） |
| `gsm8k_cn_train` | 002:`/root/autodl-tmp/gsm8k_cn_train.jsonl` | 1,500 | 1,499 | `{q,steps,ans}`；答案均在 steps 中出现（逗号归一后 0 缺失）；1 条因答案含“？”被剔除 |
| `code_sft_v2` | 本地 `data/sft/code_sft_v2.jsonl` | 7,024 | 3,374 | 7.85 MB；字段 `{q,a,tests,lang,src}`；002 上 7,024/7,024 执行通过；本次本地复跑 py+sql 5,972/5,973 通过 |
| `code610_v1` | 本地 `data/sft/code610_v1.jsonl` | 1,806 | 826 | 1.46 MB；判输出 931 + 补函数 875；本次本地 1,806/1,806 通过 |
| `code_sft_1h` | 本地 `data/sft/code_sft_1h.jsonl` | 7,024 | 0 | 与 code_sft_v2 同源，散文被裁；优先保留带思路/边界的 v2 |
| `leetcode` | 本地 `docs/sft/leetcode.jsonl` | 4,428 | 0 | **不在 mix_v7**；但 `_audit_gen_code.md` 记载过题面/答案错位、无测试，未敢直接用 |

### 1.2 已知线索中**没找到**的（重要缺口）

| 线索 | 核查结果 |
|---|---|
| 002 `/root/autodl-tmp/sft/sft_pro_A.json`（约 1.29 GB） | `/root/autodl-tmp/sft/` 已不存在；`_sft_versions_stats.json` 仍记录 tags：`cot_math` 182,691、`logic_cot_zh` 11,894、`cot_zh` 13,133、`math_phys_cs` 23,383、`code` 31,994、`code_impl` 11,106、`code_test` 3,000。**文件缺失，无法直接抽取** |
| `logic_cot_zh.jsonl`（约 36 MB，11,894 条） | 原路径 `/root/autodl-tmp/sft/logic_cot_zh.jsonl` 缺失；002 只找到 tokenized bins（`corpus-v21/cot_math` 等），不是原始文本 |
| `cot_math`（182,691 条） | 同上，原始 jsonl 缺失；只有 `corpus-v21/cot_math/*.bin` 与 `cot_bins` |
| `code_sft_v3` | 002 `/root/code_sft_v3/data/sft/` 只有 `code_sft_v2.jsonl`（8,233,981 字节，与本地同源），没有 v3 |
| `code_func`（5,150 条） | 002 无此文件；账本记录在 019，本次未接 019 |
| `sft021` 的 V10/V11 大包 | 002 `/root/autodl-tmp/sft021/` 存在（v10 259,846,988 字节等），但为旧大混料，不在本次专项源范围 |

> 建议下一轮先到 **019 / 051 / 备份 tar** 找 `sft_pro_A.json`、`logic_cot_zh.jsonl`、`cot_math.jsonl`、`code_func.jsonl`；本次没有用 tokenized bins 反解，避免引入不可控噪声。

### 1.3 高分臂与数据对应（证据：`SFT版本阶梯-20261208-修正.xlsx` 的「阶梯总表」）

| 臂 | 610 推理/47 | 610 代码/25 | 数据/配方 | 说明 |
|---|---:|---:|---|---|
| qwen2.5-1.5b-lora | 23 | 22 | 73k 象屿 + 8k replay，LoRA | 外部基座，非我们的数据 |
| qwen2.5-7b-lora | 26 | 21 | 同上 | 外部基座 |
| qwen2.5-7b-lora+abstain-mix | 23 | 23 | 2k 领域 + abstain 2,691 + replay 1,500 | 外部基座 |
| **legal-boost-b100** | **18** | **23** | 法务 37,964 ×1（1,191 步续训） | 自研推理最高；代码高分是基座/续训保留 |
| safety-boost-b100 | 17 | 22 | safety 5,966 ×1（187 步） | 单目标安全续训 |
| honest-fix-b100 | 16 | 22 | honest/refusal + 虚构模板 3,654 ×1 | 代码分保持 |
| chatfix-mix-b100 | 17 | 22 | chatfix 122,668 ×1 | 历史主线母料 |
| **V9** | 13 | **17（68%）** | 293,522×2 | `ladder_sft_v9final` 内含 `code_exec` 9,265；总分被稀释 |
| **V10** | 16 | **16（64%）** | 344,413×2 | 同上，含 code_exec；总分低于 V3 |
| V11-v2 / V11-large | 15 / 15 | 19 / 19 | 86,817×2 / 64,017×2 | 代码分中等 |

**归因结论**：
- 代码 23/25 的 legal/safety 臂**没有使用专门的代码数据**（只是法务/安全单目标续训），所以不能把“代码高分”归因给老代码包；V9/V10 的 16–17/25 才是大量 `code_exec` 混料的结果，但总分反而下降。
- `SFT账本-20261212.md` §四有直接负结果：`code_sft 7,024` 单独 SFT 能把 610 总分从 198 拉到 229/237，但把 `code_sft_v2`（函数实现类）混进 V5 后**代码维 8→2**；结论是“函数实现类数据对 610 代码维（执行判据）无效，需判输出/补函数过测试型（已造 `code610_v1` 1,806 条）”。
- 2026-12-16 新题集 `bench_new_20261216.jsonl` 上，v2_allkeep（196,165 行，含 mix_v7 的 code_sft_v2/code610_v1/code_test）**reasoning 1/10、code 1/10**（`SFT账本-20261216.md` §六）。说明老代码/推理数据已经在训练里，但不足以提升新题集；下一版若只加权重，预期是“小幅/不稳定”，不能指望单数据包翻盘。

### 1.4 推理数据与老臂的关系

- `sft_reason_cot`（程序生成：arith 1,168 / count 805 / common 298 / seq 72 / logic 60 / doc 43）在 002 有 298 条小剂量续训记录（`_sft_295_reason_cot.log`：298 条、100 步、lr 5e-7；v2 300 步、lr 2e-6），但没有进入 xlsx 高分臂；自研推理最高仍是 legal-boost 18/47，外部 Qwen 23–26/47。
- `cot_zh`（13,133）是 API 生成的中文 CoT，质量中上但同模板多；本次与 mix_v7 重合 77.3%，说明它早已是旧混料常客。
- `gsm8k_cn_train`（1,500）与 mix_v7 仅 0.5% 重合，是本次**最新鲜**的推理来源；`sft_reason_cot` 6.4%、`math_phys_cs` 56.0%、`cot_zh` 77.3%。若目标是“让新题集独立提升”，应优先加 `gsm8k`/`sft_reason_cot`，而不是继续堆 `cot_zh` 的量。

## 二、清洗规则

### 2.1 推理（reasoning_clean.jsonl）

1. **统一格式**：`prompt` 统一为 `问：<问题>\n答：`；`answer` 为分步推理 + 明确最终答案（sft_reason_cot 短答保持原有“算完再答”格式，gsm8k 末尾补 `最终答案：X`）。
2. **来源过滤**：
   - `sft_reason_cot`：保留程序生成样例；剔除答案含“？”/自纠/矛盾表述；序列题 72/72 复算通过。
   - `gsm8k_cn_train`：`ans` 必须在 `steps` 中出现（逗号归一后 0 缺失）；追加最终答案；1 条答案含“？”剔除。
   - `cot_zh`：答案 100–420 字、题面 ≤300 字；必须含“结论/最终答案/答案”；剔除“无法唯一确定/条件不足/题目有误/非整数/数据不协调”等含糊/题意不自洽；剔除答案含“？”/“重算/重新核对/检查发现/似乎/好像”等自纠；剔除简单等式算错。
   - `math_phys_cs`：答案 150–450 字、题面 ≤260 字；必须含“结论”、含数字、等式自洽；剔除“无法确定/题目有误/自纠”；按数学/物理/CS 配额各取一部分。
3. **去重**：`re.sub(标点/空白)` 后 lower；exact 相同保留一条；char 6-gram Jaccard ≥ 0.5 保留一条。推理去重按来源优先级（sft_reason_cot → gsm8k → cot_zh → math_phys_cs）处理，16,718 → 10,444。
4. **评测集剔除**：与 610（`bench300-v3-1123.json` 299 + `tool_125.json` 125 + `supp_200.json` 200）、`docs/bench/open20_v2.jsonl` 22、`docs/bench/bench_new_20261216.jsonl` 80 做 exact / char6-gram Jaccard≥0.5 / contain（双向）检查，命中即删；推理阶段共命中 4 条（3 条 near、1 条 contain_rev）。
5. **篇幅**：答案 >2000 字剔除；最终实际最大 447 字。
6. **抽样**：30 条人工检查（见 §四）。

### 2.2 代码（code_clean.jsonl）

1. **可执行优先**：
   - `code_sft_v2` Python：抽取代码块 + `tests`，本地 CPython 真跑；5,722/5,723 通过（1 条失败剔除）。
   - `code_sft_v2` SQL：本地内存 SQLite 跑 `_q/_s` 断言；250/250 通过。
   - `code610_v1`：`code_output` 931 条抽取 prompt 里的代码执行比对 stdout；`code_complete` 875 条抽取函数代码跑 `tests`；**1,806/1,806 通过**。
   - `code_test`：写 pytest；`ast.parse` 语法通过 2,981/3,000（99.37%），再要求 ≥2 个 `test_`、≥2 个 assert、且引用题面函数名 → 2,773/3,000（92.43%）。**未执行**（题面只给函数规格，没有被测函数实现）。
   - `code_sft_v2` 的 C++ 310 / Java 373 / Shell 368：本机虽有工具链，但 Shell 的 WSL bash 路径不稳；为保持“重点本地真跑”的一致性，本轮未纳入，留给下一轮。
2. **保留原样**：`code_sft_v2` 保留“一句话思路 + 代码块 + 边界说明”；`code610_v1` 保留纯代码/纯输出；`code_test` 保留完整 pytest 文件；不重写代码与散文。
3. **去重**：同 §2.1；候选 10,551 → 7,578（先 code610，再 code_sft_v2 按 bugfix→algo→data→expr→func→fix_v8，再 SQL，再 pytest）。
4. **评测集剔除**：同 §2.1；代码候选命中 0 条。
5. **最终挑选**：优先保留 `code610_v1`（判输出/补函数）与 SQL，其次 `code_sft_v2`（bugfix/algo/data/expr 优先），最后 `code_test`（pytest）800 条；合计 5,000。
6. **抽样**：30 条人工检查（见 §四）。

## 三、数量分布

### 3.1 reasoning_clean.jsonl（n=5,000）

| 来源 | 条数 | 说明 |
|---|---:|---|
| 002 `sft_reason_cot` | 1,234 | 程序生成短推理；去重后保留（原 2,446） |
| 002 `gsm8k_cn_train` | 1,499 | 中文多步应用题 |
| E: `cot_zh` | 2,117 | 中文 CoT；按类型均衡抽取 |
| E: `math_phys_cs` | 150 | 数学 56 / 物理 37 / CS 57 |
| **合计** | **5,000** | |

| 类型（tag 主类） | 条数 |
|---|---:|
| gsm8k | 1,499 |
| discount / 折扣利润 | 327 |
| count_arith / 计数算术 | 366 |
| arith / 短算术 | 642 |
| travel / 行程 | 243 |
| work / 工程 | 279 |
| prob_comb / 概率组合 | 255 |
| logic / 逻辑 | 144（含 sft_reason_cot 5 + cot_zh 139） |
| seq / 数列 | 256 |
| common / 常识 | 92 |
| count / 比较计数 | 422 |
| conc / 浓度 | 12 |
| age / 年龄 | 14 |
| other / 其他算术 | 298 |
| concept_math / phys / cs | 56 / 37 / 57 |
| doc | 1 |

> 类型标签是启发式关键词分类（如“目标客户年龄段”会被归入 age 类），仅用于统计与采样，不改变题面/答案。

### 3.2 code_clean.jsonl（n=5,000）

| 来源 | 条数 | 执行/校验 |
|---|---:|---|
| 本地 `code_sft_v2` | 3,374 | 3,201 函数实现/修复/算法/数据/表达式 + 173 SQL；全部本地执行通过 |
| 本地 `code610_v1` | 826 | 347 判输出 + 479 补函数；全部执行通过 |
| E: `code_test` | 800 | pytest 编写；语法+结构通过，未执行 |
| **合计** | **5,000** | |

| 类型 | 条数 | 校验方式 |
|---|---:|---|
| code_impl | 2,373 | 执行 tests |
| code_bugfix | 304 | 执行 tests |
| code_algo | 197 | 执行 tests |
| code_data | 113 | 执行 tests |
| code_expr | 214 | 执行 tests |
| code_output | 347 | 执行 stdout 比对 |
| code_complete | 479 | 执行 tests |
| code_sql | 173 | SQLite 执行断言 |
| code_pytest | 800 | 语法 + 结构（未执行） |

## 四、验证统计与抽样

### 4.1 代码候选验证（本地，2026-12-16）

| 候选 | 校验 | 通过 | 通过率 |
|---|---|---:|---:|
| `code_sft_v2` Python | CPython 子进程 + tests | 5,722 / 5,723 | 99.98% |
| `code_sft_v2` SQL | 内存 SQLite + `_q/_s` | 250 / 250 | 100% |
| `code610_v1` code_output | 执行 stdout 比对 | 931 / 931 | 100% |
| `code610_v1` code_complete | CPython 子进程 + tests | 875 / 875 | 100% |
| `code_test` | `ast.parse` 语法 | 2,981 / 3,000 | 99.37% |
| `code_test` | 语法 + 测试结构 | 2,773 / 3,000 | 92.43% |

> 002 侧记录：`code_sft_v2` 7,024/7,024 在 002 上执行通过；本次本机复跑只覆盖 Python+SQL（5,973 条），C++/Java/Shell 未复跑。

### 4.2 最终 code_clean.jsonl 的验证覆盖

| 类别 | 条数 | 结果 |
|---|---:|---|
| 可执行类（Python tests / stdout / SQLite） | 4,200 | **4,200 / 4,200 = 100% 通过** |
| pytest 编写类（只给规格，无可执行被测函数） | 800 | 语法+结构通过；未执行 |
| 含代码的 Python 样本语法 parse（不含 code_output 的纯输出答案） | 4,480 | **4,480 / 4,480 = 100%** |
| 全部 Python 行（含 code_output 输出文本） | 4,827 | 4,663 / 4,827 = 96.6%（差额主要是输出文本本身不是代码） |

### 4.3 最终 reasoning_clean.jsonl 的验证覆盖

| 检查 | 结果 |
|---|---|
| 行数 / 字段缺失 / 空值 | 5,000 / 0 / 0 |
| `prompt` 以“问：”开头 | 5,000 / 5,000 |
| 答案 >2000 字 | 0（实际最大 447 字；p50 145，p90 279） |
| 答案含“？”/自纠/含糊标记 | 0（已过滤） |
| 简单等式核对（可抽取的 `a op b = c`） | 2,406 条，0 条不等；其余无简单二元等式可抽 |
| `sft_reason_cot` 序列题 | 72 / 72 复算通过（修复后版本） |
| 去重 | exact 0、char6-gram Jaccard≥0.5 0 对（全量倒排索引） |

### 4.4 30 条人工抽检

**推理 30 条**（8 条 sft_reason_cot + 8 条 gsm8k + 10 条 cot_zh + 4 条 math_phys_cs；结果存 `.cache/v3_data/sample_reason30.jsonl`）：
- **29/30 无问题**：数值、步骤、最终答案一致；例如相遇+背向行程 6 小时、工程合作 6 天、四人排名唯一解、拍照排列 4 种、年龄应用 2000 年等。
- **1 条问题**：travel 类“汽车油箱 15 升、每升 8 千米、270 千米”题，答案中出现一个 `U+FFFD` 替换字符（“不能不加���到达目的地”）。这是源数据编码损坏；建议在下一版直接删除该行（未再改动，以保持与 lead 已核验的 5,000 条版本一致）。
- 另：初次抽样发现的 1 条 concept_cs 自纠（“导数 60？注意这里需重算”）已在过滤规则中加入 `？/重算/注意这里` 后剔除；最终抽样不再出现。

**代码 30 条**（5 code_output + 5 code_complete + 6 code_impl + 4 code_bugfix + 3 code_algo + 3 code_sql + 4 code_pytest；结果存 `.cache/v3_data/sample_code30.jsonl`）：
- **代码/测试/输出 30/30 正确**；执行类均通过，pytest 类语法/结构通过。
- **2 条 SQL 散文不一致**：`#24` 思路写“LEFT JOIN 保留无匹配行”，SQL 实为 `JOIN`；`#26` 思路写“用 IN 子查询取用户集合”，SQL 实为标量子查询 `amount > (SELECT AVG(amount) ...)`。SQL 本身与 tests 都通过；若训练重视“思路句”，下一版应对 `code_sql` 去掉散文或批量重写。
- 这 2 条进入最终数据，未改动；属于已知瑕疵。

## 五、独立性检查（对比 610 ∪ open20_v2 ∪ bench_new）

**口径**：`qnorm` = NFKC + 去空白/标点 + lower；`near` = char 6-gram Jaccard ≥ 0.5；`contain` = 双向包含（较短串 ≥8 字）。评测集共 **726** 题：
- 610：`bench300-v3-1123.json` 299 + `tool_125.json` 125 + `supp_200.json` 200 = **624**
- `open20_v2.jsonl` 22
- `bench_new_20261216.jsonl` 80

| 评测集 | 题数 | reasoning exact/near/contain | code exact/near/contain |
|---|---:|---|---|
| 610 bench300-v3-1123 | 299 | 0 / 0 / 0 | 0 / 0 / 0 |
| 610 tool_125 | 125 | 0 / 0 / 0 | 0 / 0 / 0 |
| 610 supp_200 | 200 | 0 / 0 / 0 | 0 / 0 / 0 |
| open20_v2 | 22 | 0 / 0 / 0 | 0 / 0 / 0 |
| bench_new_20261216 | 80 | 0 / 0 / 0 | 0 / 0 / 0 |
| **合计** | **726** | **0 / 0 / 0** | **0 / 0 / 0** |

- 构建阶段剔除的评测命中：推理 4 条（near 0.51/0.55 共 3 条，contain_rev 1 条；命中 610 bench300 3 条、tool_125 1 条）；代码 0 条。
- 最终审计（`.cache/v3_data/audit_final.json`）：`bench_overlap = {}`；输出内部 exact 重复 0、near 对 0。
- 说明：`near` 对评测集用**全量倒排索引**生成候选（非近似）；`in_mix` 的 near 用 10 路 MinHash 候选 + 精确 Jaccard 复核（对 J=0.5 召回约 99.9%）。

### 5.1 与 mix_v7 的重合（允许，按要求如实报告）

`in_mix` = 与 `mix_v7.dedup.jsonl` 的 189,223 个唯一 prompt 做 exact 或 char6-gram Jaccard≥0.5；`in_mix_kind` = exact/near。

| 来源 | 条数 | exact | near | 合计 | 重合率 |
|---|---:|---:|---:|---:|---:|
| 002 sft_reason_cot | 1,234 | 53 | 26 | 79 | 6.4% |
| 002 gsm8k | 1,499 | 5 | 2 | 7 | 0.5% |
| E: cot_zh | 2,117 | 1,308 | 329 | 1,637 | 77.3% |
| E: math_phys_cs | 150 | 57 | 27 | 84 | 56.0% |
| **reasoning 合计** | **5,000** | **1,423** | **384** | **1,807** | **36.1%** |
| local code610_v1 | 826 | 826 | 0 | 826 | 100% |
| local code_sft_v2 | 3,374 | 3,374 | 0 | 3,374 | 100% |
| E: code_test | 800 | 800 | 0 | 800 | 100% |
| **code 合计** | **5,000** | **5,000** | **0** | **5,000** | **100%** |

> 这是预期结果：code 全部来自 mix_v7，reasoning 的 cot_zh/math_phys_cs 也大量在老混料里；本次是**加权重**。若希望“新信息”，优先加 gsm8k / sft_reason_cot；若希望“补难度”，cot_zh 仍可加但收益更多来自剂量。

## 六、样例（5 + 5）

### 推理 5 条

1. **行程（cot_zh/travel，in_mix=True）**
   - Q：甲、乙两人从相距36千米的两地同时相向而行，甲每小时走5千米，乙每小时走4千米。两人相遇后继续前行，问从出发到两人相距18千米（相遇后）共经过多少小时？
   - A：速度和9千米/小时 → 相遇4小时；背向相距18千米需2小时；共 **6小时**。
2. **工程（cot_zh/work，in_mix=True）**
   - Q：甲、乙、丙三人共同完成一项工程，甲单独10天、乙15天、丙30天。三人先合作4天后，甲离开，剩下乙丙合作。问从开始到完工共需多少天？
   - A：合作效率1/5，4天完成4/5，剩余1/5；乙丙效率1/10，需2天；总 **6天**。
3. **逻辑（cot_zh/logic，in_mix=True）**
   - Q：甲、乙、丙、丁四人比赛：甲不是第一；乙比丙靠前；丁最后；丙不是第二。求名次。
   - A：丁第4；丙只能第1或第3，且乙在丙前→丙第3；乙不能第2（否则甲第1）→乙第1、甲第2；**乙1、甲2、丙3、丁4**。
4. **排列（cot_zh/prob_comb，in_mix=True）**
   - Q：甲、乙、丙、丁排成一排，甲和乙必须相邻，丙不站两端，问多少种排法？
   - A：甲乙捆绑，3个元素全排列6种；丙在两端4种，故丙居中2种；甲乙内部2种；2×2=**4种**。
5. **应用题（gsm8k，in_mix=False）**
   - Q：Tim和Donna将在2025年庆祝结婚20周年。他们在结婚前3年开始约会，并在那之前2年相识。他们什么时候相识？
   - A：2025−20=2005结婚；−3=2002开始约会；−2=**2000年**相识。

### 代码 5 条

1. **读代码判输出（code_output，in_mix=True）**
   - Q：`a=[1,2,[3,4]]; b=a[:]; b.append(5); b[2].append(6); print(a,b); s='abc'; t=s; s+='d'; print(s,t); c=Counter('abracadabra'); print(c['a'])` 输出什么？
   - A：`[1, 2, [3, 4, 6]] [1, 2, [3, 4, 6], 5]` / `abcd abc` / `5 0`（浅拷贝共享内层列表、字符串不可变）。
2. **补函数（code_complete，in_mix=True）**
   - Q：补全 `collatz_steps(n)`：正整数按偶除2、奇乘3加1变为1的步数，n==1 返回0。
   - A：`steps=0; while n!=1: n = n//2 if n%2==0 else 3*n+1; steps+=1; return steps`。
3. **函数实现（code_impl，in_mix=True）**
   - Q：实现 `binary_search_index(arr,target)`，升序数组返回首次出现的下标，不存在返回−1。
   - A：二分命中后继续向左收缩，用 `ans` 记录最左下标；边界：空数组/不存在返回−1。
4. **Bug 修复（code_bugfix，in_mix=True）**
   - Q：修复 `clean_csv_line`：按逗号切分、字段 strip、丢弃空字段。
   - A：`return [f.strip() for f in line.split(',') if f.strip()]`；边界：空行/全逗号返回 `[]`。
5. **SQL（code_sql，in_mix=True）**
   - Q：在表 `events_83` 的 `kind` 列上建普通索引 `idx_events_83_kind`。
   - A：`CREATE INDEX idx_events_83_kind ON events_83 (kind);`（边界：同名索引重复创建会报错）。

## 七、未决风险与建议

### 7.1 数据风险

1. **1 条编码损坏**：reasoning_clean 中 travel 类油量题含 `U+FFFD`；建议下轮删除该行（或替换为正确文本）。
2. **2 条 SQL 思路句与 SQL 不一致**（抽样 #24/#26）；SQL 正确、tests 通过。若训练重视解释质量，建议对 `code_sql` 去掉思路句/边界句，或批量重写。
3. **老数据同质化**：`sft_reason_cot` 的 count/arith 模板高度重复，去重后从 2,446 降到 1,234；`cot_zh` 去重后 7,289 条；`code_sft_v2` 从 5,722 Python 降到 4,878（再选 3,201）。这是 char6-gram Jaccard≥0.5 的直接结果，意味着“题面相似但数字/代码不同”的变体被合并；若希望保留更多变体，需要放宽代码/算术模板的去重阈值（例如代码用 0.7、保留不同代码变体）。
4. **`code610_v1` 被去重压得较多**：输出 931→347、补函数 875→479。若下一版想重点补“判输出/补函数”，建议单独放宽这类题的去重（或只按 exact + 函数名去重），否则可用量只有 826。
5. **旧代码高分归因不清**：legal/safety 23/25 是基座/续训结果；V9/V10 16–17/25 是代码混料但总分下降；`code_sft_v2` 函数实现对代码维有负证据（8→2）。因此**不要把本包当作“必涨代码分”的保证**；应作为专项实验臂验证。
6. **推理高分主要靠外部/法务臂**：自研推理 18/47 天花板未突破；`sft_reason_cot`/`cot_zh` 是否能在 1.5B 上换来新题集推理提升，需要用本包做 A/B，而不是直接全量加。

### 7.2 采样权重 / max_tok / 分阶段建议

**（A）采样权重**（在 v2 196,165 行主料上）：
- 首轮建议：`reasoning_clean` 取 2,000–2,500 条、`code_clean` 取 2,000–2,500 条，作为 token 预算 **10–15%** 的专项块；权重约 ×1.5–2.0（即在主料中重复 1–2 遍）。
- 推理内部优先级：`gsm8k`（0.5% 在 mix，最新鲜）> `sft_reason_cot`（6.4%）> `cot_zh`（77%）> `math_phys_cs`（56%）。若目标是新题集独立性，建议 gsm8k 占 reasoning 专项块的 40–50%。
- 代码内部优先级：`code610_v1`（判输出/补函数）> `code_sft_v2`（bugfix/algo/SQL，短 answer 优先）> `code_test`（长 pytest，谨慎）。`code_sft_v2` 纯函数实现只作为保持/泛化，不宜占绝对多数。
- 不建议把代码/推理合计拉到 30% 以上：2026-12-12 账本显示代码/长答/工具 ~50% 会拉低知识/格式/英语；且 `code_sft_v2` 混入 V5 曾让代码维 8→2。

**（B）分阶段**（更稳）：
1. **主 SFT**：沿用去泄漏 v2（196,165 行）或同配方，不加或只加少量（≤10%）。
2. **专项 boost**：低 lr（≤1e-6，建议从 5e-7–1e-6 试）300–600 步；配方建议：`code_clean` 35–45%（其中 code610 占一半以上）、`reasoning_clean` 25–35%、v2 的 knowledge/safety/tool replay 20–30%、fact_fix 5–10%。每 100–150 步用 `bench_new` + `610` + `fact227` + `open20-v2` 四点监控；若知识/事实错误率上升，立即降代码/推理占比。
3. **对照**：至少跑 `+reasoning`、`+code`、`+both` 三臂，再与 raw 基座和 v2 无专项块对照；单 seed 结论不可靠（账本 §五已指出 run-to-run 方差大）。

**（C）max_tok / 长度对齐**：
- 新题集 `bench_new_20261216.jsonl` 的 reasoning/code 生成预算只有 **240–300 tokens**。本包答案（字符数）：reasoning p50 145 / p90 279 / max 447（93% ≤300 字）；code p50 325 / p90 619 / max 1,381（仅 45% ≤300 字）。
- 建议：评测 reasoning 保持 260–300 tokens；code 若允许，单独放宽到 **512–768 tokens**，或在报告里同时给 300/512 两档，区分“能力不足”与“截断”。若评测预算固定 300，训练侧应优先短答案：code_output（输出短）、code_complete（纯函数）、短 code_impl；`code_test`（pytest 文件长）和高字数控代码降权。
- 训练打包：seq 2048 下本包最长答案 1,381 字仍可容纳；若按样本截断，建议 reasoning 512、code 768；不要用主料的 2048 上限放任长 CoT。
- 另外：本包 `prompt` 统一 `问：...\n答：`，与 sft_reason_cot/gsm8k 一致；若评测/训练用纯问题格式，需在数据加载层去掉 `问：`/`答：` 或在模板层统一。

### 7.3 下一轮补数清单

1. 到 019/051/归档 tar 找 `sft_pro_A.json`、`logic_cot_zh.jsonl`、`cot_math.jsonl`、`code_func.jsonl`；尤其是 `logic_cot_zh`（11,894）与 `cot_math`（182,691）可能补推理。
2. `code_sft_v2` 的 C++ 310 / Java 373 / Shell 368 如要纳入，需在 ASCII 路径环境重跑编译/执行；`code_sft_v2` 的 `code_test` 可考虑只保留短 pytest。
3. `leetcode.jsonl`（4,428，不在 mix_v7）若能修复题面/答案对齐并补测试，是“新鲜代码”候选；但本次因 `_audit_gen_code.md` 记录的错位问题未用。
4. 安全审查类代码（本次未找到独立可用源）仍缺；如需要，需新造或从安全/代码混合包中筛。
5. 继续对 610/open20-v2/bench_new 做 exact/near/contain 剔除；若未来新题集要求与 mix_v7 也独立，则需重新评估当前 100% 重合的代码与 36% 重合的推理。

---

**附：本次未改动 051/002 训练/ckpt/数据；所有临时文件在 `.cache/v3_data/` 内。**
