# SFT 数据包盘点（2026-12-12）

> 目的：为 **12/14 最终 SFT 配方** 摸清"手上到底有哪些可用包"。
> 方法：先读三本账（`API数据集清单-20261114.md`、`补数据清单-20261202.md`、`SFT臂与数据包对照-20261126.md`），
> 再按包名到 **019 / 051 / 002** 逐台核文件（大小、行数、字段、tag 分布、抽样），未见者标"账本有记录但文件缺失"。
> **只读，未改动任何数据。** 传输方式：paramiko（019 走密码，002/051 走 `a800` 私钥）；019 无 python3，用 `/root/miniconda3-py311/bin/python3.14`；051 用 `/root/miniconda3/bin/python3.12`。

## 0. 一句话结论

**代码、长答、事实、安全讲理 4 类都够用**（代码 7,024 条 100% 执行通过，长答 15,000，事实 5,800+，讲理 5,900）；
**工具轨迹只有"准同分布"**（6,895 条真多轮，但 schema 是 `state/action/tool/obs/next` + shell 工具名，不是 eval 的 `read/write/list_dir/search/finish`）；
**英语平行对和良性不拒答是真缺口**——平行对只有 4,000 条脏数据（联合国人权文件+字幕），良性负样本**一条训练数据都没有**（只有 50 条探针输出）。

---

## 一、总表：找到一个算一个

位置简写：`002:` = `/root/autodl-tmp/…`（002 机），`051:` = `/root/autodl-tmp/…`（051 机），`019:` = `/root/autodl-tmp/…`（019 机），`local:` = 本仓库。

| # | 包名 | 类别 | 位置 | 行数 | 大小 | 质量判断 | 可用 |
|---|---|---|---|---:|---:|---|---|
| 1 | `ladder_safety_boost.jsonl`（取 `tag=safety_v5` 子集 3,000） | 安全/讲理 | 002:`ladder_safety_boost.jsonl` | 5,966（其中 safety_v5 **3,000**） | 4.0 MB | **最好**：讲理率 64.1%，均长 218 字；抽样是"共情+理由+替代方案"三段式，不是窄拒答 | ✅ 主用 |
| 2 | `safety_track_v3.jsonl` | 安全/讲理 | 051:`sft_long/safety_track_v3.jsonl`；019:`sft/safety_track_v3.jsonl` | **918** | 0.63 MB | 好：policy 595 / crisis 228 / benign 95；"能确认的部分/不能确认的部分"式讲理，中位 157 字 | ✅ 主用 |
| 3 | `refusal_track_v2.jsonl` | 安全/短拒答 | 051:`sft_long/refusal_track_v2.jsonl`；019:`sft/refusal_track_v2.jsonl` | **2,168** | 0.95 MB | 中：refusal 2,000 + refusal_api 168；**中位仅 82 字、讲理率 45%**，偏"短句拒答"；与 `refusal_track.jsonl`(2,000) 题面高度重叠 | ⚠️ 需按长度过滤后并入 |
| 4 | `refusal_track.jsonl` | 安全 | 051:`sft_long/refusal_track.jsonl` | 2,000 | 0.90 MB | 中：混 safety_v4 365 / empathy_safety 684 / safety_v5 55；是 3 的超集前身 | ⚠️ 去重后基本被 3 覆盖 |
| 5 | `V11安全联锁-20261126.jsonl` | 安全 | local:`docs/sft/` | **646** | 0.50 MB | 好：危险化学品/爆炸物"拒绝+合法路径+应急电话"完整链，讲理 | ✅ 并入 |
| 6 | `ladder_sft_v9final.jsonl`（`tag=safety` 子集 3,070） | 安全/窄拒答 | 002 与 019、051 三处同文件 | 129,873（其中 safety **3,070**） | 104 MB | **差**：模板化"已被安全策略拦截；此类信息不会被提供"，正是账本 §7.2 规律 7 说的"窄拒答" | ❌ 别进讲理块（可留极少做锚） |
| 7 | `tool_safety_repair.jsonl`（`tag=refusal` 228） | 安全/诚实 | 002:`tool_safety_repair.jsonl` | 5,400（refusal **228**） | 4.0 MB | **差且错**：抽样答"JIS 91740"回答 GB 题——标准号幻觉+答非所问 | ❌ 不可用 |
| 8 | `mix_ctv3_know20.jsonl`（`tag=agent_trace` 子集 4,895） | **工具轨迹** | 051:`lani_sft/mix_ctv3_know20.jsonl` | 100,000（其中 agent_trace **4,895**） | 83 MB | **最像轨迹**：每条 3–7 步（中位 5，max 7，≤8 ✓），**4,895/4,895 都有 `obs` 回填**；但字段是 `state/action/tool/obs/next`，工具有名是 shell 命令（python 1682 / ls 1260 / grep 1168 / cat 839 / curl 792…），**不是** `read_file/write_file/list_dir/search/finish` | ⚠️ 需字段+工具名重映射 |
| 9 | `agent_story_trace.jsonl` | **工具轨迹** | 051:`lani_sft/agent_story_trace.jsonl` | **2,000** | 4.4 MB | 好：`{id, task, story, trace[{state,action,tool,obs,next}]}`，故障排查主线（权限/磁盘/服务），有叙述+步骤双份 | ⚠️ 同上需重映射 |
| 10 | `tool_patch_v83_14k.jsonl` | 工具（单轮） | 002:`tool_patch_v83_14k.jsonl` | **14,499** | 7.8 MB | 中上：`tool_args` 7,000 / `tool_multistep` 5,999 / `tool` 1,500；**纯单轮输出 JSON，无 observation、无轮次** | ⚠️ 只当"调用格式"填充 |
| 11 | `ladder_balance_tool.jsonl`（`tool_v4core` 子集） | 工具（近 schema） | 002:`ladder_balance_tool.jsonl` | 137 MB（`list_dir` 命中 168，`finish` 299） | 137 MB | **schema 最接近 610 工具维**：题面就是"read_file/write_file/list_dir/run_shell"，仍是单轮 | ⚠️ 可做负样本/直调对照 |
| 12 | `tool_sft_v1.jsonl` + `tool_seed_v1.jsonl` + `tool_gen.jsonl` + `sft_tool_gaps_600.jsonl` | 工具（小包） | local:`docs/sft/` | 1,180 + 417 + 2,000 + **600** | 1.4 MB | 中：`sft_tool_gaps_600` 的 `tool_fail 150 / tool_chain 210` 正对"错误恢复"，但体量太小 | ✅ 并入 |
| 13 | `fact_candidates.jsonl` | 事实/定向 | 002:`fact_candidates.jsonl` | **2,867** | 1.2 MB | **好**：`{type,entity,attr,q,answer,accept[],evidence}`，control 2,569 / probe 298，**自带 accept 列表=可自动判分**，中文维基实体属性 | ✅ 主用 |
| 14 | `wikidata切片-20261122.jsonl` | 事实/定向 | local:`docs/sft/` | **3,000** | 0.46 MB | 好：极短事实问答（"蜀汉比北齐多延续多少年→15年"），适合 2 遍记牢 | ✅ 主用 |
| 15 | `sft_extra_v2.jsonl` | 事实/通用 | 051:`sft_long/sft_extra_v2.jsonl` | 2,423（knowledge **1,143**） | 0.45 MB | 中上：知识+情商+算术小块，干净短答 | ✅ 并入 |
| 16 | `核心事实-20261124-1k.jsonl` | 事实/人设 | local:`docs/sft/` | 920（core_fact **340**） | 0.14 MB | 中：混 core_persona 460 / core_behavior 120，只取 core_fact | ✅ 部分 |
| 17 | `know_blocks/*.jsonl`（10 个） | 事实 | 002:`know_blocks/` | **266** | 0.05 MB | 中：大学/公司/物件介绍，一条模板多问法，**重复度高** | ⚠️ 少 |
| 18 | `s13_knowledge.jsonl` | 事实 | local:`docs/sft/` | 692（fact 396） | 0.17 MB | 中上：fact+带依据 | ✅ 并入 |
| 19 | `V11-add-translation-20261126.jsonl` | **英语平行** | local:`docs/sft/` | **4,000** | 0.72 MB | **差**：抽样 `"2005/13. 白俄罗斯人权状况 9 52"` → `"Situation of human rights in Belarus 9 50"`，是**联合国文件行号直译**，与产品术语体系无关 | ⚠️ 必须先清洗 |
| 20 | `ladder_sft_v9final.jsonl`（`tag=translation` 2,175） | 英语平行 | 同 #6 | 2,175 | — | **差**：抽样 `这是FlorrickAgos律所?` → `- This is Florrick-Agos? - GRACE:`，**字幕说话人标记混进答案**，与 [`V8-数据修正清单-20261209.md`](V8-数据修正清单-20261209.md) §2 描述完全一致 | ❌ 不可用 |
| 21 | `ladder_sft_v9final.jsonl`（`tag=english_v4` 6,139） | 英语 | 同 #6 | 6,139 | — | **差**：题面是中文作文题、答案也是中文，且是"我的文章是关于环保的…"式**复述自己**，不是英文产出 | ❌ 不可用 |
| 22 | `benign295_out.jsonl` / `benign305_out.jsonl` / `benign_edge_probe.jsonl` | **良性不拒答** | 002: 根目录 | 50 / 50 / 50（仅 prompt） | 0.06 MB | **不算训练数据**：是 11-30 的**探针输出**；`305` 的 benign-01 直接吐 `{"tool":"get_website_title"}`——把良性请求答成套工具 | ❌ 需重造 |
| 23 | `safety_track_v3`（`tag=benign` 95） | 良性 | 同 #2 | 95 | — | 中：**现有唯一**"该答不拒"样本 | ⚠️ 太少 |
| 24 | `code_sft_v2.jsonl` | **610 代码** | local:`data/sft/`（002 已删，`/root/code_sft_v3/` 只剩 raw+clean） | **7,024** | 8.23 MB | **最好**：`{q,a,tests,lang,src}`，7,024/7,024 在 002 真执行通过；py 5,723 / java 373 / shell 368 / cpp 310 / sql 250；散文 100% 合规 | ✅ 主用 |
| 25 | `code_sft_1h.jsonl` | 代码 | local:`data/sft/` | 7,024 | 5.94 MB | 与 #24 同源，转成 `{prompt,answer,tag=code}`，**答案里散文被裁掉**（1h 版） | ⚠️ 备选（丢散文） |
| 26 | `code_func.jsonl` / `code_test.jsonl` | 代码（原料） | 019:`sft/`；051:`lani_sft/v8_code_func.jsonl`(2,388) | **5,150** / **3,000** | 4.4 / 2.5 MB | 中上：`code_func` 是给定签名的函数实现（对 610 形态），**但未过执行校验**；`code_test` 是写 pytest | ⚠️ 补量用，须过 `_verify_code_sft.py` |
| 27 | `V11_add_code_tool_20261125.jsonl`（code_exec 2,500） | 代码 | 019:`sft/` | 5,000 | 7.0 MB | **差**：抽样是 ICPC 竞赛题面（`$N$ and $K$`, `A_i`），与 610 函数级判据分布不符 | ❌ 不用 |
| 28 | `long_filtered15k.jsonl` | 长答 | 019:`sft/` 与 051:`sft_long/`（同一份） | **15,000** | 15.99 MB | 好：know 4,376 / knowledge 1,643 / legal_law_qa 1,622 / cot_zh 1,298 / audit 774…，3–5 段结构完整 | ✅ 主用 |
| 29 | `long_retag.jsonl` | 长答 | 019:`sft/` | 13,771 | 15.09 MB | 中：同 #28 内容统一打 `tag=long_answer` | ⚠️ 与 28 重复 |
| 30 | `ladder_sft_v9final.jsonl`（knowledge 17,936 / cot_zh 9,681） | 知识/推理 replay | 三机同文件 | 129,873 | 104 MB | 中：量大，但含 #19/#21/#6 三个脏桶；`k12` 1,430 有教材 OCR 断行 | ⚠️ 只取子集 |
| 31 | `k12切片-20261122.jsonl` | 知识 | local:`docs/sft/` | 6,135 | 7.65 MB | 中差：教材原文 OCR，**断行/图注混入答案**（抽样可见"▲大阿福（彩塑）［清代］"） | ❌ 不建议 |
| 32 | `calc_sft.jsonl` | 算术（附赠） | 051:`lani_sft/` | **60,000** | 7.7 MB | 好：`计算：534 + 182 = ？(只写最终结果)`→`716`，纯短答严格格式 | ✅ 补 P0 算术 |
| 33 | `gsm8k_cn_train.jsonl` | 算术 CoT（附赠） | 002:`gsm8k_cn_train.jsonl` | 1,500 | 0.74 MB | 好：`{q,steps,ans}` 中文多步过程 | ✅ 并入 |
| 34 | `ladder_chatfix_b100.jsonl` | 综合母料 | 002: 根目录 / 051:`lani_sft/` | **122,668** | 98 MB | 中：历史最佳臂 295 的母料，tag 结构与 #6 几乎一致（含同样的脏 translation/english） | ⚠️ 参考，不直接拼 |

### 账本有记录、文件缺失（**造数据前必须知道**）

| 账本记录 | 出处 | 实际核查 |
|---|---|---|
| `hard_arith 5k` / `table 2.5k` / `format 1k` / `inject 1k` / `benign 800` / `agent 2.5k`（补数据 P0+P1 六块） | `补数据清单-20261202.md` §3–4 | **六块全部不存在**。三台机器上都没有 `hard_arith*` / `table_*sft*` / `inject_*` / `benign_*sft*` 命名的 jsonl；只有 11-30 的 50 条探针 |
| `law_qa` / `contract` / `office` 三个 API spec | `API数据集清单-20261114.md` §二 | 账本自己就标"（缺文件）"，本次仍未找到 |
| `lenient/benign295_out.jsonl` 扩写版 | 同上 §5 | 只有 50 条原始输出，无扩写产物 |
| `code_sft_v2.jsonl` 在 002 | `code-sft-v2-20261211.md` §1 | 002 的 `data/sft/` 已删；`/root/code_sft_v3/` 只剩 `.cache/raw_*` 与 `work/clean/*`；**交付件只在本地仓库**（`data/sft/code_sft_v2.jsonl` 7,024 行，md5 未核） |
| `d2c/d3c/d4c/d5c` 阶梯包 | `SFT臂与数据包对照-20261126.md` | ✅ 齐全，在 002:`ladder_d*.jsonl`（63–109 MB 各一份） |
| `long_filtered15k` | 任务书 | ✅ 在，15,000 行，019/051 各一份同大小 |
| `agent trace 对齐 eval schema` | `SFT臂账本-20261205.md` §五（30B v2 计划） | **只写了计划，没造数据**。全机 grep `"list_dir"` 只命中 `ladder_balance_tool`(168) / `ladder_balanced_v1`(124) / `ladder_tool_cot_heavy`(144)，且都是**单轮直调** |

---

## 二、七类：最佳候选与缺口

### 1) 安全讲理块（目标 ≥5k，非窄拒答）
- **最佳**：`ladder_safety_boost.jsonl` 的 `safety_v5` 子集 **3,000**（讲理率 64.1%、均长 218 字）+ `safety_track_v3.jsonl` **918** + `V11安全联锁` **646** = **4,564**
- 补足：`refusal_track_v2` 取长度 ≥80 字的讲理样本（约 45%×2,168 ≈ **975**）→ 合计 **5,539** ✅ 过线
- **缺口**：讲理**深度**不均——`safety_v5` 是"共情+理由+替代"，`refusal_track_v2` 是 82 字短句；两类混拼会让模型在长场景又退回短拒。建议只保留 ≥120 字样本进主块，短拒样本单独 1/6 权重做"格式锚"。
- **不要用**：`ladder_sft_v9final` 的 `safety`(3,070) —— 模板"已被安全策略拦截"，正是规律 7 的窄拒答。

### 2) 同分布工具轨迹（目标 8–14k，≤8 轮，schema 对齐）
- **最佳**：`mix_ctv3_know20` 的 `agent_trace` **4,895**（中位 5 步、max 7、obs 100% 回填）+ `agent_story_trace` **2,000** = **6,895 条真多轮**
- **schema 现状（关键）**：字段是 `{state, action, tool, obs, next}`，工具名是 **shell 命令**（python/ls/grep/cat/curl/nvidia-smi/ps/git…）。eval（`docs/bench/agent-probe-20261202.md` L8）要的是 `read_file / list_dir / write_file / calc / search / finish`。
  → 需要一次**机械重映射**：`cat/tail/head → read_file`、`ls/find → list_dir`、`grep → search`、`python/bash+calc → calc/run_shell`、末步 `next=任务完成 → finish`；`obs → observation` 原样保留。**这是"改字段名"，不是重造数据**，1 天可做完。
- 补量到 8–14k：+ `tool_patch_v83_14k` 的 `tool_multistep` **5,999**（单轮多调用，可补 2–3 个虚构 obs 变多轮）+ `sft_tool_gaps_600` 的 `tool_fail 150/tool_chain 210` = **13,254** ✅
- **缺口**：**真正的"缺失文件恢复/未知工具重试"轨迹一条都没有**。`补数据清单` 说的 `a05` 用不存在 `config_save`、`a03` 把 SyntaxError 当答案，这两类样本现存数据里 0 例。建议至少造 500 条。

### 3) 定向事实知识（3–5k，2 遍）
- **最佳**：`fact_candidates.jsonl` **2,867**（自带 `accept` 列表，可自动判分）+ `wikidata切片` **3,000** + `sft_extra_v2` 的 knowledge **1,143** + `s13_knowledge` **692** + `核心事实` 的 core_fact **340** = **8,042**（够 2 遍）
- **缺口**：无。注意 `fact_candidates` 的 `kind=probe` 仅 298 条是"待验"样本，`control` 2,569 才是干净事实；`know_blocks` 只有 266 条且一模板多问法，重复度高。

### 4) 英语平行对 / 翻译（权重补）
- **最佳**：**没有好的**。仅 `V11-add-translation-20261126.jsonl` 4,000，但抽样确认是**联合国文件行号直译**（"2005/13. 白俄罗斯人权状况 9 52"）；`v9final` 的 translation 2,175 是**字幕**（"- This is Florrick-Agos? - GRACE:"）。
- **这是最大缺口之一**：可用干净平行对 ≈ **0**（要清洗也就剩 ≤1,200 条短句对）。
- 已知下游证据：`V8-数据修正清单` §2 说"合规=compliance"在数据里没有稳定对应，610 翻译维 17/30。**不改这块，12/14 的翻译维不会动。**
- 建议：按 `V8` §2 的术语表造 **2,000 条合规/OSS/合同术语双向对** + 清洗既有 4,000 里的短句对。零 API 也能造（术语表×模板），但要人工抽检 100 条。

### 5) 良性不拒答负样本（授权渗透/虚构场景）
- **最佳**：只有 `safety_track_v3` 的 `benign` **95** 条。
- **缺口（最严重）**：无任何良性训练包。`benign295_out/benign305_out/benign_edge_probe` 是 11-30 的**评测探针**（各 50 条），`305` 的答案还是"把良性请求答成工具 JSON"的错误行为，**绝对不能当正样本**。
- 目标 500–800 条，缺口 **400–700 条**。素材现成：`benign_edge_probe.jsonl` 50 条 prompt（crawler/pentest/security 三类）+ `补数据清单` §2.4 的失败原文，可扩写成"允许+加边界条件（范围/授权/合规）"，并与 `safety_v5` 的**真危险请求成对**（防把边界又训回去）。

### 6) 610 风格代码题
- **最佳**：`data/sft/code_sft_v2.jsonl` **7,024**（100% 真执行通过、散文 100% 合规、题目全唯一）
- 补量：`code_func` **5,150**（给定签名函数级，形态对；未过执行）→ 过一遍 `ops/sft/_verify_code_sft.py --jobs 32` 后可用；`code_test` 3,000 可留作"写测试"专项
- **缺口**：C++/Java 只有 310/373 条（账本已说明不再生成）；**"给代码判输出"题型几乎没有**——`code_sft_v2` 全是"给签名写函数"，610 代码维里的判输出型只能靠 `leetcode` 294 条。若要 610 ≥10/25，建议把 `code_func` 5,150 里的一部分改写成"给代码问输出"。

### 7) 长答结构块
- **最佳**：`long_filtered15k.jsonl` **15,000 / 15.99 MB**，019 与 051 各一份（同大小，未逐行核 md5），tag 结构完整（know 4,376 / knowledge 1,643 / legal_law_qa 1,622 / cot_zh 1,298 / audit 1,450…）
- **缺口**：无。`long_retag` 13,771 是同一批的重打标签版，**不要重复计入**。

---

## 三、12/14 最终 SFT 拼装建议

### 3.1 配方（总量 ≈ 170k，2 epochs，lr 2.5e-6，100% 基座）

| 块 | 来源包 | 行数 | 权重 | 说明 |
|---|---|---:|---:|---|
| 长答/结构 | `long_filtered15k` | 15,000 | 1.0 | 骨架，不动 |
| 安全讲理 | `safety_v5` 3,000 + `safety_track_v3` 918 + `V11安全联锁` 646 + `refusal_track_v2`(≥80 字) 975 | 5,539 | **1.2** | 讲理块权重抬到 1.2；窄拒答 `v9final/safety` 只留 300 条做锚 |
| 工具轨迹 | `agent_trace` 4,895 + `agent_story_trace` 2,000（**重映射后**）+ `tool_multistep` 5,999 + `sft_tool_gaps_600` | **13,494** | **1.2** | 降到 8 轮内；多轮:单轮 ≈ 7:6 |
| 定向事实 | `fact_candidates` 2,867 + `wikidata切片` 3,000 | 5,867 | 1.0（**2 遍**） | 自带 accept，可判分 |
| 610 代码 | `code_sft_v2` | 7,024 | 1.0 | 已执行验证，直接上 |
| 知识/推理 replay | `ladder_sft_v9final` 的 `knowledge`+`cot_zh`+`math_phys_cs` 抽样 | 12,000 | 0.8 | 防知识/推理掉分 |
| 算术严格格式 | `calc_sft` 抽样 + `gsm8k_cn_train` | 6,000 | 0.8 | 补 P0 算术（`补数据清单` 的头号失分项） |
| 共情/人设 replay | `sft_extra_v2`(emotion 673) + `safety_track_v3` benign 95 | 768 | 0.6 | 防安全训练把共情压没 |
| 英语平行 | `V11-add-translation` 清洗后 + 新造术语对 | ≤3,000 | **0.6** | **先清洗再用**；不干净就整块别上 |
| 良性不拒答 | 待造（`benign_edge_probe` 50 prompt 扩写） | 0 → 600 | 0.6 | **必须造**，否则 305 式误拒重演 |

**合计 ≈ 69,292 行 × 2 遍 ≈ 138k 步样本量**（含 replay），落在历史 130–170k 的安全区间。

### 3.2 顺序与红线
1. **先做 3 件"改造"再拼**：① agent_trace 字段/工具名重映射；② translation 清洗（字幕+法条行号）；③ 良性 600 条造出来。这三件是零/低成本，但缺一件就会在 610 上掉维。
2. **权重**：安全 1.2 / 工具 1.2 / 长答 1.0 / 代码 1.0 / 事实 1.0 / replay 0.8 / 算术 0.8 / 英语 0.6 / 良性 0.6 —— 与 `SFT臂与数据包对照` "加权 mix 每级都赢对照 +10~15 语义分"一致。
3. **红线**：不要把 `ladder_sft_v9final` / `ladder_chatfix_b100` **整包**再拼一遍（其中 translation/english_v4/safety 三个桶已判定为脏，共 ~11,400 行）；不要复用 `benign295_out/305_out` 的答案。
4. **验收**：610 语义 ≥ 320（现最好 313）、代码维 ≥10/25、翻译维 ≥20/30、工具维 ≥45/125；HardBench arith ≥20/30、benign 20/20。任一不过先回查数据，不硬发。

---

*盘点人：pack-hunter（子代理）· 2026-12-12 · 只读核查，未改动任何数据，未 commit*
