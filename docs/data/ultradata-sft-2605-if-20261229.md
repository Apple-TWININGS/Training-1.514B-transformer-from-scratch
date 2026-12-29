# UltraData-SFT-2605：SFT 卡内容、数据体检与 IF 子集小消融（2026-12-29）

> 数据来源：<https://huggingface.co/datasets/openbmb/UltraData-SFT-2605>
> 关联模型：[MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B)（1.08B，Apache-2.0）
> 状态：数据已备好；**IF 小消融已出结果**（2026-12-30），见 [UltraData IF 结果](../bench/ultradata-if-20261230.md)。本文保留数据准备与设计记录。

## 0. 结论先行

- UltraData-SFT-2605 的 SFT 卡**可读、可申请**：HF 上是 `gated auto`（登录并同意分享用户名/邮箱后自动通过），许可证 **Apache-2.0**；ModelScope 同名数据集也要账号权限，不能匿名下载。
- 卡上称它是 MiniCPM5-1B-SFT 的**全套核心域 SFT 数据**：7 个配置、15,036,178 条样本（6,487,799 think + 8,548,379 no_think），原始 JSONL 约 **186.9 GB**。
- 我们抽了 IF 的 `no_think` 第 1 个分片（10,000 条）做体检：
  - 格式是标准 2 轮 `messages`（user / assistant），可映射到项目的 `prompt` / `answer`；
  - **答案长度适配 4K**：答案 token 中位 142、p90 414；但存在少量几 MB 的退化答案；
  - 过滤后保留 **9,308 条 / 2.33M token**（删 662 个重复 prompt、15 条 token 级退化、12 条超 8,000 字符、3 条超 2,048 token）；
  - 与 **610-v3、IFEval-541、CMMLU-11,582、GSM8K-1,319、ASDiv-500、DeepMind-500** 做归一化精确匹配 + 8-gram 包含率 ≥0.90 的近似匹配：**0 命中**（IF 分片）。
- 第一轮小消融锁定 **IF**（与最弱外部分项 IFEval-150 strict 11.33% 直接对应）：
  - 两个臂都从 **SFT-10.2 final** 起，各 30,000 行、1,200 步、lr 3e-7、packed 1×4096；
  - **control** = 30,000 行 SFT-10.2 replay；
  - **arm** = 20,692 行 replay + 9,308 行 UltraData IF no_think（IF 占 **40.7% answer token**）；
  - 评测：610-v3 规则、CMMLU-150、IFEval-150 strict/loose、GSM8K-100；另补 SFT-10.2 final 的同口径小卷基线。
- 重要限制：**没有审核 IF 答案是否真的满足指令**，只做了结构/长度/退化过滤；IF 分片约 98.4% 是英文 prompt，对中文优先的模型可能带来漂移；只用了 1/20 的 IF 分片；数学/知识/中文通用分片仅做了原始统计，未进入第一轮。**这些结果不能直接证明数据“好”或“坏”。**

## 1. 访问与许可

| 项目 | 情况 |
|---|---|
| HF 路径 | `openbmb/UltraData-SFT-2605` |
| 许可 | Apache-2.0（HF 卡片与 LICENSE；发布稿称模型权重、训练数据、部署方案开源） |
| 访问 | `gated auto`：需 HF 登录 + 同意向 OpenBMB 分享用户名/邮箱；自动通过。匿名 API（含 datasets-server）返回 401 |
| ModelScope | `OpenBMB/UltraData-SFT-2605` 存在，但 `resolve` 返回无权限访问；同样受控 |
| 本地访问 | 浏览器已登录并有权限；用只读 token 下载 5 个分片；token 仅存于系统临时目录，**用完已删除**，未入仓库、未入日志、未打印 |
| 下载位置 | 本地 `.cache/ultradata_sft2605/raw/`（未提交）；002 `/root/autodl-tmp/ultradata_sft2605/` |

## 2. SFT 卡内容（摘要，不替代原文）

卡上原文：UltraData-SFT-2605 是 MiniCPM5-1B-SFT 后训练使用的核心域 SFT 全量数据，也是 UltraData L0–L4 分级数据管理框架中 L3 精炼数据的代表；覆盖 math、code、knowledge、instruction following 等核心域，包含 15M+ Deep Thinking 与 Non-thinking 训练样本。

### 2.1 能力覆盖与规模

| 配置（domain） | think | no_think | 合计 |
|---|---:|---:|---:|
| Math | 2,499,830 | 2,999,644 | 5,499,474 |
| Code | 2,788,465 | 3,000,000 | 5,788,465 |
| Knowledge | 499,667 | 800,000 | 1,299,667 |
| Chinese-general | 499,954 | 500,000 | 999,954 |
| IF | 199,883 | 199,991 | 399,874 |
| Multi-lang-Math | — | 549,230 | 549,230 |
| Multi-lang-Knowledge | — | 499,514 | 499,514 |
| **合计** | **6,487,799** | **8,548,379** | **15,036,178** |

- 7 个配置；多语言只有 `no_think`。think / no_think 是同一域内的两个 split（没有 chat template 式的 `<think>` 标签要求；具体训练模板卡上未规定）。
- 原始 JSONL 文件量（按文件树，约数）：`no_think` 48.9 GB + `think` 137.9 GB ≈ **186.9 GB**；文件数约 1,200+（含大量分片）。**不适合全量下载**。
- 卡上把 Deep Thinking 定义为推理/规划/验证，Non-thinking 定义为快速直接回答；但我们看到的 IF 两个 split 回答长度中位接近（见 §3），不能只凭 split 名判断。

### 2.2 卡上声明的数据管线（未独立验证）

1. 开源数据校验与 query 过滤（训练价值、意图清晰、覆盖、难度、去模板化）；
2. 内部 query 构造（知识按考纲/考点，IF 按原子指令，自演化/增强）；
3. 高质量预训练格式 L3 数据过滤（教科书/Wiki 风格，按结构完整性、信息密度、可学习性）；
4. 答案质量过滤（正确性、表达清晰、格式；think 额外检查推理是否真的帮助分解/验证，而非堆砌空话）；
5. 单数据验证：70% 候选数据 + 30% IF 数据混训，默认 3 epoch、预算上限 20B token，按评测选 epoch/角色；
6. benchmark 去污染。

> 口径提醒：MiniCPM5-1B 模型卡称后训练使用了 **200B token deep-thinking SFT + 200B token hybrid-thinking SFT**；数据集卡释放的是 **15.0M 条样本**。这可能是多 epoch、更大内部池，或口径不同；两个数字不能直接等同。我们只验证了“释放的数据长什么样”，**没有**复现其训练配比或能力结论。

### 2.3 我们初步看到的格式

- 每行字段：`uid`、`messages`（通常 2 条：user / assistant）、`source`、`domain`、`think_type`。
- IF 分片：10,000 行全部 2 轮；0 空答案；`source` 在抽样分片里全部为 `UltraData-sft-2605`；CJK prompt 约 1.6%。
- 其他分片：
  - `no_think/Knowledge`：10,000 行中 502 行不是 2 轮（需过滤或多轮处理）；其余答案 token 中位 290；
  - `no_think/Math`：10,000 行中 994 行答案超过 20,000 字符；非超长行里 546 行总 token >4096；答案 token 中位 819、p90 2,835。**4K 模型不适合直接全用**；
  - `no_think/Chinese-general`：10,000 行全 2 轮，token 中位 361、p99 1,306；无 >4096。

## 3. 原始分片体检（我们的 65k tokenizer 实测）

| 文件 | 行数 | 2 轮 | 空答案 | >4096 token | 答案 token p50/p90/p99 | 备注 |
|---|---:|---:|---:|---:|---|---|
| `IF_no_think_part-01-of-20` | 10,000 | 10,000 | 0 | 2（非超长行） | 142 / 414 / 1,013 | 6 行 >20k 字符；最大一行 5,060,244 字符（退化重复） |
| `IF_think_part-01-of-20` | 10,000 | 10,000 | 0 | 2 | 123 / 431 / 879 | 没有 >20k 字符；但本轮未使用 |
| `Math_no_think_part-001-of-300` | 10,000 | 10,000 | 0 | 546 | 819 / 2,835 / 7,573 | 994 行 >20k 字符；太长 |
| `Knowledge_no_think_part-01-of-80` | 10,000 | 9,498 | 0 | 0 | 290 / 550 / 778 | 502 行非 2 轮 |
| `Chinese-general_no_think_part-01-of-50` | 10,000 | 10,000 | 0 | 0 | 286 / 506 / 987 | 中文；本轮未用 |

**质量警告**：IF 分片里有明显的过约束退化样本，例如「What is the official language of Egypt? 至少 35 个代词」→ 答案反复 “It is it. It is it. …”；也有要求每词一行/重复词导致的长重复。它们不是正常的 IF 示范，必须过滤；但**仍可能有语义错误但格式正常的答案**，本轮没有用模型逐条核验。

## 4. 第一轮子集：IF no_think（9,308 条）

- 来源：`data/no_think/IF/IF_no_think_part-01-of-20.jsonl`（18,409,456 bytes；单分片，不是全量随机抽样）。
- 过滤（CLI 可调，脚本 `ops/sft/_build_ultradata_if_subset.py`）：
  - 恰好 user + assistant 两条且非空；
  - 按空白/大小写归一化 prompt 去重（保留先出现的）；
  - 答案 ≤ 8,000 字符；
  - 答案 ≤ 2,048 token，prompt+answer+EOS ≤ 4,096 token（65k tokenizer）；
  - 退化：答案 ≥ 50 token 时唯一 token 比例 < 0.15，或连续相同 token 运行 ≥ 16；
  - 评测集筛查：归一化精确匹配 + 字符 8-gram 包含率 ≥ 0.90（对训练 prompt 侧）。
- 结果：**9,308 行 / 2,328,389 token（含 EOS）**，CJK prompt 149 条。删除计数：重复 prompt 662、退化 15、超字符 12、超答案 token 3、超总 token 0、评测重叠 0。
- 产物：`.cache/ultradata_sft2605/ultradata_if_no_think_clean.jsonl`，sha256 `f90c5b377664facc3a0aad80b6344cdcedee8767dd9858beb59e6f79666c16c9`；002 同步到 `/root/autodl-tmp/ultradata_sft2605/`。
- 评测重叠检查范围：610-v3 = v3 去 agent 285 + tool 125 + supp 去 domain 60 + general140_v25 140；外部 IFEval-541、CMMLU-11,582、GSM8K-1,319、ASDiv-500、DeepMind-500。**该分片 0 exact / 0 near**。没有检查 BFCL；也没有检查其他数据分片。

> 注意：这次只针对 **IF no_think 的一个分片**；对全量 15M 数据或其它域不能外推。过滤规则是保守启发式，不是语义正确性判定。

## 5. 小规模消融设计（已排队）

### 5.1 两臂

两臂都从 `/root/autodl-tmp/ckpt_sft_v102_full.pt`（SFT-10.2 final）出发，训练设置与 V38 SFT 臂一致：

| | control | arm（UltraData-IF） |
|---|---|---|
| 行数 | 30,000 | 30,000 |
| replay 行 | 30,000 | 20,692 |
| UltraData IF 行 | 0 | 9,308 |
| 总 positions | 5,162,679 | 5,877,607 |
| answer tokens | 3,837,227 | 4,438,265 |
| IF answer token 占比 | 0% | **40.68%** |
| 训练 | 1,200 步 · batch 1 · seq 4,096 · pack · lr 3e-7 · warmup 80 · seed 1337 | 同左 |

- replay：SFT-10.2 full mix（307,680 行，sha 见 `/root/autodl-tmp/sft_v20/sft10_2_full_mix_v1.jsonl`），固定 seed 20261229 随机抽 30,000 行；arm 使用同一次抽样的前 20,692 行（即 control 的 replay 子集）+ 全部 IF。
- 同 30k 行、同 1,200 步；**不是严格 token 匹配**：arm 的 answer token 多 15.7%。
- 由 V38_multitask 实测（30k 行、1,200 步、同设置，约 19 分钟/臂）估计，每臂训练约 20 分钟。
- 产物：`/root/autodl-tmp/quality_new_experts/ultradata_if_control_mix.jsonl` / `..._arm_mix.jsonl`、`ultradata_if_mix_stats.json`；训练权重 `ultradata_if_control.pt` / `ultradata_if_arm.pt`（各约 6.05GB）。mix sha 见 stats。
- 脚本：`ops/sft/_build_ultradata_if_mix.py`、`ops/eval/_ultradata_if_ablation_queue.sh`。

### 5.2 评测（同口径）

1. **610-v3 规则分**：`_board610_run.py --bench-version v3` + `_board610_score.py`（v3 = 470 core + general140_v25）；不做语义判（当前无 key）。
2. **外部小卷**：CMMLU-150（0-shot A–D）、IFEval-150（官方 strict/loose，原始 prompt、无 chat template）、GSM8K-100（`问：…\n答：`，last-number 抽取，max_new=200）。
3. 另补 **SFT-10.2 final** 的 CMMLU-150 / IFEval-150 / GSM8K-100 基线（它已有的 610-v3=333 可直接用）。
4. 不做：BFCL、IFEval 全量 541、思考长度/平均 token 分析（本轮）；如 IF 有信号再加。

### 5.3 排队与当前状态

- 2026-12-29 20:24 已启动 waiter；它等待 `_full_external_4h.sh`、`_longbudget_gsm_queue.sh`、`_arith_external_queue.sh` 三个队列全部结束，才跑消融（单 GPU，不并发）。
- 当前 4h 队列因 **IFEval 全量 541 约 6–9 秒/题**而明显拉长：v28_replace 的 IFEval 于 20:19 开始，约 21:15 后才结束，随后还有 soup_all 的 BFCL/CMMLU/GSM/IFEval；**该队列本身预计要到 23:30 左右**。之后还有 longbudget、arith，再之后才是本消融。
- 因此**消融结果预计在凌晨**。如需优先拿本消融结果，可以把 waiter 改为只等 4h 队列（即插到 longbudget/arith 之前），但会推迟那两项；尚未调整顺序。
- 日志：`/root/_dl/ultradata_if_ablation.log`；训练日志 `/root/_dl/train_ultradata_if_{control,arm}.log`；评测输出 `/root/autodl-tmp/eval/ultradata_if/`、`/root/autodl-tmp/eval/board/`。

## 6. 判读时要注意

- **看 control**：若 arm 相对 control 提升（尤其 IFEval-150），才说明这 9,308 条有增量；对 SFT-10.2 final 的直接差则会混入额外 1,200 步训练。
- **看退化**：IF 数据约 98.4% 英文。若 CMMLU-150 或 610 中文项明显掉、英文 IFEval 只小幅升，可能是语言/域漂移而非“更好”。
- **小样本噪声**：IFEval-150 / CMMLU-150 / GSM8K-100 都是小卷，±几题就会动百分比；不宣称显著性。610-v3 用规则分，未见语义判的严格口径。
- **仅 IF no_think**：不代表 think、Math、Knowledge、Chinese-general；也只有一个分片。若 IF 有信号，下一步再扩分片/测 think/Math；若无，先停。
- **答案未语义核验**：过滤只保证格式、长度、非退化、评测无重叠；数据正确性与指令满足度仍是未知。

## 7. 复现

```bash
# 本地：过滤 IF shard（需先有 raw 分片）
python ops/sft/_build_ultradata_if_subset.py

# 002：构建 control / arm mix（需先上传 clean 子集）
/root/miniconda3/bin/python -u ops/sft/_build_ultradata_if_mix.py \
  --ultradata /root/autodl-tmp/ultradata_sft2605/ultradata_if_no_think_clean.jsonl

# 002：排队后运行（或手动直接 bash 该脚本）
nohup bash ops/eval/_ultradata_if_ablation_queue.sh >/dev/null 2>&1 < /dev/null &
```

原始数据下载（token 不入库）：

```bash
HF_TOKEN=<read-token> python - <<'PY'
import urllib.request, pathlib
rel = "data/no_think/IF/IF_no_think_part-01-of-20.jsonl"
url = "https://huggingface.co/datasets/openbmb/UltraData-SFT-2605/resolve/main/" + rel
req = urllib.request.Request(url, headers={"Authorization": "Bearer " + __import__("os").environ["HF_TOKEN"]})
pathlib.Path(".cache/ultradata_sft2605/raw").mkdir(parents=True, exist_ok=True)
with urllib.request.urlopen(req) as r, open(".cache/ultradata_sft2605/raw/" + rel.split("/")[-1], "wb") as f:
    f.write(r.read())
PY
```
