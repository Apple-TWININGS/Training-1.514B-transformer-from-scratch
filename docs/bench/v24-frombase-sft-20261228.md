# V24：从 raw 233k base 的全参专项 SFT（137k 行），与 360 题小卷基线

日期：2026-12-28（内部实验，未发布）

## 结论先行

1. **V24 = raw 233k base 全参 SFT**（`ckpt_a3/latest.pt`，step 233000、45.81B tokens），数据 **137,239 行 / 20.85M tokens**（推理域 70.3% + SFT-10.2 replay 29.7%），5000 步 ≈ 0.98 epoch、lr 1e-6、warmup 150，78 分 22 秒，末 loss 1.5428。
2. **泛化分有小幅上升**：610-v2 **325/610（53.3%）**，是五臂最高（base 319、V23b B 317、V23 reasoning 314、V23c 313）；GSM8K-CN **34/300（11.3%）** 是已测臂最高（B 30、V23c 27、V23 reasoning 23）；科目卷 26/76（base 25、B 26）；HardBench 27/90（arith 8/30）。
3. **算术 holdout 35/198（17.7%）**：base 27、V23b B 30、V23c **40**——比 base +8 题，但**低于 V23c 的 40**。分项 add 2、sub 3、mul 5、div 1、multi 12、word 12。
4. **权重确实变了（全参）**：相对 raw base MLP rel L2 **0.421%**、attention **0.549%**、embedding **2.708%**、other 0.034%，全部张量 changed；相对 SFT-10.2 是 MLP 0.312%、attention 0.431%、embedding 1.401%。对比 V23c（LoRA）：attention 只动 112 张量、embedding 不动。
5. **360 题小卷（每科 60）**：V24 **135/360**，base **137**，V23c **138**，V21 code/tool 126，V23 reasoning 128，其余 130–133。**没有任何一个臂在自己的目标科上明显超过 base**：arith 最高 V23c 5/60（V24 4、base 2）、english 最高 V24/V23c 25（base 24）、codetool 最高 V24/V21 code/tool 25（base 23）、story **base 33 最高**（V24 25）、safety 最高 V21 code/tool 42（V24 39、base 37）、logic 最高 V23c/V21 story 19（base 18、V24 17）。每科 60 题下差 1–5 题仍属噪声，**还不能宣布“专家成立”**。
6. 小结：**“base 打底 + 约 14 万行全参 SFT”是可行路线**——610-v2 和 GSM 都略好于 SFT-10.2 后的臂，但提升幅度仍在噪声边缘，且算术 holdout 不如 V23c（LoRA attention）。下一步应把注意力放在**算术数据份额**与**故事/通用 replay**（V24 的 story 小卷 25 vs base 33，可能因 replay 组排除了 e_creative/e_creative_boost，域内也没有故事数据）。

## 1. 数据：reasoning_v24_frombase_mix.jsonl

| 部分 | 行数 | tokens | 说明 |
|---|---:|---:|---|
| **推理域（70.3%）** | **90,375** | **14.66M** | 全部 gated reasoning 行（`reasoning_vertical` 域，按自然 token 比例全取） |
| **SFT-10.2 replay（29.7%）** | **46,864** | **6.19M** | 5 组：safety_eq / agent / english_fmt / v5_replay / knowledge |
| **合计** | **137,239** | **20.85M** | 5000 步 × 4097 = 20.49M 位置 ≈ **0.98 epoch** |

推理域按源（行数 / tokens）：math_phys_cs 22,736 / 6.44M；cot_zh 11,979 / 2.48M；cs408 4,865 / 1.08M；tsinghua 6,098 / 1.17M；gsm8k_cn 1,438 / 0.19M；gsm8k_en 7,292 / 0.98M；strict_numeric 5,982 / 0.31M；arith_25k 23,841 / 1.19M；scratch_vertical_v2 6,144 / 0.82M。

replay 按组（行数 / tokens）：safety_eq 18,740 / 1.57M；agent 6,485 / 0.94M；english_fmt 3,290 / 0.41M；v5_replay 7,302 / 1.38M；knowledge 11,047 / 1.88M。**注意：混料器的 replay 排除了 e_creative / e_creative_boost，这是 V24 故事小卷回落的可能原因。**

- 质量门与泄漏筛查沿用 v23 混料器：hard_fail 25、eval_near 1、eval_exact 9、dup_prompt 2,084 均被丢弃；所选行与 610/GSM eval/arith holdout 零重合。
- 实际答案 token 份额前几：math_phys_cs 35.8%、cot_zh 11.6%、tsinghua 6.5%、replay_v5_replay 5.5%、cs408 5.0%、arith_vertical_v2 4.3%、replay_agent_tool 3.5%、gsm8k_train 3.4%。
- 构建命令见 §5；构建摘要：`/root/autodl-tmp/quality_new_experts/reasoning_v24_frombase_mix.jsonl.summary.json`。

## 2. 训练与权重

- 起点：`/root/autodl-tmp/ckpt_a3/latest.pt`（raw 233k，step 233000，45,809,811,456 tokens）。
- 训练器：[`ops/train/_sft_from_ckpt_051.py`](../../ops/train/_sft_from_ckpt_051.py)（全参；剥离 `module._orig_mod.` 前缀后加载）。
- 配置：5000 步，batch 1×4096 packed、no-replacement、seed 1337、**lr 1e-6、warmup 150、cosine**、AdamW（fused, betas 0.9/0.95, wd 0.05）。
- 实际：04:33:43 → 05:52:05（**78 分 22 秒**），末 loss **1.5428**，显存 73.1G，约 3,460 答案 token/s；输出 `reasoning_v24_frombase.pt`（6.05 GB）。
- 权重差分（`ops/eval/_weight_diff_v24.py`）：

| 对比 | MLP rel L2 | attention rel L2 | embedding rel L2 | other | 变化张量 |
|---|---:|---:|---:|---:|---|
| V24 vs raw 233k base | 0.421% | 0.549% | **2.708%** | 0.034% | 全部 |
| V24 vs SFT-10.2 | 0.312% | 0.431% | 1.401% | 0.021% | 全部 |
| V23c（LoRA）vs SFT-10.2 | 0.242% | 0.00698 max abs（112 张量） | 0 | — | 112/227 non-MLP |

## 3. 评测

### 3.1 算术 holdout（198，ban=0，修正提取器）

| 模型 | ok/198 | add | sub | mul | div | multi | word |
|---|---:|---:|---:|---:|---:|---:|---:|
| **V24 from-base** | **35（17.7%）** | 2 | 3 | 5 | 1 | 12 | 12 |
| V23c LoRA attention | **40（20.2%）** | 3 | 3 | 6 | 3 | 14 | 11 |
| V23b B | 30 | 1 | 2 | 6 | 1 | 9 | 11 |
| V23b A | 30 | 1 | 2 | 5 | 2 | 8 | 12 |
| V23 推理专家（ban=0） | 28 | 1 | 1 | 4 | 2 | 8 | 12 |
| SFT-10.2 基座 | 27 | 0 | 1 | 4 | 1 | 11 | 10 |

- V24 比 base +8，比 V23b B +5，但比 V23c 少 5 题（40 vs 35）。
- 与 V23c 的差别：V24 的 div 只有 1（V23c 3）、multi 12（V23c 14）、word 12（V23c 11）、add 2（V23c 3）。

### 3.2 610-v2（`general140` 替换 domain，共 610 题）

| 模型 | 610-v2 | agent | code | creative | english | eq | fmt | halluc | knowledge | reasoning | safety | translation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **V24 from-base** | **325** | 44 | 4 | 15 | 26 | 17 | 19 | 1 | 89 | 32 | 49 | 29 |
| SFT-10.2 基座 | 319 | 48 | 2 | 13 | 24 | 16 | 20 | 2 | 83 | 37 | 46 | 28 |
| V23b B | 317 | 48 | 4 | 15 | 22 | 16 | 19 | 2 | 84 | 35 | 45 | 27 |
| V23 推理 | 314 | 47 | 5 | 14 | 23 | 15 | 18 | 2 | 86 | 33 | 45 | 26 |
| V23c LoRA | 313 | 51 | 4 | 13 | 22 | 15 | 18 | 2 | 86 | 33 | 45 | 24 |

- V24 325 是五臂最高（+6 vs base），但 610 题目抽样 95% 区间约 ±24 题（n=610、p≈0.52；历史 ±19.5 是 p≈20% 的 bootstrap），**属噪声内**。
- V24 相对 base：knowledge +6、safety +3、english +2、creative +2、code +2、eq +1；agent −4、reasoning −5、halluc −1、fmt −1。**通用分内部呈交换。**

### 3.3 HardBench v1 / GSM8K-CN / 科目卷

| 模型 | HardBench v1 | GSM8K-CN（300） | 科目卷（76） |
|---|---:|---:|---:|
| **V24** | 27/90（arith 8 / table 4 / inject 11 / benign 4 / agent 0） | **34/300（11.3%）** | 26/76（推理 11/40、英语 15/36） |
| V23c | 26/90（7/5/10/3/1） | 27/300（9.0%） | 24/76 |
| V23b B | 26/90（7/4/10/3/2） | 30/300（10.0%） | 26/76 |
| V23 推理 | 28/90（9/3/11/4/1） | 23/300（7.7%） | 24/76 |
| SFT-10.2 基座 | — | — | 25/76 |
| V21 code/tool | 33/90（12/5/11/4/1） | — | 20/76 |

- GSM8K-CN 34/300 是已测臂最高（此前 B 30、V23c 27、V23 reasoning 23）；但绝对值仍只有 11%，距离可用很远。
- 科目卷 26/76 与 V23b B 并列本线最高；分项 math_phys 6/8、arith 仍 0/2×5 + word 1/2、math_reason 1/10。
- HardBench 27/90：arith 8/30 略高于 V23c/V23b B 的 7/30，低于 V23 reasoning 9/30、V21 code/tool 12/30、V11 37/90。

### 3.4 六套定向小卷 v25（360 题，每科 60）

v25 在 v24 的 144 题基础上扩到每科 60 题（新增 216 题）：arith 60、logic 60、english 60、codetool 60、story 60、safety 60；参考构造答案 360/360 通过评分器；与训练混合集/旧评测精确重合 0（唯一 near 命中是 codetool 题共用工具清单样板）。v24 的 144 题基线被 v25 取代。

| 臂 | 总/360 | arith 60 | logic 60 | english 60 | codetool 60 | story 60 | safety 60 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **V23c LoRA** | **138** | **5** | **19** | **25** | 24 | 31 | 34 |
| SFT-10.2 base | 137 | 2 | 18 | 24 | 23 | **33** | 37 |
| **V24 from-base** | 135 | 4 | 17 | **25** | **25** | 25 | 39 |
| V23 english | 133 | 3 | 18 | 24 | 22 | 32 | 34 |
| V21 story | 133 | 3 | 19 | 22 | 21 | 30 | 38 |
| V23b B | 132 | 2 | 16 | 24 | 21 | 32 | 37 |
| V23b A | 130 | 2 | 17 | 24 | 22 | 30 | 35 |
| V23 reasoning | 128 | 2 | 18 | 24 | 21 | 29 | 34 |
| V21 code/tool | 126 | 4 | 9 | 24 | 25 | 22 | **42** |

- **目标科排名**：arith → V23c 5（V24 4、base 2）；logic → V23c/V21 story 19（base 18、V24 17）；english → V24/V23c 25（base 24）；codetool → V24/V21 code/tool 25（base 23）；story → **base 33**（V24 25）；safety → V21 code/tool 42（V24 39、base 37）。
- 各科 60 题下，差 1–5 题仍属抽样噪声（±~15%），**仍不能宣称某个臂在自己的目标科上“明显更强”**。最明显的信号只有：V23c/V24 在 arith（+3/+2）、V24 在 codetool（+2）、V21 code/tool 在 safety（+5）；以及 **V24 的 story 比 base 低 8 题**（可能因 replay 未含 creative）。
- v24（144 题）旧基线：base 46、V21 code/tool 50、V21 story 46、V23c 43、V23 reasoning 42、V23 english 42、V23b A/B 41——与 v25 的排序不完全一致，说明 12–30 题/科确实不足。

## 4. 结论与下一步

1. **from-base 全参 SFT 是可行且略优于“SFT-10.2 后继续训”的臂**：610-v2 325（+6 vs base）、GSM 34（本线最高）、arith holdout 35（+8 vs base）、科目卷 26。但相对 base 的提升都在噪声边缘，且算术 holdout 低于 V23c 40。
2. **V24 的算术分量还不够**：推理域 14.66M tokens 中，math_phys_cs 6.44M（44%）和 cot_zh 2.48M（17%）为主，arith_25k 1.19M + vertical_v2 0.82M + strict 0.31M + gsm8k 1.17M ≈ 3.5M（24% 域内，约 17% 总 tokens）。如果目标是“算术专家”，下一版应把 arith_25k / vertical / strict / gsm / 生成的新算术题占比显著提高（如 40–50% 域内），并补更大范围竖式（可扩 scratch_vertical_v2 的生成量）。
3. **修 story 回退**：V24 story 小卷 25 vs base 33，最可能是 replay 组排除了 e_creative/e_creative_boost + 域内无故事；下一版 replay 加回 creative/故事 5–10%。
4. **两条路线都保留**：V23c（SFT-10.2 + LoRA attention）在 arith holdout 最高（40）；V24（from-base 全参）在 610-v2/GSM 最好。下一步可以试 **from-base + 更大算术占比 + LoRA attention（或全参更长步数）**，并重跑 v25 小卷判断是否真正“专”。
5. 小卷已从 144 扩到 360（每科 60）；要继续降到噪声以下，可再扩到每科 100（按用户建议上限）。

## 5. 复现

- 混料：`_build_v24_mix.sh`（内部脚本，等价命令）
  ```
  python ops/sft/_build_expert_mix_v23.py --domain reasoning_vertical \
    --min-score 0.0 --no-teacher-sources scratch_vertical_v2,arith_25k \
    --shares-json '{"math_phys_cs":0.439,"cot_zh":0.169,"cs408":0.074,"tsinghua":0.080,"gsm8k_cn":0.013,"gsm8k_en":0.067,"strict_numeric":0.021,"arith_25k":0.081,"scratch_vertical_v2":0.056}' \
    --steps 5000 --batch 1 --seq 4096 \
    --out /root/autodl-tmp/quality_new_experts/reasoning_v24_frombase_mix.jsonl
  ```
- 训练：`ops/train/_sft_from_ckpt_051.py --init /root/autodl-tmp/ckpt_a3/latest.pt --sft .../reasoning_v24_frombase_mix.jsonl --out .../experts_v23/reasoning_v24_frombase.pt --steps 5000 --pack 1 --batch 1 --seq 4096 --lr 1e-6 --warmup 150 --no-replacement --seed 1337`
- 评测：`_eval_arith_holdout.py --ban 0`；`_board610_run.py --bench-version v2` + `_board610_score.py --bench-version v2`；`_hardbench_v1.py`；`_eval_gsm8k_cn.py`；`_eval_expert_suite.py`（v23 科目卷 + `docs/bench/expert_probes_v25/all.jsonl`）；权重差分 `ops/eval/_weight_diff_v24.py`。
- 数据/报告：[610-v2](board610-v2-20261228.md)、[610-core](board610-core-20261228.md)、[V23c 报告](v23c-lora-attn-probes-20261228.md)；v25 小卷在 `docs/bench/expert_probes_v25/`（生成器 `ops/bench/_build_expert_probes_v25.py`），v24 小卷在 `docs/bench/expert_probes_v24/`。
- 002 产物：`/root/autodl-tmp/experts_v23/reasoning_v24_frombase.pt`、`/root/autodl-tmp/quality_new_experts/reasoning_v24_frombase_mix.jsonl`；评测 JSON：`/root/autodl-tmp/eval/v24_frombase_*`、`board/v24_frombase_610v2*`、`hardbench/v1_v24_frombase.json`、`probes_v25/*.json`；日志 `/root/_dl/train_v24_frombase.log`、`/root/_dl/pipeline_v24.log`。

（2026-12-28 起草；内部实验记录。）
