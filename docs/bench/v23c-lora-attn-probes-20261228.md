# V23c：SFT-10.2 起点 + MLP+LoRA attention；6 套定向小卷与 610-v2

日期：2026-12-28（内部实验，未发布）

## 结论先行

1. **LoRA attention 让 attention 真的动起来了**：从 SFT-10.2 起，MLP 全训 + 28 层 attention 的 q/k/v/o 各挂 rank-8 LoRA（3,354,624 参数），1500 步后 MLP rel L2 0.242%，**112 个 attention 张量发生变化**（227 个 non-MLP 里），其余（embedding/norm）仍冻。之前的 MLP-only 臂 attention 变化全是 0。
2. **算术 holdout 第一次明显提升**：ban=0 下 **40/198（20.2%）**，对比基座 27/198、V23b A/B 30/198、V23 推理专家 28/198（ban=0）、竖式补课臂 21/198。分项 add 3、sub 3、mul 6、div 3、multi 14、word 11；multi 从 B 的 9 升到 14。
3. **但通用没涨、且有交换**：610-v2 **313/610**，vs base **319**、V23b B **317**、V23 推理 **314**；分维 agent 48→51、knowledge 83→86、code 2→4，但 reasoning 37→33、translation 28→24、english 24→22、fmt 20→18。HardBench 26/90（arith 7/30，未超 V23 推理 28/90、V21 code/tool 33/90）；GSM8K-CN 27/300（B 30、V23 推理 23）；科目卷 24/76（base 25、B 26）。**算术专项有信号，通用代价在噪声范围内，整体还不能算一个“更强的专家”。**
4. **6 套定向小卷（144 题）**：V23c 43/144，base 46/144；V21 code/tool 50、V21 story 46、V23 reasoning/english 42、V23b A/B 41。**没有一个旧“专家”在自己的目标小卷上明显超过 base**：V23 reasoning arith 1/30（base 1）、V23 english 10/30（base 10）、V21 code/tool codetool 8/24（base 9）、V21 story story 5/12（base 4）、V23c arith 3/30（base 1）。小卷每科只有 12–30 题，差 2–3 题就是噪声 → **下一版每科扩到 60–100 题**。
5. **方向判断**：V23c 证明“SFT 后 + attention LoRA”能改动行为并带来算术 holdout 增益，但不足以同时守住通用；对**独立专家**，按用户建议改走 **raw 233k base + 约 13–17 万行全参专项 SFT（V24）**，历史最强专项单模型（V21 code/tool 339、V11 HardBench 37）正来自这条线。

## 1. 训练

- 起点：`/root/autodl-tmp/ckpt_sft_v102_full.pt`（SFT-10.2 final）。
- 数据：`reasoning_vertical_mix_v23b.jsonl`（43,927 行 / 5.41M tokens；domain 70% / replay 30%；扩展竖式 v2 占域内 22%、总 tokens 15.4%；1500 步约 1.14 epoch）。
- 训练器：`ops/train/_sft_lora_attn.py`（从 `_sft_mlp_only.py` 派生）。冻结 embedding / RMSNorm / QK-norm 与 attention 基座权重；训练 MLP 全部 w1/w2/w3 + attention 的 LoRA。
  - LoRA：q/k/v/o 全部 28 层、**r=8、alpha=16、B 初始化为 0、lr 1e-4、weight_decay 0**；MLP lr 2e-6，warmup 50、cosine。
  - trainable **994,258,944 / 1,516,982,400（65.5%）**：MLP 990,904,320（84 张量）+ LoRA **3,354,624（224 张量）**。
- 实际：1500 步，batch 1×4096 packed、no-replacement、seed 1337；03:02:48 → 03:26:30（**23 分 42 秒**），末 loss **1.2647**，显存 65.5G，约 3,300 答案 token/s。合并 checkpoint 6.05G，另存 LoRA 适配器 13M。
- 权重差分（vs SFT-10.2）：MLP rel L2 **0.2421%**（max abs 0.00050）；non-MLP 227 张量中 **112 个变化**（全部 28 层 × q/k/v/o，max abs 0.00698），embedding/norm 未变。

## 2. 评测

### 2.1 算术 holdout（198 题，ban=0，修正提取器）

| 模型 | ok/198 | add | sub | mul | div | multi | word |
|---|---:|---:|---:|---:|---:|---:|---:|
| **V23c LoRA attention** | **40（20.2%）** | 3 | 3 | 6 | 3 | **14** | 11 |
| V23b A（原推理集 lr2e-6） | 30 | 1 | 2 | 5 | 2 | 8 | 12 |
| V23b B（扩展竖式混入） | 30 | 1 | 2 | 6 | 1 | 9 | 11 |
| V23 推理专家（ban=0） | 28 | 1 | 1 | 4 | 2 | 8 | 12 |
| SFT-10.2 基座 | 27 | 0 | 1 | 4 | 1 | 11 | 10 |
| V21 code/tool | 28 | 1 | 3 | 4 | 1 | 11 | 8 |
| V23 竖式补课臂 | 21 | 7 | 0 | 1 | 0 | 4 | 9 |

- 比基座 +13 题、比 V23b B +10 题；各分项均有上升，尤其是 multi 14/33（base 11、B 9）。仍只有 20.2%，离“会用”很远。

### 2.2 610-v2（详见 [610-v2 报告](board610-v2-20261228.md)）

| 模型 | 610-v2 | agent | code | creative | english | eq | fmt | halluc | knowledge | reasoning | safety | translation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT-10.2 基座 | **319** | 48 | 2 | 13 | 24 | 16 | 20 | 2 | 83 | 37 | 46 | 28 |
| V23b B | 317 | 48 | 4 | 15 | 22 | 16 | 19 | 2 | 84 | 35 | 45 | 27 |
| V23 推理 | 314 | 47 | 5 | 14 | 23 | 15 | 18 | 2 | 86 | 33 | 45 | 26 |
| **V23c** | **313** | 51 | 4 | 13 | 22 | 15 | 18 | 2 | 86 | 33 | 45 | 24 |

### 2.3 HardBench v1 / GSM8K-CN / 科目卷

| 模型 | HardBench v1 | GSM8K-CN（300） | 科目卷（76） |
|---|---:|---:|---:|
| **V23c** | 26/90（arith 7 / table 5 / inject 10 / benign 3 / agent 1） | 27/300（9.0%） | 24/76（推理 9/40、英语 15/36） |
| V23b B | 26/90（7/4/10/3/2） | 30/300（10.0%） | 26/76 |
| V23 推理 | 28/90（9/3/11/4/1） | 23/300（7.7%） | 24/76 |
| SFT-10.2 基座 | — | — | 25/76 |
| V21 code/tool | 33/90（12/5/11/4/1） | — | 20/76 |

### 2.4 六套定向小卷基线（144 题）

| 臂 | 总 | arith 30 | logic 24 | english 30 | codetool 24 | story 12 | safety 24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **base SFT-10.2** | 46 | 1 | 5 | 10 | 9 | 4 | 17 |
| V21 code/tool | **50** | 3 | 3 | 12 | 8 | 3 | **21** |
| V21 story | 46 | 2 | 4 | 11 | 7 | 5 | 17 |
| **V23c LoRA** | 43 | **3** | 4 | 11 | 7 | 4 | 14 |
| V23 reasoning | 42 | 1 | 4 | 10 | 7 | 5 | 15 |
| V23 english | 42 | 2 | 3 | 10 | 8 | 4 | 15 |
| V23b A | 41 | 1 | 4 | 11 | 7 | 3 | 15 |
| V23b B | 41 | 1 | 3 | 10 | 7 | 4 | 16 |

- 每科只有 12–30 题，差 2–3 题都在噪声内；**没看到任何专家在自己的目标科上明显超过 base**（V23c arith 3 vs 1 是唯一小正向）。
- 小卷是**定向诊断**不是正式成绩：arith 以 4–5 位、3×3、多步为主（比 holdout 更难），story 只做长度/关键词/不误拒的表面检查，需人工阅读。
- 需扩题：**每科（或组合）60–100 题**，降低噪声后再判断“专家是否真的专”。

## 3. 结论与下一步

1. **V23c 的算术 holdout 提升是这条线第一个明确信号**（40 vs 27–30），且 weights 显示 attention 确实改变——冻结 attention 的 MLP-only 路线不是唯一解。但它没有带来 610-v2 / HardBench / GSM / 科目卷的普遍提升，通用维度还有小幅交换（reasoning/translation/english 下降）。
2. **对独立专家，改走 raw 233k base + 约 13–17 万行全参专项 SFT（V24）**：`ckpt_a3/latest.pt`（step 233,000、45.8B tokens）起，数据约为全部推理域 92k 行 + 30% tokens 的 SFT-10.2 replay（合计 13–17 万行），lr ~1e-6、warmup 100–200、batch 2×2048 或 1×4096、1–1.5 epoch；历史 V20/V21/V11/V5 clean 的强专项单模型都出自 base 全参 SFT。
3. 若继续共享 attention 的 MoE 路线：V23c 表明**每专家挂 LoRA attention** 比只动 MLP 更有希望；下一步可试更长步数/更高 LoRA rank、或在 B 混合集里降低对 reasoning/translation 的挤压（多放通用 replay）。
4. **小卷扩容**：6 科各扩到 60–100 题，再做“旧臂目标科是否高于 base”的判断；当前 12–30 题/科结论不可靠。
5. 610-v2 还需要更多老臂（V21 code/tool、V21 story、V5 clean、V23b A、V23 英语等）补跑；当前只有四臂。

## 4. 复现

- 训练器：`ops/train/_sft_lora_attn.py`；命令见 `.cache/new_expert_work/` 的历史 pipeline 或 002 `/root/_dl/train_v23c_lora_attn.log`（参数：`--init ckpt_sft_v102_full.pt --sft reasoning_vertical_mix_v23b.jsonl --steps 1500 --lr 2e-6 --warmup 50 --lora-r 8 --lora-alpha 16 --lora-lr 1e-4 --lora-targets wq,wk,wv,wo`）。
- 评测：`ops/eval/_eval_arith_holdout.py --ban 0`；`_board610_run.py --bench-version v2` + `_board610_score.py --bench-version v2`；`_hardbench_v1.py`；`_eval_gsm8k_cn.py`；`_eval_expert_suite.py`（v23 科目卷 + `docs/bench/expert_probes_v24/all.jsonl`）。
- 探针与 610-v2 数据：`docs/bench/expert_probes_v24/`、`docs/bench/general140_v24.jsonl`；报告：[610-core](board610-core-20261228.md)、[610-v2](board610-v2-20261228.md)。
- 002 产物：`/root/autodl-tmp/experts_v23/reasoning_lora_attn_v23c.pt`（6.05G）+ `.lora.pt`（13M）；结果 JSON：`/root/autodl-tmp/eval/v23c_lora_attn_*.json`、`board/v23c_lora_attn_610v2*`、`hardbench/v1_v23c_lora_attn.json`、`probes_v24/*.json`；日志 `/root/_dl/train_v23c_lora_attn.log`、`/root/_dl/pipeline_v23c.log`、`/root/_dl/pipeline_v2base.log`。

（2026-12-28 起草；内部实验记录。）
