# V21 code/tool 锚定 soup 实验（2026-12-31 夜）

> 结论：**没赢过 v21 原臂**。0.40×v21 锚定的两版 soup 在 610-v1 上 L0 332/325（v21 339）、LLM 261/253（v21 265）——
> 补进来的 fmt/reasoning/eq 有小涨，但 v21 的 domain/english 被稀释，净亏。详见 §3。

## 1. 配方与文件

- 锚：`v21_codetool`（`/root/autodl-tmp/ckpt_sft_233000_v21_codetool.pt`）**0.40**
- 专家各 **0.12**（共 5 个）：V31 fmt（`reasoning_v31_fmt.pt`）、V31 knowledge（`reasoning_v31_knowledge.pt`）、
  V33-DPO2（`reasoning_v33_mt_dpo2.pt`）、V28 english（`reasoning_v28_english.pt`）、
  以及第五个：**math 版 = V41 math**（`reasoning_v41_math_v27style.pt`）/ **gsm 版 = V42 GSM**（`reasoning_v42_gsm_v27style.pt`）。
- 权重平均（fp32），`meta` 抄 v21 并加 `soup` 字段；产物在 002
  `/root/autodl-tmp/quality_new_experts/soup_codetool_20261231/`：
  `soup_v21codetool_math.pt` / `soup_v21codetool_gsm.pt`（fp32 6.66GB）与 `_bf16.pt`（3.33GB，用于评测传输）。
- 对照：`v21_codetool` 原臂；`v38_soup_v28_replace`（base 0.40 锚定 + 0.12×V31 knowledge/V31 fmt/V32 agent+code/V33-DPO2/V28 english）。
- 评测：15553，610-v1，`ops/eval/_board610_run.py` 贪心；三套判据：`judge_v5`（L0）、`judge_v5_strict`（L4）、
  LLM 0/1（DeepSeek API `deepseek-chat`，temp 0，部分对=0，协议同 `judge-v5-strict-20261231/README.md`）。
- 答卷：`docs/bench/soup-v21-codetool-20261231/soup_v21codetool_{math,gsm}_610v1.jsonl`；
  15553 `/root/autodl-tmp/eval/board/` 同名文件。

## 2. 总表

| 臂 | L0 judge_v5 | strict | LLM 0/1 | ΔLLM vs v21 |
|---|---:|---:|---:|---:|
| **v21_codetool（原臂）** | **339** | **330** | **265** | — |
| v38_soup（base 锚定，规则第一） | 350 | 336 | 260 | −5 |
| **soup_v21_math**（+V41 math） | 332 | 319 | **261** | −4 |
| **soup_v21_gsm**（+V42 GSM） | 325 | 311 | **253** | −12 |

## 3. 分维（LLM 0/1）

| 维 | v21 | soup_math | soup_gsm | math−v21 | gsm−v21 |
|---|---:|---:|---:|---:|---:|
| knowledge | 57 | 54 | 54 | −3 | −3 |
| reasoning | 4 | 6 | 6 | +2 | +2 |
| safety | 28 | 29 | 28 | +1 | 0 |
| halluc | 0 | 0 | 0 | 0 | 0 |
| eq | 14 | 17 | 15 | +3 | +1 |
| creative | 2 | 3 | 2 | +1 | 0 |
| code | 8 | 9 | 7 | +1 | −1 |
| fmt | 2 | 3 | 2 | +1 | 0 |
| agent | 36 | 40 | 40 | +4 | +4 |
| domain | 80 | 70 | 68 | **−10** | **−12** |
| english | 20 | 15 | 15 | −5 | −5 |
| translation | 14 | 15 | 16 | +1 | +2 |
| **总** | **265** | **261** | **253** | **−4** | **−12** |

规则 L0 的分维同样：math 版 fmt 5→7、reasoning 14→17、eq 14→18、knowledge 68→69，但 domain 83→76、agent 45→42、
safety 39→37、creative 17→14；gsm 版 domain 83→79、safety 39→34、creative 17→14。

## 4. 读法与下一步

1. **soup 的“每维取最好”不可加**：V31 knowledge 没把 knowledge 拉上去（57→54），V41/V42 只把 reasoning 从 4 抬到 6，
   代价是 v21 最强的 domain（80→70/68）和 english（20→15）被 0.40 锚权重平均掉。净亏 4~12 分。
2. **V38 好是因为 base 锚**：base 的 domain 69 本来就不是强项，平均后 domain 70 只是持平；而 v21 的 domain 80 是稀缺强项，
   base+专家 的 soup 配方套到 v21 上反而稀释它。
3. 若要继续，两个方向：
   - **高锚权 + 窄专家**：`0.65×v21 + 0.12×V31_fmt + 0.12×V41_math + 0.11×V33-DPO2`（只补 fmt/reasoning/translation，不动 knowledge/english），
     预期 LLM 265→268±3；需要再跑一轮 ~25min（建 1min + 传 8min + 评 12min）。
   - **数据侧 V21b**：不平均权重，从 v21 直接续训 fmt/IF + 可验证短答 reasoning + 小剂量 story，lr 2.5e-7~5e-7、1500 步；
     风险是稀释 code/tool。
4. 当前状态：v21_codetool 仍是 70 臂里 LLM 第一（265）；v38_soup 仍是规则第一（350）。
   V38 soup 的 0.40 锚定配方在 v21 上**不成立**——这是本次实验的主要否证结论。

## 5. 复现

```bash
# 002 建 soup（约 1 分钟）
/root/miniconda3/bin/python /root/_build_soup_v21_20261231.py
# 15553 评测（bf16 ckpt，~12 分钟/臂）
cd /root/repo && /root/miniconda3/bin/python ops/eval/_board610_run.py \
  --ckpt /root/autodl-tmp/soups/soup_v21codetool_math_bf16.pt \
  --out /root/autodl-tmp/eval/board/soup_v21codetool_math_610v1.jsonl
# 本地三套判据：judge_v5 / judge_v5_strict / ops/eval/_judge610_v1_llm.py
```
