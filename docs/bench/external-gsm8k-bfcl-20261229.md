# 外部基准小卷 Panel B：GSM8K-100 / BFCL-100（2026-12-29）

> 口径：官方公开基准的**固定小样本子集**（非自造题）。与 [Panel A（CMMLU-150 / IFEval-150）](external-cmmlu-ifeval-20261229.md) 同批模型、同一 GPU（002 A800 80GB）；100 题子集只作绝对水平参考，不作 soup 细粒度选型的显著性依据。2026-12-29 晚追加 V38 soup_v28_replace（4 个模型）。

## 0. 摘要

| 模型 | GSM8K-100 | BFCL-100（simple） | BFCL parse_ok | BFCL 函数名匹配 | BFCL strict_exact |
|---|---:|---:|---:|---:|---:|
| base SFT-10.2 | 11/100 = **11.0%** | 61/100 = **61.0%** | 88 | 86 | 57 |
| V37 soup_all | 21/100 = **21.0%** | 69/100 = **69.0%** | 96 | 96 | 66 |
| V38 soup_v32_20_v28（V32 .20、V28 .10） | 21/100 = **21.0%** | 70/100 = **70.0%** | 96 | 96 | 66 |
| V38 soup_v28_replace（V28 替换 V34，同 0.12 权重） | 22/100 = **22.0%** | 69/100 = **69.0%** | 96 | 96 | 66 |

- **BFCL-100 比 Panel A 有区分度**：三个 soup 都高于 base（+8 / +9 / +8 题），同时 JSON 可解析率 88→96、函数名匹配 86→96；高 V32+V28 70 最高，soup_all 与 v28_replace 并列 69，parse/函数名完全相同。
- **GSM8K-100 仍偏低**：base 11%，soup_all 与高 V32+V28 均 21%，v28_replace 22%（比 base +11 题，约 2 倍），100 题绝对水平仍弱。
- 不做显著性宣称；不据此改选主候选（内部 610-v3 当前点估计最好仍是 V38 soup_v28_replace 351；soup_all 350；高 V32+V28 350 但 general140_v25 低 1）。

## 1. 数据（官方题，未改写）

- **GSM8K-100**：[gsm8k_100.jsonl](external_small/gsm8k_100.jsonl)，官方 test 前 100 条（`source_sha256 3730d312…c39d14`）。运行脚本 [ops/eval/_external_gsm_run.py](../../ops/eval/_external_gsm_run.py)。
- **BFCL-100**：[bfcl_100_ids.json](external_small/bfcl_100_ids.json)，BFCL v3 simple 官方前 100（`simple_0`–`simple_99`，`source_sha256 fbc37b2a…b83158`）。数据远端 `/root/autodl-tmp/external_mbpp_bfcl/data/BFCL_v3_simple.json` + `possible_answer_BFCL_v3_simple.json`。运行/评分 [ops/eval/_mbpp_bfcl_ext.py](../../ops/eval/_mbpp_bfcl_ext.py) + [_mbpp_bfcl_scoring.py](../../ops/eval/_mbpp_bfcl_scoring.py)。
- 抽样与 manifest 见 [external_small/manifest.json](external_small/manifest.json)（seed 20261229）。

## 2. 协议

- 机器 002（A800 80GB，独占）；加载器 `ops/eval/_eval610.py` `build(ckpt)`；tokenizer `/root/autodl-tmp/tokenizer65k/tokenizer.json`；EOS=1；greedy argmax、单样本、无 chat template、**bf16**。
- 四个 checkpoint 同 Panel A：`ckpt_sft_v102_full.pt`、`v37_merge/v37_soup_all.pt`、`v38_merge/v38_soup_v32_20_v28.pt`、`v38_merge/v38_soup_v28_replace.pt`。
- **GSM8K**：prompt `"问：" + question + "\n答："`（项目早期 V15 GSM8K runner 同一提示）；`max_new=200`；预测取回答中**最后一个数字**，gold 取 `####` 后的数字，数值比较；无 CoT/few-shot 示范，未用计算器/工具。
- **BFCL**：项目既有 BFCL plain 提示（要求只输出一个 JSON 工具调用 `{"tool": "<函数名>", "args": {...}}`，未用官方 native tool-call 格式）；`max_new=160`；评分用移植的官方 `simple_function_checker`（AST/值归一化，含 possible_answer 的 ground truth）。`parse_ok` = JSON 可解析；`func_name_match` = 函数名正确；`ok` = 官方 simple checker 判对；`strict_exact` = 严格完全匹配。
- 每个模型独立加载、串行运行；首条生成前加载约 20 s；BFCL-100 每模型约 80 s（约 44 tok/s），GSM8K-100 每模型约 5 min（含加载）。前三模型总墙钟 16:41:25–17:01:35 UTC+8（约 20 分钟）；v28_replace 的 Panel B 为 18:09:18–18:16:00 UTC+8（约 6 分 42 秒）。

## 3. 结果明细

### 3.1 GSM8K-100

| 模型 | 正确 | 预测为空 | 回答平均字符数 |
|---|---:|---:|---:|
| base SFT-10.2 | 11/100 | 0 | 288.0 |
| V37 soup_all | 21/100 | 0 | 316.4 |
| V38 soup_v32_20_v28 | 21/100 | 0 | 318.5 |
| V38 soup_v28_replace | 22/100 | 0 | 318.3 |

- 回答多为中文/英文混合的解题文本，数值抽取均能取到数字（无 pred=None）；错题主要是算术/多步推理错误。固定 100 题、单次 greedy，11 vs 21/22 只是方向性。

### 3.2 BFCL-100（simple，官方前 100）

| 模型 | ok | parse_ok | func_name_match | strict_exact | 生成 token 合计 | 触达 160 上限 |
|---|---:|---:|---:|---:|---:|---:|
| base SFT-10.2 | 61 | 88 | 86 | 57 | 3,488 | 0 |
| V37 soup_all | 69 | 96 | 96 | 66 | 3,545 | 0 |
| V38 soup_v32_20_v28 | 70 | 96 | 96 | 66 | 3,545 | 0 |
| V38 soup_v28_replace | 69 | 96 | 96 | 66 | 3,535 | 0 |

- 未通过类型（base）：`ast_decoder:decoder_failed` 12（多为 JSON 解析失败/格式不对）、`simple_function_checker:missing_optional` 4、`type_error:nested` 3、`wrong_func_name` 2、`type_error:simple` 1、`value_error:others` 6、`value_error:string` 8、`value_error:list/tuple` 3。两个 soup 的 12 个解析失败降到 4，错误主要是参数值/类型不完全匹配（`value_error:string` 9、`others` 8/7、`list/tuple` 3 等）。
- `hit_eos` 均为 100/100，无样本因 160 上限被截断；说明 BFCL 分数不是长度预算问题。

## 4. Panel A + B 合并视图（4 个模型）

| 模型 | CMMLU-150 | IFEval-150 strict | IFEval-150 loose | GSM8K-100 | BFCL-100 |
|---|---:|---:|---:|---:|---:|
| base SFT-10.2 | 20.0% | 6.0% | 8.67% | 11.0% | 61.0% |
| V37 soup_all | 20.0% | 9.33% | 11.33% | 21.0% | 69.0% |
| V38 soup_v32_20_v28 | 21.33% | 8.0% | 8.67% | 21.0% | 70.0% |
| V38 soup_v28_replace | 21.33% | 11.33% | 11.33% | 22.0% | 69.0% |

## 5. Caveat

1. **小样本、固定子集**：GSM8K-100 = 官方 test 前 100，BFCL-100 = v3 simple 前 100；不是全量（GSM8K test 1,319；BFCL v3 simple 400 且不含 multi-turn/AST/live 等）；不能与官方榜单或全量成绩互比。差异 1–10 题不做显著性宣称。
2. **提示/格式非官方默认**：GSM8K 使用项目中文 问/答 提示、无 few-shot/CoT；BFCL 使用项目自有的 `{"tool","args"}` JSON 提示，不是官方 native tool-call 模板与生成协议；评分是官方 simple checker 的移植实现。
3. **bf16 greedy 单次、无种子/重复**；GSM8K 数值抽取用最后一个数字（可能受回答尾部数字干扰），BFCL 的 `ok` 依赖解析+official checker 的宽松度（parse/函数名/strict_exact 三项一并报告以免只看一个口径）。
4. 官方题未与训练混合集做逐条污染审计；不排除间接暴露。BFCL 的 base 已有 61% 说明该格式对基座不陌生；soup 的 +8/+9 可能来自格式合规与参数生成，不等同于真实多步工具能力。
5. 只在 4 个模型上跑；没有语义 judge/LLM judge 介入。

## 6. 产物与复现

- 题目/清单（已入库）：[docs/bench/external_small/](external_small/)。
- 结果（不入库）：远端 `/root/autodl-tmp/eval/external_small/{base_sft102,v37_soup_all,v38_soup_v32_20_v28,v38_soup_v28_replace}_{gsm8k,bfcl}.jsonl`；前三模型运行日志 `/root/_dl/external_panelb.log`、脚本 `/root/_dl/run_panelb.sh`；v28_replace 运行日志 `/root/_dl/v28replace_external.log`。本地副本 `.cache/new_expert_work/v33/external_small/`。
- 复现（002，`cd /root/repo`）：
  ```bash
  /root/miniconda3/bin/python -u ops/eval/_external_gsm_run.py \
    --ckpt <ckpt.pt> --name <name> --out-dir /root/autodl-tmp/eval/external_small \
    --data docs/bench/external_small/gsm8k_100.jsonl
  /root/miniconda3/bin/python -u ops/eval/_mbpp_bfcl_ext.py --task bfcl \
    --out /root/autodl-tmp/eval/external_small/<name>_bfcl.jsonl --ckpt <ckpt.pt> \
    --data-dir /root/autodl-tmp/external_mbpp_bfcl/data --dtype bf16 \
    --max-new 160 --variant plain --limit 100
  ```
- 注意：BFCL 输出文件为追加写并自动 resume（已完成的 key 跳过）；重跑前先删旧文件或换 `--out`。
