# V41b / V41c 翻译恢复：纯翻译 SFT 与 real-only 迭代（2026-12-31）

**一句话**：V41b（DPO2 起步、纯翻译数据含 `english_v31` 合成翻译，1200 步）**610-v3en 325、WMT23 COMET 0.7248、空输出 8/200**，三项都优于被删的 V39 mt_en（317 / 0.7192 / 11），恢复成功；但仍低于 V33-DPO2 的 COMET 0.7385。V41c（real-only，去掉 `english_v31`，600 步 lr 1e-7）**610 319、COMET 0.7225、空输出 12/200**，三项都不如 V41b；它只把 **zh2en 从 0.6894 提到 0.6998**，代价是 en2zh 从 0.7601 掉到 0.7452。**结论：V41b 是更好的恢复臂；V41c 是“方向有得有失”的负结果。**

> 口径：610-v3en = 610-v3 的 6 道印尼语翻译替换为英语，judge `v5.6+patch+key1123b`；WMT23 = 200 行（en→zh 100 + zh→en 100），同一 generation 脚本、`max-new 160`、COMET 模型`/root/autodl-tmp/models/comet`。

## 1. 结果总表

| 模型 | 610 分（版本） | translation 维 | WMT23 COMET | en2zh | zh2en | 空输出 |
|---|---|---:|---:|---:|---:|---:|
| V33-DPO2（最强 COMET 参考） | 313（610-v2） | — | **0.7385** | 0.7636 | 0.7134 | 2/200 |
| V39 mt_en（已删） | 317（610-v3） | — | 0.7192 | 0.7459 | 0.6925 | 11/200 |
| V41 mt_en_clean（旧） | 327（610-v3en） | 46/50 | 0.6771 | 0.7140 | 0.6402 | 24/200 |
| **V41b mt_pure（恢复臂）** | **325（610-v3en）** | **45/50** | **0.7248** | **0.7601** | 0.6894 | **8/200** |
| V41c mt_real（real-only 迭代） | 319（610-v3en） | 44/50 | 0.7225 | 0.7452 | **0.6998** | 12/200 |

- V41b 对 V39 mt：610 **+8**、COMET **+0.0056**、空输出 **8 vs 11**；三项都赢 → **比被删的强**。
- V41b 对 DPO2：COMET 仍低 0.0137；但 610 上 V41b 325 高于 DPO2 的旧 v2 313（版不同，仅方向性），空输出 8 vs 2。
- V41c 对 V41b：610 −6、COMET −0.0023、空输出 +4；唯一亮点是 zh2en **0.6894→0.6998**（+0.0104）。
- V41c 对 V39 mt：610 319 vs 317、COMET 0.7225 vs 0.7192，也略高于被删的 V39 mt，但不如 V41b。

## 2. V41b（恢复臂，完成 22:38）

- 数据：`v41b_mt_pure_domain.jsonl` = **85,708 行**：`translation_v33` 25,217 + `english_v31` 60,168（V31 合成中英商务/合同/技术翻译）+ `translation` 323；丢弃 english_syn/vocab/grammar/qa 与 V34 patch。mix `v41b_mt_pure_mix.jsonl` = **106,499 行 / 8.85M tokens**（domain 6.39M / 72%，replay 2.47M / 28%）。
- 训练：init `reasoning_v33_mt_dpo2.pt`，**1200 步**，batch 1 / seq 4096，lr **2e-7**，warmup 80，seed 1337，no-replacement；**22:09:58–22:29:13**（约 19.3 分钟），末 loss 1.5273。
- 610-v3en：**325/610**；分维 agent 32、code 5、creative 13、english 26、eq 17、fmt 15、halluc 2、knowledge 84、reasoning 30、safety 56、**translation 45/50**。
- WMT23：COMET **0.7248**（en2zh 0.7601 / zh2en 0.6894；chrF 22.74/35.02；BLEU 24.61/11.63），**空输出 8/200**。
- 诊断：V41b 在 en2zh 已基本追平 DPO2（0.7601 vs 0.7636），差距主要在 **zh2en（0.6894 vs 0.7134）**。

## 3. V41c（real-only 迭代，完成 00:53）

- 假设：V41b 里 70% 的 `english_v31` 合成翻译稀释了真实翻译；去掉它，只留 real translation（`translation_v33` + `translation`），从 DPO2 低 lr 短训，看能否逼近/超过 V41b 与 DPO2。
- 数据：`v41c_mt_real_domain.jsonl` = **25,540 行**（translation_v33 25,217 + translation 323；丢弃 `english_v31` 60,168 行）；mix `v41c_mt_real_mix.jsonl` = **30,240 行 / 1.91M tokens**（domain 1.37M / 72%，replay 0.54M / 28%），600 步 ≈ 1.29 epoch。
- 训练：init DPO2，**600 步**，lr **1e-7**，warmup 60，seed 1337；**00:43:02–00:53:13**（约 10 分钟），末 loss 1.8676。
- 610-v3en：**319/610**；分维 agent 32、code 4、creative 13、english 27、eq 16、fmt 14、halluc 3、knowledge 85、reasoning 29、safety 52、**translation 44/50**。
- WMT23：COMET **0.7225**（en2zh 0.7452 / zh2en **0.6998**；chrF 22.14/34.56；BLEU 23.11/12.22），**空输出 12/200**。
- 空输出方向：V41b 是 en2zh 4 + zh2en 4；**V41c 多出的 4 个全在 en2zh（8 + 4）**，与 en2zh COMET 下降一致。
- 解读：
  - real-only 的假设只被**部分支持**：zh2en 确实从 0.6894 提到 0.6998（接近 V39 的 0.6925、DPO2 的 0.7134），但 en2zh 从 0.7601 掉到 0.7452（回到 V39 的 0.7459 附近）。**`english_v31` 合成数据对 en2zh 有用，对 zh2en 可能稀释**。
  - 空输出从 8 增到 12：去掉英文合成批后，模型在 WMT 输入上的空输出行为没有改善，反而变差；不能把空输出归因于“英文数据”。
  - 610 掉 6 分、translation 维 45→44：低 lr + 更少数据（600 步 vs 1200）不足以保住 V41b 的 610 水平。
- 下一步建议（如果继续 MT）：**按方向配比**（en2zh 保留一部分 `english_v31`，zh2en 用 real-only），而不是纯 real-only；或做 V41b 与 V41c 的方向融合/权重 soup（可能兼得 en2zh 与 zh2en，但 COMET 未必超过 DPO2）；同时继续把空输出当独立指标看。DPO2 仍是最强 COMET 参考（0.7385），V41b 是 610 更好的恢复臂。

## 4. 文件

- 远端 ckpt：`/root/autodl-tmp/experts_v23/reasoning_v41b_mt_pure.pt`、`reasoning_v41c_mt_real.pt`
- 远端数据：`/root/autodl-tmp/quality_new_experts/v41/v41b_mt_pure_{domain,mix}.jsonl`、`v41c_mt_real_{domain,mix}.jsonl`
- 评测：`/root/autodl-tmp/eval/board/v41b_mt_pure_610v3en*`、`v41c_mt_real_610v3en*`；`/root/autodl-tmp/eval/v41b/wmt23_v41b_mt_pure_scores.json`、`/root/autodl-tmp/eval/v41c/wmt23_v41c_mt_real_scores.json`（含 V41b/V41c/DPO2/V39/V41 五臂）
- 本地：`.cache/v41c_mt_real_610v3en*`、`.cache/v41c_mt_real_wmt.jsonl`、`.cache/v41c_wmt_scores.json`
- 日志：`/root/_dl/recover_v41b_v42b.log`、`/root/_dl/train_v41b_mt_pure.log`、`/root/_dl/train_v41c_mt_real.log`、`/root/_dl/night_v41c_tool_v46.log`、`/root/_dl/build_v41c_mix.log`
- 构建脚本：`ops/sft/_build_v41b_mt_pure.py`、`ops/sft/_build_v41c_mt_real.py`
