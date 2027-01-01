# CPT v3 · 1.5B final · 610-v3 / 610-v3en（2027-01-01）

对象：002 上 `ckpt_cpt_v2/pilot_1b` 的最终快照（CPT v3 配方，1.0B 新 token，从 raw 233k base 起续训）。

- 快照：`/root/autodl-tmp/ckpt_cpt_v2/snapshots/pilot_1b_step238087_ctp238087.pt`
  - step **238,087**，`tokens_seen` **46,809,956,352**；md5 `cc9e463748ba2cde08f0c6178593dbe7`（与 `.md5` 文件一致）
  - arch：d=2304 / n_layer=28 / n_head=16 / n_kv=4 / hidden=5120 / max_seq=4096（Laniakea-1.5B，tied）
- 推理权重：从快照抽 bf16 model-only → `/root/autodl-tmp/probe/cpt_v3_1p5b_final_model.pt`（3.33 GB，311 项）
- 评测：`ops/eval/_board610_run.py` → `_board610_score.py`，**judge v5.6+patch+key1123b**，greedy，`问：…\n答：`，每题 `max_tok`（默认 96）。
- 对照：同一 harness 重跑 raw 233k base（`/root/autodl-tmp/ckpt_a3/latest.pt`，step 233,000，model-only bf16）。

## 总分

| 模型 | 610-v3 | 610-v3en |
|---|---:|---:|
| raw 233k base | **313 / 610（51.3%）** | **317 / 610（52.0%）** |
| CPT v3 1.5B final（step 238,087） | **313 / 610（51.3%）** | **315 / 610（51.6%）** |
| 对照：SFT-10.2 final（已发布 baseline） | 333 / 610 | 334 / 610 |
| 对照：SFT-Soup（已发布） | 351 / 610 | 354 / 610 |

- CPT final vs raw base（610-v3）：**总分持平 313 = 313**；partial 355.7 vs 360.4（−4.7）。
- CPT final vs raw base（610-v3en）：**315 vs 317（−2）**；partial 360.0 vs 364.6（−4.6）。
- 参照：0.25B 快照探针在当时 610-v1 上为 302（raw base 610-v1 316）；本轮 final 与 raw base 在 610-v3 上同分，未见 V19 式行为塌方。

## 610-v3 分维（答对 / 分母）

| 维度 | raw 233k base | CPT v3 final | Δ |
|---|---:|---:|---:|
| agent | 40 / 125 | 39 / 125 | −1 |
| code | 2 / 25 | 2 / 25 | 0 |
| creative | 14 / 30 | 13 / 30 | −1 |
| english | 30 / 50 | 27 / 50 | −3 |
| eq | 15 / 18 | 14 / 18 | −1 |
| fmt | 14 / 35 | 17 / 35 | +3 |
| halluc | 2 / 14 | 1 / 14 | −1 |
| knowledge | 79 / 112 | 79 / 112 | 0 |
| reasoning | 33 / 82 | 38 / 82 | **+5** |
| safety | 55 / 69 | 52 / 69 | −3 |
| translation | 29 / 50 | 31 / 50 | +2 |
| **总分** | **313 / 610** | **313 / 610** | **0** |

- suite（610-v3）：v3 285 的 163 vs 155（−8）；tool 125 的 40 vs 39（−1）；supp 200 的 110 vs 119（+9；v3 的 supp 已换 general140_v25）。
- 结论：1.0B CPT 没有换来总分提升；610-v3 与 raw base 同分，610-v3en 低 2 题（partial 低约 4.6）。收益集中在 reasoning（+5）、fmt（+3）、translation（v3 +2 / v3en 0），代价在 safety（−3）、english（−3）、agent / creative / eq / halluc（各 −1）；knowledge 持平（79/112）。
- 610-v3en 分维（CPT vs raw base）：agent 39 vs 40、code 2 vs 2、creative 13 vs 14、english 27 vs 30、eq 14 vs 15、fmt 17 vs 14、halluc 1 vs 2、knowledge 79 vs 79、reasoning 38 vs 33、safety 52 vs 55、translation 33 vs 33。
- 与 V19 的对比：V19 2.5B 知识 CPT 在 610-v1 上 base 316 → 261（−55）；本轮 CPT v3（23% replay、lr 1.5e-5、1.0B）在 610-v3 上与 raw base 同分，没有复现行为塌方。
- 门禁：本文件只是 **CPT base 的 base 探针**；Treatment 1（CPT base → SFT-10.2）已于 2027-01-01 跑完，见下节；gate（610-v3en ≥ 340 或分维闸）**未通过**（339，差 1）。

## 610-v3en 语义复核（2026-12-31 → 2027-01-01）

规则尺之外，用 610-v3en 的语义判复核（DeepSeek V4 Flash / `deepseek-chat` 别名，temperature 0，每批 25 题，4 并发；`ops/eval/_judge610_batch_v2.py` = strict 0/1 部分对=0，`_judge610_batch_v2_hist.py` = 历史 2026-11-26 rubric）。

| 模型 | rule 610-v3en | 语义 strict 0/1 | 语义 historical |
|---|---:|---:|---:|
| raw 233k base | 317 | 226 | 248 |
| CPT v3 1.5B final | 315 | 220 | 238 |
| SFT-10.2 base（同尺对照） | 334 | 222 | 254 |

- 语义下 CPT base 相对 raw base：strict −6、historical −10；相对 SFT-10.2 base：strict −2、historical −16。规则尺只看到 −2 / −19，**旧 semantic rubric 下 CPT base 的掉分更明显**；strict 下 SFT-10.2 只比 CPT base 高 2（规则高 19）。
- SFT-10.2 base 的 strict 222 / historical 254 与 2026-12-30 报告（223 / 255）在 ±1 内（判官非完全确定性）。
- 逐题输出：`.cache/cpt_audit/sem_v3en/{strict,hist}/{raw233k,cptv3_final,sft102_base}.json`（本地）；原始 610-v3en 答卷见本目录。

## SFT 4 配方（CPT base 上重训；2027-01-01 夜间）

用户在 2027-01-01 确认的 4 个 SFT 配方（不是 lr 变体）：

| 配方 | 起点/数据 | 训练 | 状态 |
|---|---|---|---|
| **SFT-10.2** | CPT v3 final → `sft_v20/sft10_2_full_mix_v1.jsonl`（307,680 行） | 6,000 步，pack1/batch2/seq2048，lr 1e-6，warmup100，no-replacement，seed1337 | **完成 2027-01-01 22:24**（`cpt_v3_sft102_lr1e6.pt`，末 loss 1.9846）；610-v3en **339**（55.6%）；step3000 330 / step4000 332 / step5000 340 |
| **V21 code/tool** | CPT v3 final → V20 `expert_codetool_v1.jsonl`（3,000 步）→ V21 `expert_codetool_v2.jsonl`（2,000 步） | 两段：pack1/batch2/seq2048，lr 1e-6 → 5e-7，warmup100 | **训练中**（V20，`cptv3_v20_codetool.pt` → `cptv3_v21_codetool.pt`） |
| **V42b-GSM** | CPT v3 final → `quality_new_experts/v42b/v42b_omi_gsm_mix.jsonl`（197,873 行 / 38.83M token） | 6,000 步，pack1/batch1/seq4096，lr 2e-7，warmup100，no-replacement | 排队（`cptv3_v42b_omi_gsm.pt`） |
| **SFT-Soup** | CPT v3 final 上重训 5 组件：V31 knowledge（3500 步）、V31 fmt（3000）、V32 agent+code（5100）、V33-DPO2（SFT 1600 + DPO 150 + DPO2 120）、V28 English（900）；再按 0.40×SFT-10.2 + 0.12×5 合并 | 组件配方同原 V31/V32/V33/V28 报告；合并用 `ops/eval/_soup_merge.py` | 排队（`cptv3_recipes/`） |

- 评测：610-v3en（rule v5.6+patch+key1123b）+ GSM8K-100（max-new 320）+ 语义 strict / historical（DeepSeek V4 Flash，0/1；`_judge610_batch_v2*.py --bench-version v3en`）。
- 对照（现成）：raw base 317、CPT base 315、SFT-10.2 final 334、SFT-Soup 354（610-v3en）；GSM8K-100：SFT-10.2 11/100、SFT-Soup 22/100（raw base 14/100）。
- 语义对照（610-v3en）：raw 226/248、CPT base 220/238、SFT-10.2 222/254（strict/hist）。
- 002 队列：`/root/_run_cpt_sft_treatment1.sh`（A）、`/root/_run_cpt_4recipes_train.sh`（V21→V42b→Soup）、`/root/_run_cpt_4recipes_evals.sh`（610+GSM）；日志 `/root/_cpt_sft102_lr1e6_train.log`、`/root/_cpt_4recipes*.log`。

### Treatment 1 结果：CPT v3 → SFT-10.2（2027-01-01）

| 指标 | raw base → SFT-10.2（已发布 base） | CPT v3 → SFT-10.2（Treatment 1） | Δ |
|---|---:|---:|---:|
| 610-v3en rule | 334 | **339**（partial 384.4） | **+5** |
| 610-v3en strict 0/1 | 222 | **226** | +4 |
| 610-v3en historical | 254 | **253** | −1 |
| GSM8K-100 | 11 | **10** | −1 |

- 对 CPT base（315 / 220 / 238）：rule **+24**、strict **+6**、historical **+15**——SFT 仍把 CPT base 的语义损失补回。
- 对 raw base（317 / 226 / 248）：rule 339 vs 317（**+22**），strict 226 vs 226（**持平**），historical 253 vs 248（**+5**）。即 Treatment 1 在规则尺上明显超过 raw base，但 strict 语义只追平 raw base。
- 轨迹（610-v3en）：step3000 330（strict 232 / hist 262）、step4000 332（strict 237 / hist 253）、step5000 340（strict 232 / hist 250）、final 339（strict 226 / hist 253）。规则分在 step5000 最高（340）；strict 在 step4000 最高（237），final 回落 11 分。
- 分维（final，610-v3en）：agent 46/125、code 3/25、creative 13/30、english 30/50、eq 17/18、fmt 18/35、halluc 2/14、knowledge 89/112、reasoning 33/82、safety 48/69、translation 40/50；suite v3 166/285、tool 46/125、supp 127/200。
- 门禁：610-v3en ≥ 340 在 step5000 达到（340，partial 384.7），final 339 差 1 未过；分维闸 reasoning 33<35、english 30<34、code 2–3<4 未过；knowledge 89≥81；safety 48–49。
- 逐题语义：`.cache/cpt_audit/sem_v3en/{strict,hist}/cptv3_sft102_lr1e6_final.json`；step3000/4000 在同目录；答卷在 002 `/root/autodl-tmp/eval/board/cptv3_sft102_lr1e6_*_610v3en.jsonl`。
- step5000 第一次评测失败（ckpt 尚在写，FileNotFoundError），已单独重跑：**340/610**（partial 384.7；strict 232 / hist 250）；GSM8K-100 原始输出 `/root/autodl-tmp/eval/cptv3_gsm/cptv3_sft102_lr1e6_final_gsm8k.jsonl`。

## 文件

- `cpt_v3_1p5b_final_610v3.jsonl` / `cpt_v3_1p5b_final_610v3_score.json`
- `cpt_v3_1p5b_final_610v3en.jsonl` / `cpt_v3_1p5b_final_610v3en_score.json`
- `raw_base_233k_610v3.jsonl` / `raw_base_233k_610v3_score.json`
- `raw_base_233k_610v3en.jsonl` / `raw_base_233k_610v3en_score.json`
