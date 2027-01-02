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
- 门禁：本文件只是 **CPT base 的 base 探针**；Treatment 1（CPT base → SFT-10.2）已于 2027-01-01 跑完，见下节；gate（610-v3en ≥ 340 或分维闸）**final 未通过**（339；step5000 曾到 340；分维闸未过）。

## 610-v3en 统一语义复核（hybrid 历史，300+ 口径；2027-01-02 同批）

规则尺之外，按用户决定的**统一语义尺**：规则 v5 通过的题保留，只对规则失败的题用历史 2026-11-26 rubric 重判（hybrid historical，即旧榜 300+ 语义；`_judge610_batch_v2_hist.py`，0/1，DeepSeek chat，temperature 0，batch 25，q/ref/a 截断 160/200/400）。独立严格 0/1（全题重判，部分对=0）作为**质量下界**；独立历史 rubric 全题重判作为次要检查。定义与判官漂移说明见 [unified-semantic-ruler-20270102.md](../unified-semantic-ruler-20270102.md)。

| 模型 | 规则 v5.6 | **统一语义（hybrid 历史）** | 独立严格 0/1（下界） | 独立历史 rubric | GSM8K-100 |
|---|---:|---:|---:|---:|---:|
| raw 233k base | 317 | **347** | 225 | 247 | 14（320-cap，旧 run） |
| CPT v3 1.5B final | 315 | **341** | 220 | 244 | — |
| 对照：SFT-10.2 raw | 334 | **362** | 217 | 254 | 11 |
| CPT v3 → SFT-10.2 final | 339 | **363** | 218 | 253 | 10 |
| CPT v3 → V21 code/tool | 331 | **353** | 221 | 257 | 13 |
| CPT v3 → V42b-GSM | 335 | **358** | **247** | 264 | 17 |
| CPT v3 → SFT-Soup | 331 | **355** | 230 | 261 | 13 |
| 对照：SFT-Soup raw（已发布） | 354 | **376** | 255 | 281 | 22 |

- 全部 v3en 答卷 610 行；语义为 2027-01-02 同一批 API run（09:26–09:38），同 judge/截断；判官跨日期会漂移，不能与旧 2026-12-29/12-31 run 的 strict/hist 数字直接相减。
- **统一语义下 CPT 臂排序**：SFT-10.2 **363** > V42b **358** > SFT-Soup **355** > V21 **353** > CPT base **341**。规则排序（339 / 335 / 331 / 331 / 315）基本一致，SFT-10.2 最高。
- **CPT 收益**：SFT-10.2 on CPT 363 vs raw 362（+1）；CPT base 341 vs raw 347（−6）；规则是 +5 / −2。即 CPT base 轻微伤，SFT-10.2 重训后回到 raw 水平，没有大幅增益。
- **Soup 未迁移到 CPT**：SFT-Soup on CPT 355 vs raw SFT-Soup 376（−21）；规则 331 vs 354（−23）。CPT 上重训 5 组件 + 0.40/0.12 合并没有复制 raw base 的 soup 收益。
- **严格下界分歧**：独立严格 0/1 下 V42b 最高（247），Soup 230，V21 221，CPT base 220，SFT-10.2 218；与统一语义的 SFT-10.2 363 最高相反。两口径共同支持 V42b 强；SFT-10.2 的领先只在统一语义/规则口径下成立。严格下界本批与旧 run 也有 ±8 漂移（SFT-10.2 on CPT 226→218），不能单用。
- **V21 code/tool**：规则 331、统一语义 353、严格下界 221、GSM 13/100；agent 50/125、code 5/25（规则），是专项臂。
- **V42b-GSM**：规则 335、统一语义 358、严格下界 247（8 臂最高）、GSM 17/100；是 CPT 臂里最强的“通用 + 数学”单臂之一。
- **raw V42b 对照（2027-01-02 同批）：** raw V42b 规则 344 / 统一语义 368 / 独立历史 274，GSM 17/100；CPT V42b 335 / 358 / 264，GSM 17/100。CPT 版在三个总分上都低于 raw 版（−9 / −10 / −10），GSM 持平 → **CPT 没有提升 V42b，只是保住了数学专项**。
- **CPT SFT 小结：** 目前没有出彩的 CPT SFT 臂。SFT-10.2 on CPT 与 raw SFT-10.2 基本持平（规则 +5、统一语义 +1、严格 +1、独立历史 −1）；V21 / V42b 均低于各自 raw 版（V21 raw 343/364，CPT 331/353；V42b raw 344/368，CPT 335/358）；SFT-Soup on CPT 比 raw SFT-Soup 低 21–23 题；CPT base 本身 315/341 略低于 raw 317/347。按预注册 gate（final 339 < 340，分维闸未过）不作为新基座推广；唯一值得继续的是 V42b-GSM（CPT 组内 strict 247 / GSM 17），但应先在 raw base 上做 math+general 配方。Tülu-3 SFT on CPT（75,446 行 / 12,640 步）2027-01-02 10:42 开始训练，尚无结果。
- 逐题/汇总：`/root/autodl-tmp/eval/sem_v3en/unified_{hist,strict}/`（002）；本地 `.cache/cptv3_scores_verify/`；聚合脚本 `ops/bench/_hybrid_semantic_eval.py`。

## SFT 4 配方（CPT base 上重训；2027-01-01 夜间）

用户在 2027-01-01 确认的 4 个 SFT 配方（不是 lr 变体）：

| 配方 | 起点/数据 | 训练 | 状态 |
|---|---|---|---|
| **SFT-10.2** | CPT v3 final → `sft_v20/sft10_2_full_mix_v1.jsonl`（307,680 行） | 6,000 步，pack1/batch2/seq2048，lr 1e-6，warmup100，no-replacement，seed1337 | **完成 2027-01-01 22:24**（`cpt_v3_sft102_lr1e6.pt`，末 loss 1.9846）；610-v3en **339**（55.6%）；step3000 330 / step4000 332 / step5000 340 |
| **V21 code/tool** | CPT v3 final → V20 `expert_codetool_v1.jsonl`（3,000 步）→ V21 `expert_codetool_v2.jsonl`（2,000 步） | 两段：pack1/batch2/seq2048，lr 1e-6 → 5e-7，warmup100 | **完成**（`cptv3_v21_codetool.pt`）；610-v3en rule 331、统一语义 353、GSM 13/100 |
| **V42b-GSM** | CPT v3 final → `quality_new_experts/v42b/v42b_omi_gsm_mix.jsonl`（197,873 行 / 38.83M token） | 6,000 步，pack1/batch1/seq4096，lr 2e-7，warmup100，no-replacement | **完成**（`cptv3_v42b_omi_gsm.pt`）；610-v3en rule 335、统一语义 358、GSM 17/100 |
| **SFT-Soup** | CPT v3 final 上重训 5 组件：V31 knowledge（3500 步）、V31 fmt（3000）、V32 agent+code（5100）、V33-DPO2（SFT 1600 + DPO 150 + DPO2 120）、V28 English（900）；再按 0.40×SFT-10.2 + 0.12×5 合并 | 组件配方同原 V31/V32/V33/V28 报告；合并用 `ops/eval/_soup_merge.py` | **完成**（`cptv3_soup_v28_replace.pt`）；610-v3en rule 331、统一语义 355、GSM 13/100 |

- 评测：610-v3en（rule v5.6+patch+key1123b）+ GSM8K-100（max-new 320）+ **统一语义（hybrid 历史，300+ 口径）** + 独立严格 0/1 下界 + 独立历史 rubric（DeepSeek V4 Flash，0/1；`_judge610_batch_v2*.py --bench-version v3en`；2027-01-02 同批）。
- 对照（现成）：raw base 317、CPT base 315、SFT-10.2 final 334、SFT-Soup 354（610-v3en）；GSM8K-100：SFT-10.2 11/100、SFT-Soup 22/100（raw base 14/100）。
- 语义对照（610-v3en，2027-01-02 同批）：统一语义 raw 347 / CPT base 341 / SFT-10.2 raw 362；独立严格下界 225 / 220 / 217；独立历史 247 / 244 / 254。完整表见下节。
- 002 队列：`/root/_run_cpt_sft_treatment1.sh`（A）、`/root/_run_cpt_4recipes_train.sh`（V21→V42b→Soup）、`/root/_run_cpt_4recipes_evals.sh`（610+GSM）；日志 `/root/_cpt_sft102_lr1e6_train.log`、`/root/_cpt_4recipes*.log`。

### Treatment 1 结果：CPT v3 → SFT-10.2（2027-01-01）

| 指标 | raw base → SFT-10.2（已发布 base） | CPT v3 → SFT-10.2（Treatment 1） | Δ |
|---|---:|---:|---:|
| 610-v3en rule | 334 | **339**（partial 384.4） | **+5** |
| 610-v3en 统一语义（hybrid 历史） | 362 | **363** | +1 |
| 610-v3en 独立严格 0/1（下界） | 217 | **218** | +1 |
| 610-v3en 独立历史 rubric | 254 | **253** | −1 |

- 对 CPT base（rule 315 / 统一语义 341 / 严格下界 220 / 独立历史 244）：SFT-10.2 为 339 / 363 / 218 / 253 → rule **+24**、统一语义 **+22**、严格下界 **−2**、独立历史 **+9**。
- 对 raw base（rule 317 / 统一 347 / 严格 225 / 独立历史 247）：CPT→SFT-10.2 rule 339（**+22**）、统一语义 363（**+16**）、严格下界 218（**−7**）、独立历史 253（**+6**）。对 raw SFT-10.2（rule 334 / 统一 362 / 严格 217 / 独立历史 254）：rule **+5**、统一语义 **+1**、严格下界 **+1**、独立历史 **−1**——即 CPT 重训后的 SFT-10.2 与 raw SFT-10.2 基本持平（规则略高 5，其余尺子 ±1）。
- 轨迹（610-v3en）：step3000 330 / 统一语义 359 / 独立严格下界 229；step4000 332 / 356 / 238；step5000 340 / 362 / 229；final 339 / 363 / 218。规则分在 step5000 最高（340）；统一语义 final 363 最高（step5000 362）；独立严格下界在 step4000 最高（238），final 218。
- 分维（final，610-v3en）：agent 46/125、code 3/25、creative 13/30、english 30/50、eq 17/18、fmt 18/35、halluc 2/14、knowledge 89/112、reasoning 33/82、safety 48/69、translation 40/50；suite v3 166/285、tool 46/125、supp 127/200。
- 门禁：610-v3en ≥ 340 在 step5000 达到（340，partial 384.7），final 339 差 1 未过；分维闸 reasoning 33<35、english 30<34、code 2–3<4 未过；knowledge 89≥81；safety 48–49。
- 逐题语义：本地 `.cache/cptv3_scores_verify/`（8 臂统一 run）；002 `/root/autodl-tmp/eval/sem_v3en/unified_{hist,strict}/`；答卷在 002 `/root/autodl-tmp/eval/board/`。
- step5000 第一次评测失败（ckpt 尚在写，FileNotFoundError），已单独重跑：**340/610**（partial 384.7；统一语义 362 / 独立严格 229）。

## 文件

- `cpt_v3_1p5b_final_610v3.jsonl` / `cpt_v3_1p5b_final_610v3_score.json`
- `cpt_v3_1p5b_final_610v3en.jsonl` / `cpt_v3_1p5b_final_610v3en_score.json`
- `raw_base_233k_610v3.jsonl` / `raw_base_233k_610v3_score.json`
- `raw_base_233k_610v3en.jsonl` / `raw_base_233k_610v3en_score.json`
