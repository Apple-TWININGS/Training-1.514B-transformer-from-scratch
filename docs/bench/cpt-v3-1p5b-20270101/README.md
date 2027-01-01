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
- 门禁：本文件只是 **CPT base 的 base 探针**；正式的 Treatment 1（CPT base → SFT-10.2，610-v3en vs 334）和 gate（610 ≥ 340 或分维闸）**尚未跑**。

## 文件

- `cpt_v3_1p5b_final_610v3.jsonl` / `cpt_v3_1p5b_final_610v3_score.json`
- `cpt_v3_1p5b_final_610v3en.jsonl` / `cpt_v3_1p5b_final_610v3en_score.json`
- `raw_base_233k_610v3.jsonl` / `raw_base_233k_610v3_score.json`
- `raw_base_233k_610v3en.jsonl` / `raw_base_233k_610v3en_score.json`
