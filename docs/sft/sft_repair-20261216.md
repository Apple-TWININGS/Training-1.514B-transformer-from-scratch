# SFT 语料修复与旧数据泄漏复核（2026-12-16）

## 一、旧 SFT 数据集泄漏复核（只读，051 上实跑）

口径：问题文本去标点/空白后完全重复（exact）或 char 6-gram Jaccard≥0.5（near）；open20/open20-v2 均为 0/0。
说明：**near 主要来自 tool 题的“可用工具：……”公共前缀**（模板相似，不等于原题泄漏）；exact 才是真正的原题泄漏。

| 数据（051 路径） | 行数 | 610 exact | 610 near | fact227 exact | fact227 near |
|---|---:|---:|---:|---:|---:|
| `lani_sft/sft_v3_latest.jsonl`（ctV3/ctV3-uniform 用） | 129,066 | **9** | 1791 | **1** | 47 |
| `lani_sft/sft_v6_latest.jsonl`（旧 V6 阶梯用） | 164,230 | 4 | 2829 | 1 | 59 |
| `lani_sft/sft_v7_latest.jsonl`（旧 V7 阶梯用，不是 mix_v7） | 150,654 | 5 | 2923 | 0 | 59 |
| `lani_sft/mix_chatfix60_v340.jsonl` | 100,000 | 6 | 2026 | 1 | 47 |
| `lani_sft/mix_ctv3_know20.jsonl` | 100,000 | 8 | 1597 | 1 | 39 |
| `lani_sft/mix_v8lite.jsonl` | 52,164 | 4 | 607 | 1 | 20 |
| `mix_v7.dedup.jsonl`（12-15 V7 / SFT224.5k 用） | 195,594 | **11**（12 行） | 2010 | **1**（2 行） | 54 |
| `mix_v7_deleak.jsonl`（去泄漏后） | 195,266 | 0 | 1904* | 0 | 0 |
| `mix_v7_repaired.jsonl`（本轮修复后） | 189,937 | 0 | 1887* | 0 | 0 |

\* 去泄漏/修复后 near 仍为 tool 公共工具前缀模板；剥离“可用工具：…”只比任务正文后，tool-task exact/contain/near≥0.5 = **0**。

**结论**：**不是只有 V7 泄漏**。更早的 SFT 数据（`sft_v3_latest` 等）同样含评测原题：各自有 4–9 道 610 原题 + 0–1 道 fact227 原题；`mix_v7` 因为合并更多来源，exact 最多（11+1）。旧 SFT 臂的 610/fact227 **绝对分都有轻微污染**（约 0.7%–1.8% 的 610 题、0–0.4pp 的 fact227），臂间大差距仍可用，但对外/正式分必须用去泄漏后的数据重测。`mix_v5/mix_v6` 数据在 019 数据盘（未开 019，未复核），但 `mix_v7` 源自 `mix_v6.factdouble`，其泄漏很可能继承自更早数据。

## 二、本轮修复（mix_v7_deleak → mix_v7_repaired）

脚本 `ops/sft/_repair_sft.py`，本地产物 `.cache/mix_v7_repaired.jsonl`（并上传 051 `/root/autodl-tmp/mix_v7_repaired.jsonl`）：
1. **tool 任务正文去泄漏**：对 7,158 条 tool 题剥离工具前缀后与 `tool_125` 比对，删 **17** 条（exact/contain/near≥0.5）；
2. **短事实逐条事实核查**：tag = short_know / know / knowledge / k12 / domain_oss / domain_policy / law_qa / biz，答案 15–300 字，共 **37,595** 条 → yes 31,706 / **no 5,883（15.65%）** / unknown 6 → 删除 5,883 条；
   - 典型被删：法条/案由答非所问、法律引用过时或与案情矛盾、编造条款等（`law_qa`、`domain_*` 是重灾区）；
3. **fact_fix 合并**：572 条里 1 条覆盖了 mix 中原有的错误答（“你是人吗”原来答“算是吧…陪你吃烧烤”，覆盖为“不是。我是人工智能语言模型…”），其余 571 条追加；
4. 输出：**195,266 → 189,937 行**；修复后 tool-task 泄漏 0、610 exact 0、fact227 exact/near 0、open20/open20-v2 0；答案 4-gram、格式沿用原检查（fact_fix 572/572 LLM 事实+切题 OK）。

## 三、说明与后续
- 修复只针对 `mix_v7`（当前最新的 SFT 数据链）；旧的 `sft_v3_latest` 等若还要重跑旧臂/上小榜，也需同样 de-leak + fact-clean（可复用 `_repair_sft.py`，但旧数据在 051 上）。
- `mix_v7_repaired.jsonl` 已包含 fact_fix 572 条；训练时仍可用 `_mix_v8_style80.json` 的权重（fact_fix 80 / long_regen 0.6 / long_answer 0.8 / short_know 1.5 / open_chat 2.0）。
- 051 保持开机（风控中台在用 GPU，未再训练/未关机）；最新 229k 基座传输已取消并清理。



## 四、修复后训练验证（2026-12-16 09:00–10:05）与口径修订

- **口径修订（用户指示）**：610 near 不识别为泄露源；fact227 exact 很少可忽略；真实泄漏看 610 exact。因此上表旧数据“610 exact 4–9、V7 11”仍是有效结论；610 near 数字仅作模板/近似参考。
- 修复后两臂（基座 228,500，style80 权重，1500 步）：
  - **repaired（重度清洗，189,937 行）**：610 规则 **316**、语义 339；fact227 **53.3% / 50.7%**（两次）；open20-v2 5/22；open20 中位 64 字。
  - **repaired_light（保留 law_qa，195,461 行）**：610 规则 305、语义 335；fact227 **51.1% / 47.1%**；open20-v2 2/22。
  - 旧 **style80（de-leak+fact_fix，195,838 行）**：610 311/343；fact227 35.7%/38.8%；open20-v2 5–6/22。
  - 同基座 raw 228,500：610 312/341；fact227 46.7%；open20-v2 4–5/22。
- **关键**：事实清洗没有改善事实错误率（反而 ~47–53% vs 旧臂 ~36–39%）；94% 的删除是 law_qa（5,524 条）。light 只比 style80 少 376 行却同样高，说明固定 seed 的按数据下标采样造成 run 间大幅波动（“35.7%”可能只是好运抽样），**不能归因于删 law_qa**。
- 建议：终态基座用多 seed / 固定样本清单复验；不要整体删 law_qa；fact_fix 与 de-leak 保留；后续关注“事实判分方差/抽样方差”而非单次分数。
