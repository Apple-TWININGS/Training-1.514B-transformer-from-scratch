# 退火语料修复（B 方案）：全量池软链 + QA/格式桶移出 CPT + 权重重标定（2026-12-11）

> 机器：002（`autodl-container-304c4b8481-b1c13239`，`/root/autodl-tmp`）
> 产物：`/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed/`（`manifest.json` + 33 个桶目录软链接 + `_VERIFY.json` + `_ACCEPT.json` + `_READY`）
> 基准：`/root/autodl-tmp/corpus-v2-full-v8ianneal-code18d/`（全量池，26,474,907,212 token / 33 桶 / 233 shard）
> 预算：step 200,750 → 233,078，共 32,328 步 × 196,608 tok/step = **6,356,495,232 token**（`total_sample_weight` 精确等于该值）
> 依据：`docs/data/pretrain-fact-density-20261211.md`（百科/知识密度审计）+ `docs/data/bucket-audit-20261211.md`（33 桶格式审计 K1–K15）+ lead 2026-12-11 裁定（B 方案）

---

## 0. 摘要

1. **物理层修复（不再头部截断）**：33 个桶目录全部**软链接**到 `code18d` 全量池（不复制 1 个 bin、不动原目录），共 233 shard / 26.475B token。`new_zh` 池 4.511B、`replay_en` 池 12.527B、`new_encyclopedia` 池 2.717B（其中 `zhwiki_clean` **1.725B / 36 shard**）全部恢复可用；`V2Sampler` 的 `V2_RANDOM_OFFSET=1` 在全池上均匀随机取窗，**旧 clean 池「每桶头部 200M」的偏置从根上消失**。
2. **配比层修复（B 方案）**：按 lead 裁定把 **20 个「指令/问答/工具/自快照」格式桶权重归零**（只留 SFT），其余 13 桶按 6.36B 重标定：**百科 40.0%**（2,542,598,093）、**new_zh 27.7%**、**代码 12.0%**（replay_code 8.0 + new_foreign_code 4.0，`new_project_code`=0）、**英文 9.5%**（replay_en 5.5 + new_foreign_en 4.0）、**中文网页 31.7%**（new_zh 27.7 + mnbvc 3.5 + zh_tech 0.5）、**new_subject 2.5% / new_edu_zh 1.8% / new_k12 0.5%**、`replay_zh` 1.0%、`extra_zh_story` 1.0%。**B 方案吸收 lead 表格中 0.5% 的取整差额：归入 `new_zh`（27.7%），百科保持精确 40.0%**，逐桶取整后由 `new_zh` 补足 1 token，`Σ sample_weight = 6,356,495,232` 精确成立。
3. **验收全过（A/B/C）**：`_ACCEPT.json` `ok=true`。A：百科 train 2,716,667,336（旧 199,211,520）、权重 40.0%（0.936 遍）、维基 1,725,200,068 = 百科 token 的 **63.5%**（≥30%），36/36 个 `zhwiki_clean` shard 全在，200 篇抽样维基比 **61%**（marker 判定 59.5%）；B：`new_subject 1.367 遍 / new_edu_zh 2.040 遍 / new_k12 2.359 遍`（均 ≥1），`new_zh_tech 0.828 遍`（低事实值桶，lead 认可 <1）；C：百科 40.0%、中文网页 31.7%（≤32）、代码 12.0%（10–13）、英文 9.5%（≤10）、数学 0（≤4）、**20 个 QA/格式桶权重 0**。

---

## 1. 问题复盘（两轮审计 → 本次对应动作）

| # | 审计问题 | 证据 | 本次修复 |
|---|---|---|---|
| ① | **每桶头部 200M 截断**（`_clean_corpus_002b.py` `LIMIT=200M`） | `new_zh` 4.51B→199.9M（4.4%）、`replay_en` 12.53B→199.2M（1.6%）、`new_encyclopedia` 2.72B→199.2M（7.3%，只剩 `books_zh2` 头部，1.79B 维基在尾部被整段丢弃） | 直接软链 code18d 全量池 + 随机窗口，见 §2.1/§2.2 |
| ② | **小桶 floor 落空**（11.31B 权重周期，实际只跑 4.24B=37.5%） | `new_k12` 0.06%、`new_edu_zh` 0.84 遍、`new_law_zh` 0.71 遍、`new_subject` 0.12 遍 | 总权重压到 6.36B = 剩余预算；`new_subject` 1.37 遍、`new_edu_zh` 2.04 遍、`new_k12` 2.36 遍 |
| ③ | **低事实值/格式桶权重偏高** | `new_math_zh` 合成算术、`new_reason_zh` 模板推理、`instr`/`agent_traj`/`table_rag` 指令格式、`new_law_zh` 合成法律 QA、`new_project_code` 本仓库自快照（评测泄漏） | **20 桶 CPT 权重归零**，全部只进 SFT（见 §2.3） |
| ④ | **CPT 格式污染 ≈12.1% 权重**（bucket-audit P0） | `replay_math` 100% `问题：…答：The answer is:`、`instr` 100% `user:/assistant:`、`agent_traj` 99.8% 共享前 64 token、`table_rag` 5 种表头合成 QA | 对应桶全部置 0；CPT 内 QA 格式权重 **0%**（旧 11.78%） |
| ⑤ | **代码桶内容与题面无关（43% 许可头/22% test/7.8% 副本）** | `replay_code` GitHub 源码为主，`new_foreign_code` 同源 | 代码合计 17.15%→**12.0%**（K7/K8 的内容级清洗列为后续，见 §6/§8） |
| ⑥ | **`new_k12` 55% 硬截 1024、16.8% 招生 SEO；`new_project_code` 自污染** | bucket-audit P1 | `project_code`=0；`k12` 保留 0.5%（2.36 遍），SEO 清洗/扩容列为后续 |

> 注：`docs/data/pretrain-fact-density-20261211.md` 里「百科 1.79B 维基」是估计口径；manifest 实数见 §5（`zhwiki_clean` 36 shard = 1,725,200,068 token，审计估计 1.79B 的差为口径/估算差）。

---

## 2. 改法

### 2.1 目录结构：33 个软链接，零数据复制

```text
/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed/
├── manifest.json          # 重标定后的唯一账本（corpus_version=v8ianneal-fixed-20261211）
├── _VERIFY.json           # 19 项独立验证（结构/账本/sampler/百科指纹）
├── _ACCEPT.json           # A/B/C 验收自证（机器可读，ok=true）
├── _READY                 # 验证+验收通过标记
├── new_zh -> /root/autodl-tmp/corpus-v2-full-v8ianneal-code18d/new_zh
├── new_encyclopedia -> .../code18d/new_encyclopedia
└── ...                    # 共 33 个桶目录，全部软链
```

- 原目录 `code18d` **未改动**，新目录下没有任何 `.bin` 实体文件。
- 软链是「目录级」的：`V2Sampler` 按 `self.corp/<bucket>/` 做 `glob("*.bin")`，跟随目录软链即可读到全部 shard，shard 名与 manifest 完全一致。

### 2.2 为什么软链就修掉了「头部截断」

`V2Sampler.next_tokens()` 默认 `V2_RANDOM_OFFSET=1`：每次按 shard 大小加权随机选 shard、再在 shard 内随机取窗口。旧 run 的问题不是「只读了 200M」——是 **clean 池本身只有头部 200M**；现在池子恢复成全量 26.47B，随机窗口自然均匀覆盖，`zhwiki_clean`（36 shard、1.725B）不再处于「尾部不可达」状态。这一点同时覆盖审计建议 **A1（维基回退火）** 与 **A4（废掉 head 200M）** 的数据面，零 IO 重建成本。

### 2.3 B 方案：20 个格式桶移出 CPT（权重 0）

按 lead 裁定（吸收 bucket-audit K4–K6/K10–K12），以下 20 桶在 CPT 中 **`sample_weight=0`**（目录仍在、bin 不删，供 SFT 复用）：

`replay_math`、`new_foreign_math`、`new_math_zh`、`new_reason_zh`、`new_law_zh`、`instr`、`agent_traj`、`table_rag`、`new_dialogue_zh`、`new_oss_zh`、`new_behavior`、`new_api_know`、`new_bio_zh`、`new_letter`、`new_letter_zh`、`new_user_dialogue`、`new_instr_zh`、`new_story_zh`、`new_fiction_zh`、`new_project_code`。

- 采样器行为：`V2Sampler` 仍加载 33 个 profile（日志仍是 `33 profiles`），但 `rng.choices` 对权重 0 的桶永不命中 → 等价于移出 CPT，且不破坏训练脚本的 33-profile 契约。
- **未做内容清洗**：B 方案用「整桶移出/降权」规避 QA 格式与答案泄漏，不需要改 bin；K3/K7/K8/K9/K13 的段落级清洗列为后续重建（§6/§8）。

### 2.4 B 方案权重表（T = 6,356,495,232，逐桶取整，Σ 精确 = T）

| 桶 | 占比 | 权重（token） | 遍数 |
|---|---:|---:|---:|
| `new_encyclopedia` | 40.0% | 2,542,598,093 | 0.936 |
| `new_zh` | 27.7%（含 0.5% 差额） | 1,760,749,180 | 0.390 |
| `replay_code` | 8.0% | 508,519,619 | 0.424 |
| `replay_en` | 5.5% | 349,607,238 | 0.028 |
| `new_foreign_en` | 4.0% | 254,259,809 | 0.373 |
| `new_foreign_code` | 4.0% | 254,259,809 | 0.325 |
| `new_zh_mnbvc` | 3.5% | 222,477,333 | 0.214 |
| `new_subject` | 2.5% | 158,912,381 | **1.367** |
| `new_edu_zh` | 1.8% | 114,416,914 | **2.040** |
| `replay_zh` | 1.0% | 63,564,952 | 0.405 |
| `extra_zh_story` | 1.0% | 63,564,952 | 0.643 |
| `new_k12` | 0.5% | 31,782,476 | **2.359** |
| `new_zh_tech` | 0.5% | 31,782,476 | 0.828 |
| 其余 20 桶 | 0 | 0 | 0 |
| **合计** | **100%** | **6,356,495,232** | — |

> **0.5% 差额**：lead 的 13 桶百分比合计 99.5%，裁定「B 方案：0.5% 给 `new_zh`」。因此 `new_zh` = 27.7%（1,760,749,180），百科保持 40.0% = 2,542,598,093；逐桶取整求和为 6,356,495,231，最后 **+1 token 补到 `new_zh`**，Σ = T 精确成立。

### 2.5 预算换算

`(233,078 − 200,750) × 2(GPU) × 3(micro) × 4096(seq) × 8(accum) = 32,328 × 196,608 = 6,356,495,232`。
`total_sample_weight` 精确等于该值：`权重 1.0 遍 = 实际 1.0 遍`，不再出现 11.31B 周期只跑 37.5% 的错配。

---

## 3. 配比表（旧 vs 新，逐桶）

> 旧权重 = `corpus-v2-full-v8ianneal-clean/manifest.json`（11.31B 周期，与实际旧 run 的相对权重一致）。
> 旧有效遍数* = 4.242B（旧 run 实际消耗）× 旧占比 ÷ 该桶 clean 池，对应审计 §3 口径。
> 新遍数 = 新权重 ÷ 全量池；本次预算 6.36B，故新遍数即实际有效遍数。0 权重桶的新遍数记 0。

### 表 1 每桶新旧权重（按新权重降序）

| 桶 | 全量池 (token) | 旧池(clean) | 旧权重 | 旧占比 | 旧有效遍数* | 新权重 | 新占比 | 新遍数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `new_encyclopedia` | 2.717B | 0.199B | 2.268B | 20.04% | 4.27 | 2.543B | 40.00% | 0.936 |
| `new_zh` | 4.511B | 0.200B | 3.465B | 30.63% | 6.50 | 1.761B | 27.70% | 0.390 |
| `replay_code` | 1.200B | 0.186B | 1.173B | 10.37% | 2.37 | 0.509B | 8.00% | 0.424 |
| `replay_en` | 12.527B | 0.199B | 0.712B | 6.30% | 1.34 | 0.350B | 5.50% | 0.028 |
| `new_foreign_en` | 0.682B | 0.680B | 0.669B | 5.91% | 0.37 | 0.254B | 4.00% | 0.373 |
| `new_foreign_code` | 0.782B | 0.193B | 0.767B | 6.78% | 1.49 | 0.254B | 4.00% | 0.325 |
| `new_zh_mnbvc` | 1.041B | 1.025B | 0.449B | 3.97% | 0.16 | 0.222B | 3.50% | 0.214 |
| `new_subject` | 0.116B | 0.116B | 38.4M | 0.34% | 0.12 | 0.159B | 2.50% | **1.367** |
| `new_edu_zh` | 56.1M | 47.3M | 0.106B | 0.94% | 0.84 | 0.114B | 1.80% | **2.040** |
| `replay_zh` | 0.157B | 0.153B | 0.197B | 1.74% | 0.48 | 63.6M | 1.00% | 0.405 |
| `extra_zh_story` | 98.9M | 98.9M | 38.4M | 0.34% | 0.15 | 63.6M | 1.00% | 0.643 |
| `new_k12` | 13.5M | 13.4M | 25.5M | 0.23% | 0.71 | 31.8M | 0.50% | **2.359** |
| `new_zh_tech` | 38.4M | 37.8M | 72.4M | 0.64% | 0.72 | 31.8M | 0.50% | 0.828 |
| `new_letter` | 0.5M | 0.5M | 0.9M | 0.01% | 0.71 | 0 | 0.00% | 0 |
| `new_instr_zh` | 0.2M | 0.2M | 0.3M | 0.00% | 0.71 | 0 | 0.00% | 0 |
| `new_project_code` | 34.3M | 33.0M | 32.9M | 0.29% | 0.37 | 0 | 0.00% | 0 |
| `new_user_dialogue` | 0.2M | 0.2M | 0.3M | 0.00% | 0.71 | 0 | 0.00% | 0 |
| `new_foreign_math` | 0.492B | 0.195B | 0.318B | 2.81% | 0.61 | 0 | 0.00% | 0 |
| `replay_math` | 0.832B | 0.819B | 0.537B | 4.75% | 0.25 | 0 | 0.00% | 0 |
| `agent_traj` | 0.287B | 0.184B | 38.4M | 0.34% | 0.08 | 0 | 0.00% | 0 |
| `table_rag` | 0.411B | 0.202B | 38.4M | 0.34% | 0.07 | 0 | 0.00% | 0 |
| `instr` | 0.200B | 0.198B | 87.7M | 0.77% | 0.17 | 0 | 0.00% | 0 |
| `new_behavior` | 36.1M | 35.2M | 16.4M | 0.15% | 0.17 | 0 | 0.00% | 0 |
| `new_math_zh` | 96.3M | 86.1M | 47.5M | 0.42% | 0.21 | 0 | 0.00% | 0 |
| `new_reason_zh` | 62.7M | 62.7M | 76.7M | 0.68% | 0.46 | 0 | 0.00% | 0 |
| `new_dialogue_zh` | 21.2M | 18.4M | 21.9M | 0.19% | 0.45 | 0 | 0.00% | 0 |
| `new_story_zh` | 0.8M | 0.8M | 1.5M | 0.01% | 0.71 | 0 | 0.00% | 0 |
| `new_law_zh` | 38.8M | 38.8M | 73.4M | 0.65% | 0.71 | 0 | 0.00% | 0 |
| `new_oss_zh` | 16.6M | 16.5M | 31.3M | 0.28% | 0.71 | 0 | 0.00% | 0 |
| `new_bio_zh` | 0.7M | 0.7M | 1.4M | 0.01% | 0.70 | 0 | 0.00% | 0 |
| `new_api_know` | 2.9M | 2.9M | 5.4M | 0.05% | 0.70 | 0 | 0.00% | 0 |
| `new_letter_zh` | 0.3M | 0.3M | 0.5M | 0.00% | 0.70 | 0 | 0.00% | 0 |
| `new_fiction_zh` | 1.6M | 1.2M | 3.0M | 0.03% | 0.95 | 0 | 0.00% | 0 |
| **合计** | **26.475B** | **5.043B** | **11.313B** | 100% | — | **6.356B** | 100% | **0.240** |

### 表 2 分类配比（与 lead/run-restarter 复核口径一致）

| 类别 | 旧权重 | 旧占比 | 新权重 | 新占比 | 门槛 |
|---|---:|---:|---:|---:|---|
| 百科（`new_encyclopedia`，含维基 63.5%） | 2.268B | 20.04% | 2.543B | **40.00%** | 40% ✓ |
| 中文网页（new_zh+mnbvc+zh_tech） | 3.986B | 35.24% | 2.015B | **31.70%** | ≤32 ✓ |
| 代码（replay_code+new_foreign_code；project=0） | 1.940B | 17.15% | 0.763B | **12.00%** | 10–13 ✓ |
| 英文（replay_en+new_foreign_en） | 1.381B | 12.21% | 0.604B | **9.50%** | ≤10 ✓ |
| 数学（foreign_math+replay_math+math_zh） | 0.902B | 7.98% | 0 | **0.00%** | ≤4 ✓ |
| 小事实桶（subject+edu+k12） | 0.170B | 1.50% | 0.305B | **4.80%** | 逐桶 ≥1 遍 ✓ |
| **QA/指令/工具格式桶（20 个）** | 1.333B | 11.78% | 0 | **0.00%** | =0 ✓ |

---

## 4. 验收自证（A / B / C，原始数字见 `_ACCEPT.json`）

### 验收 A：维基归零已修

| 项 | 要求 | 实测 | 结论 |
|---|---|---|---|
| `new_encyclopedia.train_tokens` | ≥ 2.7B | **2,716,667,336**（旧 199,211,520） | ✓ |
| 百科权重 | 40% | **2,542,598,093 = 40.000000%**，0.936 遍 | ✓ |
| 维基 token | — | **1,725,200,068**（`zhwiki_clean` 36 shard）；审计估计 1.79B | ✓ |
| 维基占比 | ≥30% | **63.5043%**（`sample_wiki_ratio`）；200 篇抽样按 shard 来源 **61.0%**、按文本 marker **59.5%** | ✓ |
| `zhwiki_clean` shard 全在 | 全纳入 | **36/36**（manifest 与实际目录一致，文件名全列于 `_ACCEPT.json.A_wiki_restored.wiki_shards_included`） | ✓ |

百科桶来源构成（按 shard，`new_encyclopedia` 57 shard）：`books_zh2` 2 shard / 252.0M（9.3%）+ `encyclopedia__enc0x` 19 shard / 739.5M（27.2%）+ `zhwiki_clean` **36 shard / 1,725.2M（63.5%）**；合计 2,716,667,336 = manifest `train_tokens`。

### 验收 B：小桶 ≥1 遍

| 桶 | 池 (token) | 权重 | 占比 | 遍数 | 结论 |
|---|---:|---:|---:|---:|---|
| `new_subject` | 116,262,003 | 158,912,381 | 2.50% | **1.366847** | ✓ |
| `new_edu_zh` | 56,097,519 | 114,416,914 | 1.80% | **2.039607** | ✓ |
| `new_k12` | 13,473,630 | 31,782,476 | 0.50% | **2.358865** | ✓ |
| `new_zh_tech`（低事实值，lead 认可 <1） | 38,363,883 | 31,782,476 | 0.50% | 0.828413 | 备注 ✓ |

`new_law_zh / new_reason_zh / new_math_zh / new_dialogue_zh / new_oss_zh / new_behavior / new_project_code` 等 QA/格式/自快照桶 **权重 0（移出 CPT，只进 SFT）**，不参与「≥1 遍」考核。

### 验收 C：配比不再偏斜

| 组 | 目标 | 实测（6 位小数） | 结论 |
|---|---|---|---|
| 百科（含维基） | 40.0% | **40.000000%** | ✓ |
| 中文网页（new_zh+mnbvc+zh_tech） | ≤32% | **31.700000%** | ✓ |
| 代码（replay_code+foreign_code） | 10–13% | **12.000000%** | ✓ |
| 英文（foreign_en+replay_en） | ≤10% | **9.500000%** | ✓ |
| 数学（foreign_math+replay_math+math_zh） | ≤4% | **0.000000%** | ✓ |
| QA/指令/工具格式桶合计 | 0 | **0**（20 桶全 0） | ✓ |
| `Σ sample_weight` | = 6,356,495,232 | **6,356,495,232** | ✓ |

`_ACCEPT.json` 的 `checks` 字段逐项 true/false 与数值、`allowed_buckets`、`qa_format_buckets`、`qa_format_buckets_zero: true`、`A_wiki_restored`（含 `sample_wiki_ratio`）、`B_small_buckets`、`C_mix` 全部写入产物目录。

### 结构与账本验证（`_VERIFY.json`，19 项全绿）

| 检查 | 结果 |
|---|---|
| 桶数 / 软链 | 33 profiles；33 个目录 realpath 全部指向 `code18d/<bucket>`；根目录 0 个 `.bin` |
| shard 总数 / 断链 | 233 shard（= Σmanifest shards）；0 断链 |
| shard 字节 vs manifest tokens | 233/233 `size//2 == tokens`，0 处不符 |
| Σ`train_tokens` | 26,474,907,212 = manifest `total_train_tokens` |
| Σ`sample_weight` | 6,356,495,232 |
| 小桶地板 / 验收桶地板 | `new_subject/edu/k12` 全 ≥1 遍；`weight=0` 桶为「移出 CPT」标记，非 violation |
| `V2Sampler` 加载 | 33 profiles；2000 次 `next_tokens(4096)` 实测桶分布：百科 39.5%、new_zh 26.8%、replay_code 8.9%、replay_en 5.0%、foreign_code 4.7%、foreign_en 4.0%、mnbvc 3.6%、subject 2.45%、edu 2.2%、其余 ≤1.2% → 与权重表一致 |
| 百科含图书+维基 | 来源 census + decode 指纹 + 200 个采样器式随机窗口（books 10 / enc0x 69 / zhwiki 121）全过 |

---

## 5. 维基/图书 shard 划分（供 `corpus-knowledge-cpt`，只写结论、不建目录）

`new_encyclopedia` 在 manifest 里没有 `source` 字段，但 **shard 文件名前缀已编码来源**，本节用「文件名前缀（权威）+ decode 指纹」双重确认。实际是 **57 个 shard / 2,716,667,336 token，分 3 组**：

| 来源组 | 文件名前缀 | shard 数 | token | 占百科桶 | 内容特征 |
|---|---|---:|---:|---:|---|
| **中文维基** | `zhwiki_clean__zhwiki_p0_*` | **36** | **1,725,200,068** | **63.5%** | 维基条目：标题式首段 + 参考文献/外部链接/参见/注释；繁体为主 |
| 扫描图书 | `books_zh2__*` | 2 | 251,998,208 | 9.3% | `books_zh2__train.bin` 249,998,208 + `books_zh2__val.bin` 2,000,000；扫描图书（理科教材为主，混法律文书/古籍） |
| 百科条目 enc0x | `encyclopedia__enc0x_*` | 19 | 739,469,060 | 27.2% | 条目式中文百科（植物/药物/机械/人物/铁路等），**不是图书** |

- 校验：36 + 2 + 19 = 57 shard；1,725,200,068 + 251,998,208 + 739,469,060 = **2,716,667,336** = manifest `new_encyclopedia.train_tokens`。
- 维基 36 个 shard 是**连续编号**：`zhwiki_clean__zhwiki_p0_0001.bin` … `zhwiki_clean__zhwiki_p0_0036.bin`（除 `0017`=24.2M、`0036`=33.0M 外，每个 48.0–49.9M token）。
- 图书 2 shard：`books_zh2__train.bin`、`books_zh2__val.bin`。
- enc0x 19 shard：`encyclopedia__enc00_000..005`（6）、`enc01_000..002`（3）、`enc02_000..001`（2）、`enc03_000..002`（3）、`enc04_000..002`（3）、`enc05_000..001`（2）。
- **可直接读取的清单**（绝对路径 + token，按组）：`/root/autodl-tmp/_anneal_fix_20261211/encyclopedia_shard_groups.json`；键 `groups.zhwiki_clean.files` / `groups.books_zh2.files` / `groups.encyclopedia_enc0x.files`。切片/软链只需按该 JSON 取文件。

> 口径订正：lead 早前消息里的「33 个 shard / 维基 1.79B / books_zh2 0.93B」与 manifest 实际不合；**最终 B 方案按 manifest 口径：维基 1.725B（36 shard，63.5%）、books+enc0x 0.991B**。若 `corpus-knowledge-cpt` 需要「维基 + 图书」两片：维基片 = 36 个 `zhwiki_clean__*`（1.725B）；图书片 = `books_zh2__*`（0.252B），如需条目式百科再加 `encyclopedia__enc0x_*`（0.739B）。

---

## 6. 风险与未做

1. **20 桶移出 CPT → 依赖 SFT 消费**：`replay_math`/`new_foreign_math`/`new_math_zh`/`new_reason_zh`/`new_law_zh`/`instr`/`agent_traj`/`table_rag`/`new_dialogue_zh`/`new_oss_zh`/`new_behavior`/`new_api_know`/`new_bio_zh`/`new_letter*`/`new_user_dialogue`/`new_instr_zh`/`new_story_zh`/`new_fiction_zh`/`new_project_code` 在本轮退火中 **0 token**；若 SFT 不接这些数据，它们就完全闲置。同时 CPT 不再学习指令/工具/表格格式——这是 lead 的明确取舍（格式学习交给 SFT）。
2. **内容级清洗未做（audit K3/K7/K8/K9/K13 列为后续）**：`replay_code` 42.7% 许可头、22% test 文件、7.8% 文件副本仍在（权重已降到 8%）；`new_zh` 仍有 SEO 榜单页；`new_k12` 55% 1024 硬切、16.8% 招生 SEO 页仍在（池仅 13.5M、权重 0.5%）；`new_edu_zh` 广告页、`new_zh_tech` chat/导航段仍在（0.5%）。**B 方案用「移出/降权」规避，不是清洗**；建议下一轮按 K3/K7/K8/K9 重建后再二次调权（只改 manifest/重建小桶，不必动大桶）。
3. **百科 40% 是本次最大权重**：0.936 遍，其中维基约 1.61B token（≈0.94 遍）、图书+enc0x 约 0.93B；若维基条目碎片化（85% 结尾非句末标点）影响事实学习，可把 `enc0x` 单独降权（需按 shard 重建 manifest，`encyclopedia_shard_groups.json` 已备好）。
4. **英文/回放**：`replay_en` 5.5% = 349.6M，仅覆盖 12.5B 池的 2.8%（绝对量≈旧 run 的 267M，略高）；`new_foreign_en` 4.0% = 254.3M（0.373 遍）。若英文评测掉点，优先从 `new_zh`（1.76B，0.39 遍）回收。
5. **`new_zh` 0.39 遍**：不会再出现旧版 6.5 遍「背语料」式复读；语感供给靠 1.76B 的 1 遍内均匀覆盖。
6. **`new_zh_tech` 0.83 遍**（lead 认可）：低事实值桶，保留 0.5% 只为技术语感。
7. **软链依赖**：依赖 `code18d` 原位且其二级软链可解析；若被清理/移动即断链（`_VERIFY.json` 的 `all_bucket_symlinks`/`no_broken_shards` 可复检）。
8. **审计 K15③「zhwiki shard ≥37」**：manifest 实际只有 36 个 `zhwiki_clean__*` shard（1.725B），已全部纳入；源目录没有第 37 个，无法凑数。
9. **manifest 未逐桶写 `src_tokens/kept_tokens/filter_rule`**（K1 的元数据要求）：本版 `train_tokens` 即全量池（未过滤），语义等价；为不动已 `_READY` 的 manifest，未追加字段。

---

## 7. 交付物与复现

- 远端产物：`/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed/`
  - `manifest.json`（`corpus_version=v8ianneal-fixed-20261211`，33 profiles，Σweight=6,356,495,232，notes 已写入 B 方案说明）
  - `<bucket>` × 33（目录软链）
  - `_VERIFY.json`（19 项结构/账本/sampler/百科指纹/验收验证）
  - `_ACCEPT.json`（A/B/C 验收：`ok=true`、`sample_wiki_ratio=0.635043`、逐桶 passes、分组比例、`qa_format_buckets_zero=true`）
  - `_READY`（最终标记，仅在 `_VERIFY` 与 `_ACCEPT` 均通过后写入）
- 脚本（002 上 `/root/autodl-tmp/_anneal_fix_20261211/`，本地 `%TEMP%\corpusfix\`）：
  - `s2_build.py`：建软链 + 初版 manifest + 源 shard 校验
  - `s5_finalize.py`：按权重表改写 manifest（校验 Σ=T、验收桶地板）
  - `s3_verify.py`：独立验证，`--ready` 才写 `_READY`
  - `s9_accept.py`：A/B/C 验收自证 → `_ACCEPT.json`
  - `s10_notes.py`：manifest notes 定稿（去掉草稿标记）
  - `weights_final.json`：最终权重表；`encyclopedia_shard_groups.json`：维基/图书/enc0x shard 清单
- 复检（只读，不写 `_READY`）：`/root/miniconda3/bin/python /root/autodl-tmp/_anneal_fix_20261211/s3_verify.py`
- 训练侧：`V2_CORP=/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed`，`V2_RANDOM_OFFSET=1`（默认）；`SAMPLER_SELFTEST=1` 会打印 33 个 profile，其中 20 个权重 0。

参考：`docs/data/pretrain-fact-density-20261211.md`、`docs/data/bucket-audit-20261211.md`。

---

## 8. 与 bucket-auditor2 整改项（K1–K15）对照

> lead 最终裁定：**权重层面全落地**，内容级清洗列为后续；B 方案以「移出/降权」规避格式污染。

| 项 | 要求摘要 | 本次状态 |
|---|---|---|
| K1 | 禁止每桶头部 200M 截断，用 code18d 全量 | ✅ 全量池软链，26.475B；`train_tokens` = 全量 |
| K2 | 百科 code18d 全量、维基 ≥50%、权重 40%（≈0.94 遍） | ✅ 权重 40.0%、维基 63.5%、0.936 遍 |
| K3 | 段落级删角色/问答/工具前缀 | ⏭ 后续（B 方案直接移出相关桶，CPT 内 QA 格式 = 0%） |
| K4 | CPT 问答形训练量 ≤2.5% | ✅ 0%（math 三桶 + instr 等全 0） |
| K5 | `agent_traj` 移出 | ✅ 权重 0 |
| K6 | `table_rag` 移出 | ✅ 权重 0 |
| K7 | `replay_code` 去重/去许可头后 6.0% | ⚠ 权重降至 8.0%，内容清洗后续 |
| K8 | `new_foreign_code` 4.5% 并清洗 | ⚠ 权重 4.0%，内容清洗后续 |
| K9 | `new_k12` 过滤 SEO/扩池到 100–200M | ⚠ 池未扩（13.5M），权重 0.5%（2.36 遍）；过滤后续 |
| K10 | `new_law_zh` 移出（推荐） | ✅ 权重 0 |
| K11 | `new_project_code` 移出 | ✅ 权重 0 |
| K12 | behavior/tech/math/reason/oss/api/bio/letter/dialogue/story/fiction 处理 | ✅ 除 `new_zh_tech` 0.5% 外全部 0；tech 保留 0.5%（chat/导航过滤后续） |
| K13 | `replay_zh` 去 wikitext 后 0.8% | ⚠ 权重 1.0%，未过滤 wikitext |
| K14 | 建议权重总表 | ✅ 已被 lead B 方案替代（本报告 §2.4） |
| K15 | 自查清单 | ⚠ ① 全量 ✅；② QA 桶 0 ✅（其余桶未逐篇 grep）；③ 36 shard 全在（无第 37 个）；④ 1024 硬切未单独统计；⑤ `total_train_tokens` 与 shard 字节**完全一致** ✅；⑥ agent/table 权重 0 ✅ |

---

## 9. 变更记录（同日三次回调）

1. **初版（27.5% 百科）**：以 6.36B 重标定，百科 27.5%、中文网页 22.0%、代码 15.0%、四小桶 8.0%，22 个池 <200M 桶 ≥1 遍。
2. **lead C 门槛回调**：英文 ≤7%、数学 ≤4% 不达标 → 按 lead 精确算术削 `replay_math`/`replay_en`，转给百科与小事实桶。
3. **B 方案（最终）**：bucket-audit 报告到达后，lead 裁定 20 个 QA/指令/工具/自快照桶 **CPT 权重 0**（只留 SFT），百科提到 **40.0%**、new_zh 27.7%、代码 12.0%、英文 9.5%、中文网页 31.7%；0.5% 取整差额由 `new_zh` 吸收。最终 `_ACCEPT.json` `ok=true`，`_READY` 已写。

*本报告只改 manifest/软链/标记，未重建任何 bin、未 commit。*

