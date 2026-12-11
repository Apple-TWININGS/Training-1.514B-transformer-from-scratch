# v8h 语料台账（2026-12-05）

> 当前训练：002 `corpus-v2-full-v8h`，12.50B 权重；从 resume93 起带 `--mix` 跑到退火点。
> 本表由 manifest 全量 token/EOS 统计 + 每桶 800 篇抽样审计生成；旧 v8g 台账保留为历史版本。

## 一、总表（token 为实际 bin 统计）

| 桶 | 权重B | 数据B | epoch | shards | tokens | EOS/篇 | 作用 |
|---|---:|---:|---:|---:|---:|---:|---|
| `new_zh` | 4.590 | 4.600 | 0.998 | 46 | 4,600,000,007 | 2305.6 | 续训主粮：CWT/OpenCSG 过滤政治/新闻后的中文（4.6B） |
| `new_zh_mnbvc` | 2.343 | 2.222 | 1.054 | 23 | 2,222,000,734 | 1428.6 | MNBVC 清洗博客/书籍/论坛/维基等，93% 基座未见；过滤政治/低质 |
| `new_dialogue` | 0.250 | 0.250 | 1.000 | 3 | 250,000,043 | 18803.1 | dialog_zh3 自然口语对话（LCCC 风格，晚于 93% 快照） |
| `new_foreign_en` | 0.680 | 0.682 | 0.997 | 4 | 682,343,004 | 2158.2 | FineWeb-Edu 100BT，已与 replay_en 文档级去重 |
| `new_foreign_code` | 0.782 | 0.782 | 1.000 | 8 | 781,733,230 | 978.4 | codeparrot 过滤：AST/def-class/去 license 主导 |
| `new_foreign_math` | 0.490 | 0.492 | 0.996 | 5 | 492,211,157 | 330.7 | OpenMathReasoning CoT，problem+解答，去 <think> |
| `new_encyclopedia` | 0.400 | 0.739 | 0.541 | 19 | 739,469,060 | 1496.9 | 中文百科条目 |
| `replay_en` | 0.800 | 12.527 | 0.064 | 17 | 12,526,861,023 | 918.4 | corpus-v21 en_edu + dl_en 回放 |
| `replay_code` | 0.800 | 9.302 | 0.086 | 44 | 9,302,396,990 | 313.2 | corpus-v21 dl_code/dl_code2/code_add 回放 |
| `replay_math` | 0.400 | 1.689 | 0.237 | 19 | 1,689,357,738 | 700.7 | replay_math_dedup2 回放 |
| `replay_zh` | 0.157 | 0.157 | 0.999 | 2 | 157,079,371 | 1469.9 | zhwiki 过滤命名空间/访谈/模板 + 简体页，已降权 |
| `agent_traj` | 0.100 | 0.380 | 0.263 | 39 | 380,050,805 | 3259.3 | DSH 工具轨迹，只保护格式 |
| `table_rag` | 0.120 | 0.411 | 0.292 | 46 | 410,533,015 | 8373.4 | 表格 RAG/CSV 聚合 |
| `instr` | 0.200 | 0.200 | 1.000 | 1 | 199,998,510 | 765.5 | user/assistant 指令种子 |
| `new_behavior` | 0.038 | 0.039 | 0.982 | 1 | 38,699,946 | 4624.6 | 工具/行为格式样本 |
| `extra_knowledge` | 0.300 | 0.300 | 1.000 | 2 | 300,001,619 | 1047.0 | v6d 知识补充 |
| `extra_zh_story` | 0.050 | 0.099 | 0.506 | 1 | 98,898,120 | 1703.2 | 知乎长文，低权重 |

合计：**权重 12.50B / 数据 34.87B / epoch_max 1.054**；replay（en+code+math+zh）约 **2.157B（17.3%）**。

## 二、v8g → v8h 的改动

| 项 | v8g | v8h |
|---|---|---|
| new_zh | 6.422B（CWT/OpenCSG，政治/新闻 38.1%） | **拆成 4.590B ladder + 2.343B MNBVC**；政治抽样降到 9.6% |
| 新英文 | 0.680B，28.9% 与 replay 重复 | 0.680B，**文档级全量去重后**，抽样重叠 0 |
| 新代码 | 1.200B codeparrot | **0.782B 过滤版**（license/URL/无代码剔除） |
| 新 CoT | 0.490B | 0.490B（OpenMathReasoning 26 片） |
| 对话 | 无 | **0.250B new_dialogue**（dialog_zh3） |
| replay_zh | 0.500B（86.8% 繁体 + 模板/访谈） | **0.157B 简体过滤版**，降权 |
| replay 占比 | 20.0% | 17.3% |

## 三、抽样质量与重复检查

| 桶 | 指标 | 结果 |
|---|---|---:|
| `new_zh` | 政治命中 / 繁体文档率 | 9.6% / 0.0% |
| `new_zh_mnbvc` | 政治命中 / 繁体文档率 | 15.6% / 0.0% |
| `new_dialogue` | 问/答格式 / CJK | 100.0% / 72.1% |
| `replay_zh` | 繁体文档率 / wiki 模板命中 | 16.8% / 0.0% |
| `new_foreign_code` | AST 可解析（样本） / module-like / license 命中 | 79.8% / 100.0% / 3.1% |

**跨桶文档级重叠（每桶 1500 篇抽样，整篇 token hash）**：
- `new_zh->new_zh_mnbvc`：shared **0** / 1500（a 0.0%，b 0.0%）
- `new_zh->replay_zh`：shared **0** / 1500（a 0.0%，b 0.0%）
- `new_zh_mnbvc->replay_zh`：shared **0** / 1500（a 0.0%，b 0.0%）
- `new_dialogue->new_zh_mnbvc`：shared **0** / 1500（a 0.0%，b 0.0%）
- `new_foreign_code->replay_code`：shared **0** / 1500（a 0.0%，b 0.0%）
- `new_foreign_en->replay_en`：shared **0** / 1500（a 0.0%，b 0.0%）
- `new_foreign_math->replay_math`：shared **0** / 1500（a 0.0%，b 0.0%）

**逐桶 EOS**：见总表 tokens/EOS 列；所有 profile 均 1 doc 1 EOS，没有零 token。

## 四、已知问题 / 备注

- `replay_zh` 过滤后仍有 **16.8% 文档含繁体**（只留繁字比例低的页），不是 0；如果后面还嫌，需要 OpenCC 转换或换简体源。
- `new_foreign_code` 抽样 AST 通过 **79.8%**（高于过滤前的 85.5% 口径不可直接比；这里样本更偏向有效代码）；module-like 100%，license 3.1%。仍不是 100% 可执行。
- `new_zh` 过滤后政治命中从 38.1% 降到 **9.6%**；MNBVC 仍 15.6%，但都比原来低。
- `new_zh_mnbvc` epoch **1.054**，是唯一 >1.0 的桶；没有超过 1.3 的桶。
- 本次审计是抽样审计，不等于全量去重；新英文/代码/数学在入库前已做过全量文档级去重或过滤。
- 语料路径：`/root/autodl-tmp/corpus-v2-full-v8h`；过滤源：`v8h_*`。

## 五、EOS / 重复 / 学科抽样（2026-12-05 09:35 追加）

### EOS

- new_zh / new_zh_mnbvc / new_dialogue / new_foreign_en / new_foreign_code / new_foreign_math / replay_zh：**docs == EOS**，empty EOS 0，short doc 0；
- 全量 280 个 bin 尾部扫描：发现 **8 个 replay_code/code_add 分片末尾缺 EOS**，已补 `EOS=1`（每个 +1 token，共 +8 token），复扫尾部全部为 EOS；
- 最长文档：new_zh 106k token、MNBVC 304k token（书籍/长文，正常，非 EOS 缺失）。

### 重复

| 桶 | 篇内 13-gram 重复率 | 备注 |
|---|---:|---|
| new_zh | 1.66% | 新闻/网页轻度重复 |
| new_zh_mnbvc | 0.13% | 干净 |
| new_encyclopedia | 0.70% | |
| extra_knowledge | 0.15% | |
| new_dialogue | 1.23% | 口语重复 |
| replay_zh | **7.84%** | wiki 模板/infobox 重复 |
| new_foreign_code | **10.36%** | license/import 样板重复 |

- 跨桶抽样（每桶 1500 篇整篇 hash）：7 对全部 **shared 0**（new_zh↔MNBVC、↔replay_zh、code↔replay_code、en↔replay_en、math↔replay_math 等）。

### 学科覆盖（强关键词抽样，1200 篇/桶）

| 学科 | new_zh | MNBVC | new_encyclopedia |
|---|---:|---:|---:|
| 语文 | 5.0% | 1.3% | 0.7% |
| 历史 | 13.6% | 11.3% | 20.8% |
| 地理 | 6.1% | 4.7% | 6.0% |
| 心理学 | 8.5% | 7.0% | 1.7% |
| 物理 | 9.4% | 6.2% | 2.0% |
| 化学 | 10.4% | 5.7% | 2.0% |
| 生物 | 12.2% | 8.8% | 3.3% |
| 计算机 | 6.2% | 4.8% | 1.2% |

**判断：有零散覆盖，但没有系统性教材/课本体。** 抽样实际内容以新闻、宗教、法律文书、生活/科普文章为主，学科词命中多为顺带出现；若目标是"语文/历史/地理/心理/物化生/计算机"的成体系知识，需要单独加 `new_subject`（教材/教辅/百科学科条目）0.5–1B，而不是继续从 CWT/MNBVC 里捞。
