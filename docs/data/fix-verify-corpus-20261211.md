# 独立核验：退火语料 `corpus-v2-full-v8ianneal-fixed`

- 核验人：独立子代理 `verify-corpus`（只信原始数据，不采信实现方报告）
- 核验时间：2026-12-11 04:48–05:20（CST），002 上 `step 200,750 → 220,250` 退火训练运行中
- 核验对象：`/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed/`（33 桶软链 + `manifest.json`）
- 对照基准：`/root/autodl-tmp/corpus-v2-full-v8ianneal-code18d/`（全量池）、`/root/autodl-tmp/corpus-v2-full-v8ianneal-clean/`（审计指认的 200M 截断版）
- 方法：对 `manifest.json` 原始数字自行重算；对 bin 直接按 `uint16` 解码（`/root/miniconda3` 的 `tokenizers 0.23.2`，tokenizer = `/root/autodl-tmp/tokenizer65k/tokenizer.json`；bin 无头，纯 uint16 LE，EOS=1）；233 个 shard 全量 `stat`（只读元数据，不扫内容）；`/proc/<pid>/environ` 与训练日志确认运行态。
- 全程只读：未写入、未删除、未修改 002 上任何文件；本地脚本只落在 `/tmp`（已核验路径，无 `rm`/`mv`/重定向到语料目录）。

## 0. 结论（TL;DR）

**真修复。** 四项硬指标全部通过，且当前训练进程确实在用这份语料。

| 项 | 结论 | 一句话证据 |
|---|---|---|
| A 维基进来 | ✓ | `new_encyclopedia` 57 片 = zhwiki 36 片（1,725,200,068 tok，63.50%）+ enc 19 片（739,469,060）+ books 2 片（251,998,208）；抽样 38 篇 zhwiki 全部是维基页面，28/38（73.7%）是条目正文形态 |
| B 20 毒桶为 0 | ✓ | 恰好 20 个桶 `sample_weight=0`，无漏网；抽 3 桶解码为 CoT/工具轨迹/user-assistant 指令格式 |
| C 权重/遍数 | ✓ | Σ=6,356,495,232 **精确相等**；百科 40.0000%、中文网页 31.7000%、代码 12.0000%、英文 9.5000%、数学 0；subject/edu/k12 = 1.37/2.04/2.36 遍 |
| D 无偷偷截断 | ✓ | 233 个 shard 全部存在、`size/2 == manifest tokens` 零例外；总字节 52,949,814,424 与 code18d **逐字节相等**（数据零改动，纯软链） |

三条保留意见（不影响“修复为真”，但影响“质量/措辞”）：

1. **`zhwiki_clean` 里约 26% 是维基项目命名空间页**（存废讨论、侵权模板、Draft、RfA 投票、Lua 模块），不是条目正文。维基确实进来了，但“百科纯度”被这些页稀释。
2. **“所有 <200M 池的桶 ≥1 遍”的措辞不成立**：`replay_zh` 0.4047 遍（池 157.1M）、`extra_zh_story` 0.6427 遍（池 98.9M）、`new_zh_tech` 0.8284 遍（池 38.4M）。其中 `new_zh_tech` 在 `_ACCEPT.json` 里已声明并按 lead ruling 接受，前两个未被声明。任务书硬性要求的三桶（subject/edu/k12）均 ≥1，成立。
3. **`books_zh2`（252M，占百科池 9.28%）不是“书籍百科”**：抽到的是 OCR 物理教材、法院判决书/裁定书、论文摘要、论坛问答贴；计入“百科 40%”略高估语义质量。

---

## 1. A. 维基是否真的进来了

### A1. `new_encyclopedia` 57 个 shard 的来源（按文件名前缀）

| 类别 | shard 数 | token（manifest 原始值） | 占 2,716,667,336 池 |
|---|---|---|---|
| `zhwiki_clean__zhwiki_p0_0001..0036.bin` | 36 | **1,725,200,068** | **63.50%** |
| `encyclopedia__enc00_000..enc05_001.bin`（enc00–enc05） | 19 | 739,469,060 | 27.22% |
| `books_zh2__train.bin` + `books_zh2__val.bin` | 2 | 251,998,208 | 9.28% |
| 合计 | **57** | **2,716,667,336** | 100% |

- 与声称的「维基 1.725B / 63.5%」**完全吻合**（1,725,200,068 / 2,716,667,336 = 63.5043%）。
- shard 文件名与磁盘实际目录 `ls` 逐一比对：`dir_files == manifest_shards`，57/57 命名一致，无多余文件。
- 软链最终落点：`fixed/new_encyclopedia` → `code18d/new_encyclopedia` → 真身 `/root/autodl-tmp/zhwiki_clean/zhwiki_p0_*.bin`（36 片）等；即维基是从 `zhwiki_clean` 直接读原始 bin，不是重新打包的副本。

### A2. 60 篇随机 decode（38 zhwiki / 16 enc / 6 books，按 token 份额配额；跨不同 shard、bin 内随机字节偏移）

判定规则：`== 标题 ==` 式标题、参考文献/外部連結/分類、`wikitable`/`{| |}`、条目首句定义（"X 是…"）、infobox 字段、项目命名空间特征（`存废讨论`/`侵权`/`Draft:`/`Lua 模块`）。

| 来源类 | 抽样数 | 维基页面 | 条目正文形态 | 项目页/模板/模块 |
|---|---|---|---|---|
| zhwiki_clean | 38 | **38/38 (100%)** | **28/38 (73.7%)** | 10/38 (26.3%) |
| encyclopedia enc | 16 | — | 16/16 (100%) 百科条目 | 0 |
| books_zh2 | 6 | — | 6/6 连续文档（教材/论文集/判决书/论坛贴），**0 篇维基** | — |

- 60 篇**全部是连续长文档，没有一篇是 QA/指令/对话格式**（0/60）——即该桶没有被毒桶格式污染。
- zhwiki 侧的 10 篇非条目页：`存废讨论`×4、`RfA 解任投票`×1、`疑似侵犯版权`模板×2、`Draft:`/`Wikipedia:请求建立条目`×2、Lua `Module:Statistical/RUS-SMO`×1。

10 个片段样本（8 条条目正文 + 2 条负样本，均从固定版 bin 直接解码）：

```text
[zhwiki_0001 off=64885642] 《資治通鑑》，簡稱《通鑑》，是中國著名古典編年史、北宋司馬光所主編的長篇編年體史書，共294卷，三百萬字……
[zhwiki_0002 off=19746582] 賽義德鲁霍拉·穆斯塔法维·穆萨维·霍梅尼（…），伊朗伊斯蘭教什叶派大阿亚图拉，1979年伊朗伊斯蘭革命的政治和精神领袖……
[zhwiki_0003 off=13908708] 馬庫斯·圖利烏斯·西塞罗（…），是罗马共和国晚期的哲学家、政治家、律师、作家、雄辩家……
[zhwiki_0005 off=39138604] 伯奇和斯溫納頓-戴爾猜想（…）又稱伯奇-斯溫納頓-戴爾猜想，簡稱BSD猜想，是現代數學最重要的未解問題之一……
[zhwiki_0008 off=84004020] 原始佛教（primitive Buddhism），在對佛教的研究中被使用的術語，指的是處於從佛家創立者瞿曇開始宣揚佛法……
[zhwiki_0014 off=80905918] 《聲夢傳奇2》（…）為香港電視廣播有限公司於2022年製作的歌唱選秀節目，是《聲夢傳奇》系列的第二季……
[zhwiki_0019 off=45310958] 冀察热辽是1945年10月下旬-1948年11月，中国共产党在河北省、察哈尔省、热河省、辽宁省一带设置的兵团级建制区划……
[zhwiki_0021 off=19134144] 日本广播联合体（…），简称JC，是日本的一个负责转播奥运会、世足賽等重大国际体育赛事的广播电视联合体……
[zhwiki_0011 off=86244668] __NOINDEX__\n请阅读Wikipedia:如何降低條目被提交刪除的可能性和Help:關注度……（存废讨论页，负样本）
[zhwiki_0035 off=39221086] return { -- Модуль:Statistical/RUS-SMO\n['Источники'] = {……（Lua 模块，负样本）
```

### A3. 旧 clean 语料同位置对比（审计指认的截断版）

`corpus-v2-full-v8ianneal-clean/new_encyclopedia/` 只有 2 个重新打包的 shard：

| | 旧 clean | 修复版（=code18d 全量） | 比例 |
|---|---|---|---|
| shard 数 | 2（`new_encyclopedia-000/001.bin`） | 57 | — |
| 字节 | 398,423,040 | 5,433,334,672 | 7.33% |
| token | **199,211,520** | **2,716,667,336** | **7.33%** |

从旧 clean 的 2 个 shard 随机解码 10 篇（跨 2 片、10 个不同偏移）：**0/10 是维基**。实际内容为《大气声学》教材节选、李大钊全集/国家图书奖书评、汇编语言教材附录、湖北/烟台/上海/北京法院判决书与裁定书、期刊摘要。原因很直接：截断版只保留池子头部，而池内顺序是 books → enc → zhwiki，维基 36 片全部位于尾部，被整体切掉。

旧 clean 全语料 `total_train_tokens = 5,043,123,019`，仅为全量 26,474,907,212 的 19.0%；33 个桶里 **25 个桶 token 少于全量池**，其中 9 个大桶被压在 1.85–2.02 亿 token（`instr` 197.8M、`new_zh` 199.9M、`replay_en` 199.2M、`new_encyclopedia` 199.2M、`table_rag` 202.1M 等），与“LIMIT=200M/桶 头部截断”的审计结论一致。修复版把这一层彻底去掉：不再有中间重打包副本，全部回到 code18d 全量池。

---

## 2. B. 20 个“毒桶”是否真的为 0

从 `manifest.json` 逐桶读 `sample_weight`，`=0` 的桶**恰好 20 个**（且非零桶与 13 个白名单桶一一对应，无漏网、无多杀）：

```
new_letter, new_instr_zh, new_project_code, new_user_dialogue,
new_foreign_math, replay_math, agent_traj, table_rag, instr,
new_behavior, new_math_zh, new_reason_zh, new_dialogue_zh,
new_story_zh, new_law_zh, new_oss_zh, new_bio_zh, new_api_know,
new_letter_zh, new_fiction_zh
```

被置 0 的桶仍在盘上保留 2,534,605,682 token（其中 replay_math 831.6M、new_foreign_math 492.2M、table_rag 410.5M、agent_traj 287.2M、instr 200.0M、new_math_zh 96.3M），这些数据仍在盘上、只是权重为 0，留给 SFT——与“移出预训练而非删除数据”的设计一致。

3 个毒桶各抽 2 篇解码（bin 内随机偏移，只读 512KB/次）：

```text
[replay_math off=1083260326] <|begin_of_thought|>\nOkay, I need to solve this problem where I have to find the minimum number of clicks required to watch all the videos…
[replay_math off=486693442]  问题：We define two sequences of vectors ... Find v1+v2+…  解答：（数学 CoT，逐步推导）
[agent_traj off=341254348] 【任务】读取 data/expenses.csv，统计销售额大于 50 的项目有几个，写入 out/count.txt 并回答。\n【第1步】思考：…调用：{"tool": "read_file", "args": …}【观察】…
[agent_traj off=562506832] 【任务】读取 data/sales.csv…【第1步】…调用：{"tool": "read_file", …}（与上一条同模板，仅数据不同）
[instr off=145115092] user: Create a program using Clojure that can perform statistical analysis on a CSV file…\nassistant: …
[instr off=25097658] user: Create a Kotlin-based Android mobile application that makes use of the Google Speech Recognition API…\nassistant: I am not able to create mobile applications…
```

补充抽了 `new_foreign_math`（`问题：… 解答：…` 数学 CoT）与 `new_reason_zh`（`问：… 思考：…` 中文推理），格式同类。**结论：置 0 判断正确，这些桶确实是 QA/CoT/工具轨迹/指令格式，不适合当退火预训练正文。**

---

## 3. C. 权重表与遍数

### C1. Σ sample_weight 精确重算

- 逐桶整数相加：**Σ = 6,356,495,232**
- `manifest.total_sample_weight` = **6,356,495,232**，差 **0**（全部 33 个权重均为整数，无浮点，raw JSON 中 `"sample_weight": 0` 或整数字面量，不存在四舍五入空间）
- 交叉验算：`Σ train_tokens = 26,474,907,212 == manifest.total_train_tokens`；`Σ shard tokens` 同样 = 26,474,907,212。

### C2. 分组占比（按 manifest 原始整数重算）

| 组 | 桶 | weight | 占比 |
|---|---|---|---|
| 百科 | new_encyclopedia | 2,542,598,093 | **40.0000%** |
| 中文网页 | new_zh + new_zh_mnbvc + new_zh_tech | 1,760,749,180 + 222,477,333 + 31,782,476 = 2,015,008,989 | **31.7000%** |
| 代码 | replay_code + new_foreign_code | 508,519,619 + 254,259,809 = 762,779,428 | **12.0000%** |
| 英文 | replay_en + new_foreign_en | 349,607,238 + 254,259,809 = 603,867,047 | **9.5000%** |
| 数学 | replay_math + new_foreign_math + new_math_zh | 0 | **0.0000%** |
| 其余小/事实桶 | new_subject + new_edu_zh + replay_zh + extra_zh_story + new_k12 | 432,241,675 | 6.8000% |
| 合计 | | **6,356,495,232** | 100.0000% |

### C3. 逐桶遍数 `passes = weight / train_tokens`（13 个非零桶）

| 桶 | weight | 池（train_tokens） | passes | 占比 |
|---|---|---|---|---|
| new_encyclopedia | 2,542,598,093 | 2,716,667,336 | 0.9359 | 40.00% |
| new_zh | 1,760,749,180 | 4,511,379,759 | 0.3903 | 27.70% |
| replay_code | 508,519,619 | 1,200,001,525 | 0.4238 | 8.00% |
| replay_en | 349,607,238 | 12,526,861,023 | 0.0279 | 5.50% |
| new_foreign_code | 254,259,809 | 781,733,230 | 0.3253 | 4.00% |
| new_foreign_en | 254,259,809 | 682,343,004 | 0.3726 | 4.00% |
| new_zh_mnbvc | 222,477,333 | 1,041,141,127 | 0.2137 | 3.50% |
| new_subject | 158,912,381 | 116,262,003 | **1.3668** | 2.50% |
| new_edu_zh | 114,416,914 | 56,097,519 | **2.0396** | 1.80% |
| replay_zh | 63,564,952 | 157,079,371 | 0.4047 | 1.00% |
| extra_zh_story | 63,564,952 | 98,898,120 | 0.6427 | 1.00% |
| new_zh_tech | 31,782,476 | 38,363,883 | 0.8284 | 0.50% |
| new_k12 | 31,782,476 | 13,473,630 | **2.3589** | 0.50% |

- 任务书硬性要求的三个被饿死小桶：**new_subject 1.3668 ✓ / new_edu_zh 2.0396 ✓ / new_k12 2.3589 ✓**（均 ≥1 遍）。
- 保留意见见 §0-2：`replay_zh`/`extra_zh_story`/`new_zh_tech` 三个 <200M 池的桶 <1 遍。
- 大池 <1 遍是设计使然（池子 4.5B/12.5B，预算只有 6.36B），不是截断。

### C4. 软链与 shard 数

- 33 个桶全部是软链，`realpath` 全部指向 `/root/autodl-tmp/corpus-v2-full-v8ianneal-code18d/<同名桶>`，**0 个断链**；除 `manifest.json`/`_ACCEPT.json`/`_READY`/`_VERIFY.json` 外无任何常规文件。
- 33 桶的 `ls` 文件集合与 manifest `shards` 命名集合**逐桶完全一致**（0 missing / 0 extra），shard 数与 code18d 相同：`new_zh 46`、`new_zh_mnbvc 23`、`new_encyclopedia 57`、`replay_en 17`、`new_foreign_code 8`、`new_foreign_en 4`、`new_foreign_math 5`、`new_subject 2`、`replay_zh 2`、`table_rag 46`，其余各 1。

---

## 4. D. 有没有偷偷截断

对 3 个大桶 + replay_code 逐 shard `stat`，与 code18d、旧 clean 三方对比：

| 桶 | 修复版 shards/bytes | code18d shards/bytes | 旧 clean shards/bytes | 修复版 vs code18d |
|---|---|---|---|---|
| new_zh | 46 / 9,022,759,518 | 46 / 9,022,759,518 | 2 / 399,815,652 | **完全一致** |
| replay_en | 17 / 25,053,722,046 | 17 / 25,053,722,046 | 2 / 398,312,318 | **完全一致** |
| new_encyclopedia | 57 / 5,433,334,672 | 57 / 5,433,334,672 | 2 / 398,423,040 | **完全一致** |
| replay_code | 1 / 2,400,003,050 | 1 / 2,400,003,050 | 2 / 371,796,008 | **完全一致** |

全语料层面：

- 233 个 shard 全部存在（`os.path.exists`），**missing = 0**
- 233 个 shard 的 `size_bytes // 2` 与 manifest 的 `tokens` **逐一相等**，**mismatch = 0**
- 全语料总字节 = **52,949,814,424**，÷2 = **26,474,907,212**，与 `total_train_tokens` 精确相等
- 修复版总字节与 code18d 总字节 **52,949,814,424 逐字节相同**（identical=True），且所有桶都是软链 → **bin 数据零改动，不存在重新生成/重新截断**

即：修复不是“重做一份数据”，而是“把 manifest 的权重与指向改回全量池”。这从根上消除了旧 clean 的头部截断（旧版 5.04B token / 新 26.47B token；旧版 `new_encyclopedia` 只剩 7.33% 且 0 维基）。

---

## 5. 运行态：修复是否真的在用（额外核验）

这一项任务书没要求，但“真实生效”必须看运行态，故补做：

- 训练进程 `/proc/445899`、`/proc/445977`（torchrun + 2 rank）环境变量：**`V2_CORP=/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed`**
- `ops/train/_v2_sampler.py` 的 `V2Sampler.__init__`：读 `<corp>/manifest.json` → 用 `sample_weight` 当桶权重（缺失才退回 `train_tokens`）→ `glob("*.bin")` 拿桶内全部 shard → `random_offset=1` 时**按 shard 字节大小加权随机选片 + 片内随机偏移**（正是这一点让 36 片维基按 63.5% 份额被均匀抽到，不再被顺序读饿死）。
- 本轮日志（`/root/_v7a2_anneal60.log`，04:36 启动）：
  - `续训：ckpt step 200750 · 已看 39.47B token`、`总 220,250 步`、`V2Sampler: 33 profiles @ …/corpus-v2-full-v8ianneal-fixed`
  - `SAMPLER_SELFTEST new_encyclopedia:39.7%` / 第二次 `39.8%`，`new_zh 27.4/28.0%`，20 个毒桶全部 `0.0%` —— 与我从 manifest 重算的 40.0%/27.7%/0 吻合（±0.3pp 为 2 万次抽样的有限样本噪声）
  - 实测 step 200,800–200,820 连续在抽 `new_encyclopedia`，说明该桶确实在被喂入。
- 时间线（从日志留存可见）：先跑 `code18d`（百科 20.0% 权重，replay_math 4.7% 等旧配比）→ 中间跑过 `corpus-v2-full-v8ianneal-clean`（即被审计的截断版）→ 现重启为 `fixed`。**当前 anneal 从 step 200,750 起吃的是修复版。**

---

## 6. 保留意见与风险

1. **维基内容纯度**：38 篇 zhwiki 抽样中 10 篇是项目页/模板/Lua 模块（存废讨论 4、侵权模板 2、Draft/Wikipedia 请求建立条目 2、RfA 1、Lua 模块 1）。这些页会按 63.5% 份额随 `new_encyclopedia` 进入训练。建议后续做内容层清洗（实现方也注明 K3/K7/K8/K9 内容清洗“deferred”）。
2. **“小桶 ≥1 遍”措辞**：`extra_zh_story`(0.643)、`replay_zh`(0.405)、`new_zh_tech`(0.828) 三个 <200M 池未达 1 遍；`new_zh_tech` 已被 `_ACCEPT.json` 显式接受，另两个未声明。若发布口径写“所有 <200M 桶 ≥1 遍”应改为“所有被饥饿的事实小桶（subject/edu/k12）≥1 遍”。
3. **`books_zh2` 语义**：252M token 实为 OCR 教材/判决书/论文/论坛贴，占“百科 40%”里 9.28%，会把“百科”质量往下拉；此外判决书属法律文书，与 `new_law_zh`（权重 0）存在重复主题。
4. **权重表是“离线手算”的**：`_ACCEPT.json` 的 `A_wiki_restored.sample_200doc_wiki_ratio_by_marker = 0.595` 与我从 shard 来源算的 0.635 有 4pp 差（标记法低估，因为 wiki 正文标题不带 `==`），两者都 ≥30% 阈值，不影响结论；但若以后要精确报告维基占比，应以 shard 来源的 63.50% 为准。
5. **本核验未做**：语义质量评分、去重/污染复审、val 集泄漏检查（val 排除逻辑走 `/root/autodl-tmp/val/v21b/val_index_clean.json`，日志显示排除 183,854 篇，我未复核其正确性）；也未对全部 60 桶做全量 decode（只抽样 ~80 篇）。

---

## 7. 复现方式（全部只读）

```bash
# 1) 权重/遍数/分组：从 manifest 原始 JSON 重算
python3 - <<'PY'
import json
m=json.load(open('/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed/manifest.json'))
print(sum(int(p['sample_weight']) for p in m['profiles'].values()))   # 6356495232
print(sum(p['train_tokens'] for p in m['profiles'].values()))          # 26474907212
PY

# 2) 磁盘一致性：233 片逐一 stat，size//2 == tokens
# 3) 抽样解码：uint16 直读 + tokenizers.Tokenizer.from_file(tokenizer65k/tokenizer.json)
# 4) 运行态：tr '\0' '\n' < /proc/<torchrun-pid>/environ | grep V2_CORP
```

（本地核验脚本：`%TEMP%\vc\sample_enc.py`、`probe4.py`、`poison.py`、`final_probe.py`，仅落在本机临时目录与 002 的 `/tmp`，未触碰语料目录。）
