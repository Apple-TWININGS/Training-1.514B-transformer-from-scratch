# corpus-v2-full-v8 语料审计（独立抽样，2026-12-04）

> 审计对象：`/root/autodl-tmp/corpus-v2-full-v8`（002 训练机），用于 CPT v8。
> 方式：**只读 + 轻量抽样**，未改语料、未动训练进程、未 git commit。
> 抽样脚本与原始结果在远端 `/tmp/v8_audit.py`、`/tmp/v8_audit.json`（70 KB）、`/tmp/v8_audit.log`；本机只在临时目录保留副本。
> 本报告是本次唯一写入仓库的文件。

---

## 0. 结论（先看这 6 条）

1. **`new_foreign_en` 基本不是"新"英文数据，而是 `replay_en` 的重复**：它第 1 个分片（50,002,731 token / 46,987 篇）**100%** 出现在 `replay_en` 的 `en_edu_00` 前 80M token 内；两者的 64 KB 文件头逐字节相同；抽样窗口还命中一段 **2,126 篇连续同序文档**。抽样窗口 13-gram 重叠 **6.27% / 6.27%**、整文档重叠 **5.55% / 5.65%**；换一组随机窗口重测同一对只剩 0.49%（说明抽样值强烈依赖窗口是否落进重复区，真实重复远高于此）。**该桶 0.8B 权重（6.4%）实质是 replay。**
2. **`new_foreign_code` 与 `replay_code` 同源**：其 batch1 的 7 个分片共 **315.1M token（占该桶 12.2%）与 `replay_code/dl_code-000.bin` 前 630 MB 逐字节相同**；两桶 13-gram 重叠 **13.58% / 11.05%**（全表最高）。**该桶 0.5B 权重（4.0%）有相当部分是 replay。**
3. **`replay_math` 有整片重复**：`cot_math_0004/0005/0006` 与 `0001/0002/0003` **md5 完全相同** → **138.06M token（桶内 7.55%）重复**；抽样窗口 pooled token-sha1 重复率 **2.62%**（1,594/60,904 篇）。这是打包 bug，需删片重建。
4. **其余桶的跨桶重叠**：`new_zh` 与任何桶的 13-gram 重叠都 ≤ **0.033%**（干净）；wiki 系三对（`extra_knowledge`↔`new_encyclopedia` 9.48%/9.95%、`new_encyclopedia`↔`replay_zh` 3.3–3.6%、`extra_knowledge`↔`replay_zh` 2.78–2.80%）13-gram 高但**整文档重复 0%**，是维基模板/样板文字，不是文章重复。
5. **配额**：按 `.manifest` 语义（本次 run 的 12.5B 剩余预算 = 权重总和 12.5B）**没有任何桶 epoch > 1.3**；最高是 `new_behavior` **1.292**（weight 50M > data 38.7M），其次 `extra_zh_story` 1.011、`extra_knowledge` 1.000、`instr` 1.000（都是"恰好一轮"）。但权重表只在 12.5B 预算下成立：若拿同一 manifest 从 0 跑 45.8B，等效 epoch 会放大 3.67 倍（`new_behavior` 4.74、`instr` 3.67、`extra_knowledge` 3.67、`extra_zh_story` 3.71、`new_zh` 2.61）。
6. **质量**：无空文档、无 <10 token 文档（仅 `replay_code` 0.008%，1 篇）；junk 最高 `replay_zh` 4.88%（wiki 标记）；`agent_traj` **100%** 命中 `【任务】/【第N步】/【观察】` 模板、`table_rag` **100%** 以"表N："开头（86.5% 带 CSV 表头 + 行/列回引）、`instr` **100%** 是 `user:/assistant:` 纯文本角色标记、`replay_math` **100%** 是"问题：…解答："模板；全语料 `<|pad|>/<|user|>/<|assistant|>` 特殊 token 出现 **0 次**（均为纯文本编码）。

---

## 1. 方法与抽样规模

| 项 | 值 |
|---|---|
| 语料 | `/root/autodl-tmp/corpus-v2-full-v8`，manifest 内 `corpus_version` 仍写 `v2-full-v7-20261204`（元数据未更新） |
| 规模 | 15 profiles / 348 分片 / **42,220,623,616 token**（uint16，约 84.4 GB） |
| 格式 | EOS=1；`<|pad|>`=0、`<|user|>`=2、`<|assistant|>`=3（词汇表 65536） |
| 每 profile 抽样 | **10 个窗口**，每窗口 ≤ **4,000,000 token**；≥10 分片 → 10 个不同分片各取随机偏移；<10 分片 → 10 个互不重叠的分段 |
| 总抽样 | 150 个窗口、**590,743,606 token = 全语料 1.40%**（每 profile 覆盖 0.32%–100%） |
| 文档级样本 | **1,100,194 篇**窗口内完整文档做 token-sha1；**23,838 篇**解码做质量/模板文本指标（每 profile 1,443–1,600 篇） |
| 13-gram | 每个窗口整段流做 13-gram 指纹（13 个位置各乘随机 64-bit 再异或；含 EOS 的 gram 丢弃）；共 576.4M 个 gram；跨桶比较用每 profile **4M gram 查询子集**去查另一 profile 全抽样 gram 集 |
| 运行开销 | 单进程 `nice 10` + `ionice -c3`，**142.5 s**，读约 1.18 GB；机器 112 核、训练占 2×A800 100%，采样期间 loadavg 9.4→14.5，训练未受影响（只读打开语料） |
| 时间点 | 23:36–23:42 抽样；语料 23:30 重建（`extra_zh_story_clean` 23:30:05、manifest 23:30:08），运行中的 v8 run（`/root/_v7_full6.log`，23:30:34 启动，`V2_CORP=corpus-v2-full-v8`）读的就是这套数据 |
| 备注 | 150 个窗口中 2 个是分片残片（`agent_traj` 末窗 43,307 token、`table_rag` 末窗 353 token），**有效整窗 148 个**；`agent_traj`/`table_rag` 实际抽样 36.0M token |

**边界先说清楚**：本审计是"抽样窗口内的证据"，不是全量 join。覆盖率低的大池（replay 系 0.3–0.4%）里**均匀、稀疏**的重复低于约 1% 无法可靠排除；跨桶数字会随窗口落点大幅波动（见 §2.3 的 en 复测）。

---

## 2. 跨桶重复（13-gram + 整文档 sha1）

A→B 重叠率定义：A 的 13-gram 落在 B 抽样 gram 集里的比例（A 侧取 4M gram 查询子集，B 侧用其全抽样 gram 集）。

### 2.1 任务指定 12 对

| A → B | A→B 13-gram | B→A 13-gram | A→B doc sha1 | 覆盖 A / B |
|---|---:|---:|---:|---:|
| new_zh → new_encyclopedia | 0.0093% | 0.0172% | 0.0000% | 0.40% / 5.41% |
| new_zh → extra_zh_story | 0.0333% | 0.0332% | 0.0000% | 0.40% / 40.45% |
| new_zh → replay_zh | 0.0057% | 0.0093% | 0.0000% | 0.40% / 2.32% |
| **new_foreign_en → replay_en** | **6.2749%** | **6.2707%** | **5.5528%** | 2.65% / 0.32% |
| **new_foreign_code → replay_code** | **13.5816%** | **11.0475%** | 0.0000% | 1.55% / 0.43% |
| new_foreign_math → replay_math | 0.1145% | 0.1869% | 0.0000% | 6.90% / 2.19% |
| **extra_knowledge → new_encyclopedia** | **9.4781%** | **9.9511%** | 0.0000% | 13.33% / 5.41% |
| extra_zh_story → replay_zh | 0.0034% | 0.0038% | 0.0000% | 40.45% / 2.32% |
| new_behavior → extra_knowledge | 0.0210% | 0.0092% | 0.0000% | 100.00% / 13.33% |
| instr → extra_knowledge | 0.0003% | 0.0001% | 0.0000% | 20.00% / 13.33% |
| agent_traj → extra_knowledge | 0.0002% | 0.0000% | 0.0000% | 9.48% / 13.33% |
| table_rag → extra_knowledge | 0.0003% | 0.0000% | 0.0000% | 8.77% / 13.33% |

### 2.2 全部 >0.2% 的桶对（自动扫描 15×15，未发现漏项）

| A → B | A→B 13-gram | B→A | A→B doc | B→A doc |
|---|---:|---:|---:|---:|
| new_foreign_code → replay_code | 13.5816% | 11.0475% | 0.0000% | 0.0000% |
| new_foreign_en → replay_en | 6.2749% | 6.2707% | 5.5528% | 5.6493% |
| new_encyclopedia → extra_knowledge | 9.9511% | 9.4781% | 0.0000% | 0.0000% |
| new_encyclopedia → replay_zh | 3.5629% | 3.2902% | 0.0000% | 0.0000% |
| extra_knowledge → replay_zh | 2.8009% | 2.7778% | 0.0000% | 0.0000% |
| agent_traj → new_behavior | 2.8921% | 0.4088% | 0.0000% | 0.0000% |
| new_foreign_code → new_foreign_math | 0.3336% | 0.0629% | 0.0000% | 0.0000% |
| new_foreign_code → replay_math | 0.3060% | 0.0886% | 0.0000% | 0.0000% |
| replay_code → replay_math | 0.2697% | 0.0935% | 0.0000% | 0.0000% |
| replay_code → new_foreign_math | 0.2435% | 0.0623% | 0.0000% | 0.0000% |

（表中每对都是双向列；表格行按 A→B 值去重展示。）

### 2.3 对 >1% 的桶对补查（按任务要求）

**(a) `new_foreign_en` ↔ `replay_en` —— 真重复，且是"整段同源"**

- 64 KB 文件头扫描（全部 348 分片）：`new_foreign_en/en_000_000.bin` 与 `replay_en/en_edu_00.bin`、`replay_en/dl_en-000.bin` 三者文件头逐字节相同；`en_001_000.bin` 与 `en_edu_01.bin` 文件头相同。
- 逐字节公共前缀：`en_000_000` vs `en_edu_00` 公共前缀 **1.61 MB**，vs `dl_en-000` 也是 **1.61 MB**；`en_001_000` vs `en_edu_01` 公共前缀 **2.89 MB**。
- 抽样窗口对撞：A 窗（shard 28, pos 37,031,717）与 B 窗（shard 14 = en_edu_05, pos 61,748,707）命中 **2,126 篇连续、同序、逐 token 相同的文档**；这 2,126 篇就是 5.55% 整文档重叠的来源（其余 9 个窗口对几乎 0）。
- **包含性验证**：`new_foreign_en` 第 1 个分片共 46,987 篇文档，**46,987 篇（100.0%）全部出现在 `en_edu_00` 前 80M token 内**（前 40M token 内已覆盖 76.2%）。
- 来源：`corpus-v21/en_edu/_meta.json` 写明 `source = HuggingFaceFW/fineweb-edu sample/10BT`；v7 启动记录写明 `new_foreign_en = FineWeb-Edu sample-10BT (2 shards)`。**两桶同一上游数据集、同一 token 流顺序，`new_foreign_en` 是其中的过滤子集**。
- 复测敏感性：换一组随机窗口（seed 状态变化）只得到 **0.49%** 13-gram / **0.03%** 文档重叠 —— 说明"6.27%"不是真实重复率，而是窗口恰好对齐时抓到的外露值；第 1 个分片已证 100% 重复，若其余 29 个分片同样来自同一 FineWeb-Edu 流（文件头与来源均支持），整桶真实重复接近 100%。
- **判定：`new_foreign_en` 作为"新英文"无效，0.8B 权重实质是 replay。**

**(b) `new_foreign_code` ↔ `replay_code` —— 真重复（至少 12.2%）**

- `new_foreign_code` 的 batch1（`code_000000000001_000..006`，共 7 片）**315,099,109 token / 630,198,218 字节，与 `replay_code/dl_code-000.bin` 的前 630,198,218 字节逐字节相同**（整段 md5 均为 `532684879e126fb56b1421d87a5535bb`，全量校验，不只是抽样比对）；占 `new_foreign_code` 的 **12.21%**。
- 两桶 13-gram 重叠 13.58% / 11.05%，为全表最高；但抽样窗口内整文档 sha1 重复 0%（窗口没落进被复制的切片），正说明"抽样窗口法会低估"。
- 另外 code 两桶的 `markup` 命中 36–39%、`run8` 21–25%，主要是 license 头/分隔符样板，它们是 13-gram 重叠的另一来源。
- 其余 7 个 batch 未做逐字节定位（预算内未全扫）；但同一 build（8 个 batch 对 8 个 codeparrot 文件、与 `dl_code` 同源）下，**需要按整文档 sha1 对 `replay_code` 做一次全量去重后才能继续把它算作新数据**。
- **判定：`new_foreign_code` 作为"新代码"不可靠，至少 12.2% 已证重复，建议去重后再定权重 0–0.2B。**

**(c) `extra_knowledge` ↔ `new_encyclopedia`（9.48% / 9.95%）—— 维基样板文字，不是文章重复**

- 整文档 sha1 重叠 **0.0000%**；13-gram 高来自中文维基固定表述/模板/导航（`replay_zh` 也出现同样现象：其 `tableline_doc_rate` 29.7%、`markup` 10.4%）。
- 类似地 `new_encyclopedia`↔`replay_zh`（3.3–3.6%）、`extra_knowledge`↔`replay_zh`（2.78–2.80%）、`agent_traj`→`new_behavior`（2.89%，中文指令模板）均为**样板/格式共享**，整文档重复 0%。
- **判定：不构成"同一篇文章被重复训练"，但意味着中文维基风格内容被三类桶重复覆盖（encyclopedia 0.74B data + replay_zh 1.73B + extra_knowledge 0.30B），有风格过权风险，不是数据污染。**

**(d) `new_zh` 的跨桶干净度**：`new_zh` 对任何桶 13-gram ≤ 0.033%、文档重复 0 —— 主粮桶没有被他桶污染，这是好消息。

---

## 3. 桶内重复

方法：每 profile 解码 1,600 篇做全文 sha1（任务口径 800 篇，这里加倍）；另对 10 个窗口内**全部** 1.10M 篇文档做 token 级 sha1（同一 tokenizer 下与全文 sha1 等价）；再看首 800/200 字符 sha1。**注意**：抽样 sha1 重复率会低估——只有当重复的两份都落进样本时才数得到，分散的重复对在 0.3–100% 覆盖率下都会被漏。

| profile | 扫描文档数 | 全文 sha1 (1600 篇) | 首 800 字符 | 首 200 字符 | 窗口内 token-sha1 | uniq13/doc |
|---|---:|--:|--:|--:|--:|--:|
| new_zh | 81,920 | 0.00% | 0.00% | 0.00% | 0.0000% | 0.9912 |
| new_encyclopedia | 67,132 | 0.00% | 0.00% | 0.00% | 0.0000% | 0.9959 |
| new_foreign_en | 38,540 | 0.00% | 0.00% | 0.00% | 0.0030% | 0.9981 |
| new_foreign_code | 12,572 | 0.00% | 1.06% | 6.50% | 0.0000% | 0.9071 |
| new_foreign_math | 22,619 | 0.00% | 0.06% | 0.31% | 0.0000% | 0.9528 |
| replay_en | 37,885 | 0.00% | 0.00% | 0.00% | 0.0110% | 0.9981 |
| replay_code | 12,303 | 0.00% | 0.19% | 4.25% | 0.0000% | 0.9170 |
| **replay_math** | 60,904 | 0.00% | 0.38% | 0.75% | **2.6170%** | 0.9540 |
| replay_zh | 36,980 | 0.00% | 0.00% | 2.56% | 0.0000% | 0.9844 |
| agent_traj | 111,928 | 0.00% | 0.00% | **41.76%** | 0.0000% | 0.9723 |
| table_rag | 296,451 | 0.00% | 0.00% | 0.00% | 0.0000% | 0.9829 |
| instr | 30,564 | 0.00% | 0.06% | 0.06% | 0.0000% | 0.9682 |
| new_behavior | 178,960 | 0.00% | 0.00% | 0.12% | 0.0000% | 0.9849 |
| extra_knowledge | 43,165 | 0.00% | 0.00% | 0.00% | 0.0000% | 0.9952 |
| extra_zh_story | 68,271 | 0.00% | 0.00% | 0.00% | 0.0000% | 0.9982 |

**分片级硬证据（可 100% 确认的整片重复）**：对全部 348 个分片做 64 KB 前缀 md5，发现 6 组重复：
- `replay_math/cot_math_0001/0002/0003` 分别与 `cot_math_0004/0005/0006` **同 md5**：`be13d…`、`8eda6…`、`d6de5…`；重复 **138,056,533 token = 桶内 7.55%**（`replay_math` 实际唯一数据只剩 1.689B）。
- `new_foreign_en` ↔ `replay_en` 两组文件头相同（见 §2.3a）。
- `new_foreign_code/code_000000000001_000` 与 `replay_code/dl_code-000` 文件头相同（§2.3b）。
- 其余 335 个分片不在任何重复组里（前缀互不相同）。

**首 200 字符重复**高的是模板/许可证头：`agent_traj` 41.76%（模板头）、`new_foreign_code` 6.50% / `replay_code` 4.25%（`#!/usr/bin/env python` + Apache license 头）、`replay_zh` 2.56%（维基信息框），并非正文重复。

---

## 4. EOS / 长度 / 质量

### 4.1 逐桶指标

| profile | 分片 | 抽样 token | 覆盖 | EOS/kTok | p10 | p50 | p90 | max | empty% | <10tok% | CJK | digit | ctrl/kchar | FFFD/kchar | junk% | markup% | tmpl% | 前缀40占比 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| new_zh | 20 | 40.0M | 0.40% | 2.05 | 155 | 317 | 964 | 30,319 | 0.000 | 0.000 | 0.819 | 0.0317 | 0.1223 | 0.0154 | 0.63 | 0.31 | 5.75 | 0.06 |
| new_encyclopedia | 19 | 40.0M | 5.41% | 1.68 | 73 | 197 | 1311 | 76,170 | 0.000 | 0.000 | 0.723 | 0.0599 | 0.0000 | 0.0000 | 3.06 | 0.69 | 0.63 | 0.06 |
| new_foreign_en | 32 | 40.0M | 2.65% | 0.96 | 224 | 657 | 2025 | 20,969 | 0.000 | 0.000 | 0.000 | 0.0097 | 0.0000 | 0.0000 | 0.00 | 0.37 | 0.31 | 0.13 |
| new_foreign_code | 56 | 40.0M | 1.55% | 0.32 | 448 | 1412 | 6758 | 255,956 | 0.000 | 0.000 | 0.000 | 0.0124 | 0.0005 | 0.0000 | 0.06 | 36.31 | 2.00 | 2.00 |
| new_foreign_math | 12 | 40.0M | 6.90% | 0.57 | 189 | 846 | 4409 | 29,615 | 0.000 | 0.000 | 0.001 | 0.0303 | 0.0017 | 0.0563 | 0.06 | 12.50 | 4.62 | 0.88 |
| replay_en | 17 | 40.0M | 0.32% | 0.95 | 222 | 645 | 1962 | 121,513 | 0.000 | 0.000 | 0.000 | 0.0107 | 0.0000 | 0.0000 | 0.00 | 0.69 | 0.50 | 0.13 |
| replay_code | 44 | 40.0M | 0.43% | 0.31 | 454 | 1546 | 6980 | 208,820 | 0.000 | 0.008 | 0.000 | 0.0300 | 0.0000 | 0.0006 | 0.00 | 38.69 | 2.44 | 2.13 |
| replay_math | 22 | 40.0M | 2.19% | 1.52 | 120 | 214 | 811 | 295,399 | 0.000 | 0.000 | 0.000 | 0.0391 | 0.0000 | 0.0001 | 0.00 | 22.50 | 70.31 | 14.69 |
| replay_zh | 36 | 40.0M | 2.32% | 0.93 | 181 | 452 | 2349 | 35,063 | 0.000 | 0.000 | 0.510 | 0.0756 | 0.0000 | 0.0000 | 4.88 | 10.44 | 1.50 | 4.13 |
| agent_traj | 39 | 36.0M | 9.48% | 3.11 | 261 | 278 | 310 | 4,096 | 0.000 | 0.000 | 0.119 | 0.0619 | 0.0025 | 0.3693 | 0.63 | 4.51 | 100.00 | 1.69 |
| table_rag | 46 | 36.0M | 8.77% | 8.23 | 80 | 99 | 169 | 1,308 | 0.000 | 0.000 | 0.554 | 0.1869 | 0.0000 | 0.0000 | 3.88 | 0.00 | 0.21 | 0.28 |
| instr | 1 | 40.0M | 20.00% | 0.76 | 583 | 1198 | 2157 | 5,096 | 0.000 | 0.000 | 0.000 | 0.0047 | 0.0010 | 0.0000 | 0.00 | 2.38 | 0.13 | 1.56 |
| new_behavior | 1 | 38.7M | 100.00% | 4.62 | 81 | 172 | 365 | 2,720 | 0.000 | 0.000 | 0.498 | 0.0286 | 0.0000 | 0.0000 | 3.31 | 1.69 | 12.44 | 0.37 |
| extra_knowledge | 2 | 40.0M | 13.33% | 1.08 | 226 | 812 | 1807 | 2,396 | 0.000 | 0.000 | 0.736 | 0.0616 | 0.0005 | 0.0000 | 0.63 | 0.31 | 0.81 | 0.06 |
| extra_zh_story | 1 | 40.0M | 40.45% | 1.71 | 156 | 452 | 1187 | 2,401 | 0.000 | 0.000 | 0.799 | 0.0225 | 0.0007 | 0.0000 | 1.81 | 0.50 | 4.19 | 0.13 |

### 4.2 EOS 与长度

- **EOS 密度跨度很大**：`table_rag` 8.23/kTok（doc 约 99 token）> `new_behavior` 4.62 > `agent_traj` 3.11 > `new_zh` 2.05 > `new_encyclopedia` 1.68 > `replay_math` 1.52 > `new_foreign_en` 0.96 / `replay_en` 0.95 / `replay_zh` 0.93 > `instr` 0.76 > `new_foreign_math` 0.57 > **code 0.31–0.32**。
- **code 桶存在"超长无 EOS 段"**：`new_foreign_code` max doc **255,956 token**、`replay_code` **208,820**；`replay_math` 甚至出现 **295,399 token** 的巨型"文档"（EOS 缺失的长片段）。训练窗口是 4096 token 打包，所以不影响训练正确性，但**模型在 code/math 里很少见到 EOS**，长代码段结束符行为可能偏弱；若关心 EOS 生成，建议对 code/math 做"每个源文件补 EOS"检查。
- **长度分布异常窄的桶**：`agent_traj` p10/p50/p90 = 261/278/310 且 max 恰为 4096（构建时按 4096 截断/重组）；`table_rag` 80/99/169。两者是格式桶，符合预期。
- 没有空文档、没有 <10 token 文档（仅 `replay_code` 1 篇，0.008%），说明各桶构建端已过滤短样本；`new_behavior` 按 100% 覆盖扫描 178,960 篇也 0 重复 0 空文档。

### 4.3 语言 / junk / 乱码

- CJK 比例与桶定位一致：`new_zh` 0.819、`extra_zh_story` 0.799、`extra_knowledge` 0.736、`new_encyclopedia` 0.723、`replay_zh` 0.510（维基杂拉丁/表格）、`table_rag` 0.554、`new_behavior` 0.498；en/code/math/instr ≈ 0。
- 控制字符：`new_zh` 0.1223/kchar（0.012% 字符，量小但非零）、`new_foreign_math` 0.0017、`agent_traj` 0.0025；其余 ≈0。
- U+FFFD 替换符：`agent_traj` 0.3693/kchar、`new_foreign_math` 0.0563/kchar、`new_zh` 0.0154/kchar —— 都属于低量级，不用清洗，但 `agent_traj` 略高。
- junk 正则（搜狐/微信/免责声明等）：`replay_zh` 4.88%、`table_rag` 3.88%、`new_encyclopedia` 3.06%、`new_behavior` 3.31%，其余 ≤1.81%；中文 web 主粮 `new_zh` 只有 0.63%，干净。
- `replay_zh` 的 `tableline` 29.7% + `markup` 10.4%：维基表格/模板/导航框多，属 replay 用途可接受，但作为"高质量中文"应视为低质。

### 4.4 模板痕迹（专项复测，400 篇/桶）

| 桶 | 模板证据 |
|---|---|
| `table_rag` | **100%** 以 `表N：` 开头；**86.5%** 命中"表头行 + 表体"结构；**52.5%** 含"「列」"回引；**14.5%** 含"第N行"；每篇固定为"表格 → 问题 → 推理句 → 答案 → 行号回引"五段式。是 100% 合成模板数据。 |
| `agent_traj` | **100%** 命中 `【任务】`、**100%** `【第N步】`、**100%** `【观察】`；首 200 字符重复率 41.8%（模板头）；doc 长度几乎固定（p10–p90 261–310）。 |
| `instr` | **100%** 以 `user:` / `assistant:` 纯文本角色标记开头；无特殊 token；UltraChat 对话。 |
| `replay_math` | **100%** 为中文"问题："前缀 + 英文数学题 + "解答："，`tmpl_doc_rate` 70.3%（其余为纯 "问题：…" 开头）；首 40 字符重复 14.69%。 |
| `extra_zh_story` | 12% 以"如何看待/如何理解/为什么"知乎式提问开头；正文为"问题标题 + 回答"长文；`tmpl` 4.19%、`junk` 1.81%、run8 6.5%（省略号/符号串）；**首 800 字符重复 0%**（构建端已按首 800 字符去重）。 |
| `new_behavior` | `tmpl` 12.44%（"问题：/回答："式），其余为干净的中文问答/指令短章；首 200 字符重复 0.12%。 |
| `new_zh` | `tmpl` 5.75%（多为网页问答格式 `Q:/A:`、`问题：` 等），junk 0.63%；无固定前缀（top40 0.06%）。 |

**特殊 token 统计**：全部 15 个 profile 的窗口里 `<|pad|>`/`<|user|>`/`<|assistant|>` 出现率都是 **0/kTok**。即 CPT 语料全部是纯文本；`instr`/`agent_traj` 用文字角色标记传播格式。这与 v7 启动文档"格式/指令交给 SFT"的意图一致，但意味着**CPT 不会教模型 DSH 的 `<|user|>/<|assistant|>` 工具调用格式**（后续 SFT 必须覆盖）。

---

## 5. 配额合理性（weight / data / epoch）

语义说明：本次 run 命令 `--tokens 45.825e9`，从 step 169,500（已看 33.325B）续训 → **本段实际只用 12.5B token**，恰好等于 manifest `sample_weight` 总和 12.5B；实测 `SAMPLER_SELFTEST` 与权重一致（`new_zh 57.2–57.5%` vs 理论 57.04%）。因此**本段每桶消耗 ≈ 权重本身，epoch = weight/data**（与 v7 启动表口径一致）。

| profile | weight | 占比 | data（实际 stat） | epoch = w/data | 本段消耗 | 备注 |
|---|--:|--:|--:|--:|--:|---|
| new_zh | 7.130B | 57.04% | 10.0000B | 0.713 | 7.130B | 主粮，57% |
| new_encyclopedia | 0.400B | 3.20% | 0.7395B | 0.541 | 0.400B | |
| **new_foreign_en** | 0.800B | 6.40% | 1.5097B | 0.530 | 0.800B | **≈100% 与 replay_en 重复** |
| **new_foreign_code** | 0.500B | 4.00% | 2.5814B | 0.194 | 0.500B | **≥12.2% 与 replay_code 逐字节重复** |
| new_foreign_math | 0.300B | 2.40% | 0.5800B | 0.517 | 0.300B | |
| replay_en | 0.800B | 6.40% | 12.5269B | 0.064 | 0.800B | |
| replay_code | 0.800B | 6.40% | 9.3024B | 0.086 | 0.800B | |
| **replay_math** | 0.400B | 3.20% | 1.8274B | 0.219 | 0.400B | **7.55% 数据是重复分片**（唯一数据 1.689B → 有效 epoch 0.237） |
| replay_zh | 0.500B | 4.00% | 1.7252B | 0.290 | 0.500B | wiki，junk 4.9% |
| agent_traj | 0.100B | 0.80% | 0.3801B | 0.263 | 0.100B | 模板 100%，已知 loss 0.21 |
| table_rag | 0.120B | 0.96% | 0.4105B | 0.292 | 0.120B | 模板 100%，已知 loss 0.33 |
| instr | 0.200B | 1.60% | 0.2000B | **1.000** | 0.200B | 恰好 1 epoch |
| **new_behavior** | 0.050B | 0.40% | 0.0387B | **1.292** | 0.050B | **data < weight，1.29 epoch** |
| extra_knowledge | 0.300B | 2.40% | 0.3000B | **1.000** | 0.300B | 恰好 1 epoch |
| **extra_zh_story** | 0.100B | 0.80% | 0.0989B | **1.011** | 0.100B | data<weight；高 loss 文体 |
| **合计** | **12.500B** | 100% | **42.22B** | 0.296 | 12.5B | replay 权重 20.0% |

**发现**
1. **epoch>1.3：没有**（最高 `new_behavior` 1.292，差 0.008 触线）。但 `data < weight` 的桶有 2 个（`new_behavior` 50M vs 38.7M、`extra_zh_story` 100M vs 98.9M），`instr`/`extra_knowledge` 是 1.0000（严丝合缝，无余量）。这四个桶等于"整桶过 1 遍以上"，其中 `new_behavior` 的 38.7M 会被看约 1.29 遍。
2. **权重表与预算强耦合（结构风险）**：manifest 的 `total_sample_weight = 12.5B`，而启动命令写的是 `--tokens 45.825e9`；当前只因为从 33.325B 续训才恰好等于 12.5B。**若拿同一 manifest 从 0 跑 45.8B（不续训），epoch 会放大 3.666 倍**：`new_behavior` 4.74、`extra_zh_story` 3.71、`instr` 3.67、`extra_knowledge` 3.66、`new_zh` 2.61、`new_encyclopedia` 1.98、`new_foreign_en` 1.94、`new_foreign_math` 1.90 —— 严重过拟合；`new_foreign_code` 0.71、`replay_*` 0.23–1.06 反而只是正常。**改预算时必须同步改权重（或写入 epoch 字段）。**
3. **loss 预估**（结合 v7 记录与本次质量）：
   - 会异常**低**：`agent_traj`（step 173,250 实测 0.207）、`table_rag`（0.333）——格式已背下，梯度小；两者权重已压到 0.26/0.29 epoch（合计 1.76%），判断合理，**不要再加**。
   - 会异常**高**：`extra_zh_story`（前身 `extra_empathy` 在 v6d 实测 loss 4.61 为全桶最高）：内容仍是知乎问答长文，口语、第一人称、观点浓，且 1.01 epoch、占 0.8% token；会把平均 loss 抬高、并教"知乎文体"。建议权重压到 0.05B 或降级；至少不要加。
   - `replay_zh`（wiki 表格/模板 29.7%）与 `new_foreign_math`（FFFD 0.056/kchar、markup 12.5%）预计 loss 偏高，但属 replay/难样本，可接受。
4. **重复导致的有效 replay 占比上升**：计划 replay = 2.50B（20.0%）；由于 `new_foreign_en` ≈100% 重复（+0.8B）、`new_foreign_code` ≥12.2% 已证重复（若整桶同源则 +0.5B），**实际"复习同一批数据"的 token 达 3.3–3.8B，即 26.4%–30.4%**；对应的"新知识"少 0.8–1.3B。这是本套配比目前最实质的浪费。
5. 元数据小问题：manifest 里 `corpus_version` 仍为 `v2-full-v7-20261204`；`total_train_tokens=42.22B` 与 `total_sample_weight=12.5B` 的两种语义建议在文档里写明。

---

## 6. 结论：哪些桶有问题 + 建议

| 桶 | 判定 | 建议 |
|---|---|---|
| `new_foreign_en` | **严重：与 replay_en 同源；首分片 46,987 篇 100% 重复，整桶估计≈100%**（同一 FineWeb-Edu 10BT 流） | **权重 → 0**（或并入 `replay_en` 权重）；如必须保留"新英文"，从 FineWeb-Edu 中排除 `en_edu` 已含文档重建，并用整文档 sha1 join 验收 |
| `new_foreign_code` | **严重：≥12.2% 逐字节重复（batch1 全量）**，整桶同源可疑 | 先对 `replay_code` 做全量 doc-sha1 去重；重复率 >20% 则权重 → 0；否则降到 0.2B 并只保留不重复部分 |
| `replay_math` | **中：3 对 cot_math 分片整片重复（7.55% token）** | 删除 `cot_math_0004/0005/0006` 重建（data 1.689B）；否则 dedup 后 epoch 0.237，可接受 |
| `new_behavior` | 轻：1.29 epoch，data<weight | 权重 0.05B → **0.035–0.038B**（≤1 epoch） |
| `extra_zh_story` | 轻-中：1.01 epoch；**内容是知乎问答长文，不是"story/共情"**；预计 loss 高 | 维持 ≤0.10B，**不要加**；桶名/文档注明是 Zhihu Q&A；若要 CPT 知识，建议降到 0.05B |
| `extra_knowledge` | 轻：1.0 epoch；与 encyclopedia/replay_zh 样板文字重叠 9.5%/2.8%（整文档重复 0） | 可维持 0.3B 或降到 0.2B；与 `new_encyclopedia` 做一次 minhash join 后再定 |
| `instr` | 正常：1.000 epoch，干净 | 维持 0.2B；注意无 `<|user|>/<|assistant|>` 特殊 token（SFT 需覆盖格式） |
| `table_rag` / `agent_traj` | 低 loss、100% 模板，但这是**有意的格式维护**且已 part-epoch | 维持 0.12B / 0.10B，不要再加；若 SFT 已覆盖格式可再降 |
| `new_zh` | 正常：0.713 epoch，junk 0.63%、跨桶干净 | 维持；它是损失主导（57%），后续噪声控制优先级最高 |
| `new_encyclopedia` / `new_foreign_math` / `replay_en` / `replay_code` / `replay_zh` | 无阻断问题 | 不动；`replay_zh` 的 wiki 模板 junk 属 replay 用途可接受 |

**清洗优先级**：P0 = `replay_math` 重复分片 + `new_foreign_en` 整桶去重/替换；P1 = `new_foreign_code` 全量去重 + `new_behavior` 权重；P2 = `extra_zh_story` 定位/权重、manifest 元数据（版本号、epoch 语义）。

---

## 7. 未抽样 / 未覆盖的边界（必读）

1. **覆盖率不均**：每 profile 只抽 10 窗（≤40M token），大池覆盖 0.32–0.43%（`replay_en/code`）、`new_zh` 0.40%；小桶 8.8–100%。跨桶数字是"抽样窗口内"的观测，不是全量 join；**均匀稀疏的重复若低于约 1% 无法可靠排除**，真实重复率在本报告数字之外。
2. **13-gram 只抓完全相同的 token 串**：有编辑/增删的近重复只能按未改动片段部分体现；不做语义相似度与 embedding 聚类。
3. **桶内重复估计有系统性偏低**：全文 sha1 只对 1,600 篇样本算，且只有当重复两份都在样本里才数得到；1.10M 篇窗口 token-sha1 也只覆盖窗口。只有"整片重复"靠 348 分片文件头 md5 才能 100% 发现；**分片内部的局部重复可能漏检**。
4. **质量指标基于 23,838 篇解码文档**（每桶 1,443–1,600 篇），<0.1% 的稀有现象分辨不出；junk/template 正则是人工设定的，存在口径偏差（例如 `tmpl` 对 wiki 标记不敏感）。
5. **未做**：val/bench 污染检查（本次任务未要求）；tokenizer 全量一致性校验（仅确认 348 分片都是 uint16/EOS=1/同一 tokenizer65k）；按来源文档的完整 provenance 追踪。
6. **未全量扫描**：42.22B token 只读了 1.40%（1.18 GB），未改语料、未动 ckpt/训练进程；§5 的 loss 数字引自 v7 启动记录与 v6d 审计，**不是本次在 v8 上实测**。
7. **采样期间训练在跑**（2×A800 100%，112 核，loadavg 9.4→14.5）；单进程 nice 10 读取，理论上对训练干扰可忽略，但未做严谨的 I/O 影响测量。
8. **随机窗口敏感性**：换同分布另一组窗口，`new_foreign_en ↔ replay_en` 的 13-gram 从 6.27% 变 0.49%（其余对变化小）；表中所有数字都带这种窗口落点方差，只有 §2.3 的文件级/包含性证据是确定性的。

---

## 8. 复现

- 本机临时目录（**不在仓库内**）：`v8_audit.py`、`ssh_run.py`、`probe_*.py`；远端：`/tmp/v8_audit.py`、`/tmp/v8_audit.json`、`/tmp/v8_audit.log`、`/tmp/probe_*.py`。
- 主命令（远端）：
  ```
  OMP_NUM_THREADS=4 nice -n 10 ionice -c3 /root/miniconda3/bin/python -u /tmp/v8_audit.py
  ```
  固定 seed=20261204，可复现同样的 150 个窗口（复跑两次结果逐位一致）。
- 关键参数：`UNITS=10, W_TARGET=4_000_000, DOCS_PER_WIN=160, NGRAM=13, QUERY_GRAMS=4_000_000`；13-gram 掩掉含 EOS 的 gram；doc sha1 = 窗口内 EOS 之间 token 字节的 sha1（与 text sha1 等价）。
- 校验方式（探针）：`/tmp/probe_contain_en.py`（包含性）、`/tmp/probe_en2.py`（逐窗对齐定位）、`/tmp/probe_rm2.py`（replay_math 跨窗重复）、`/tmp/probe_tmpl.py`（模板复测）、`/tmp/cmd_sharddup.sh`（348 分片 64 KB 前缀 md5）。
