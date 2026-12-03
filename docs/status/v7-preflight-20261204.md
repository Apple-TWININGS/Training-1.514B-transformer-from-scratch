# v7 CPT 预检清单（2026-12-04）

> 用户指令：等 v7 数据齐、**全部做到完美状态再开始训练**；开训前每一项都要有可复核的结果，
> 任何一项不通过就不启动。当前 v6e（step ~172,3xx）只作为 fallback，v7 就绪后 kill。
> 起点：`resume93_latest.pt`（step 169,500 / 33.33B），12.5B token 预算 → 45.825B。

## 0. 不可谈判的约束

1. **不用文言文**：`daizhige`、`gujilab classical`、`extra_style` 全部不进 v7；书籍用现代白话。
2. **不用已知脏料**：`books_v5`（40% 与旧料重叠 + OCR 页）、`ultrafine_clean`（农技样本）、`megamath_bins`（网页壳）、`new4/zhwiki` 原始版（历史版本页）→ 只用 `zhwiki_clean`。
3. **回放 ≤ 20%**（2.5B）：en 0.8 / code 0.8 / math 0.4 / zh（干净 zhwiki）0.5。
4. **每个池子有效 epoch**：new_zh ≤0.85、replay 各池 ≤0.10、zhwiki_clean ≤0.50、行为桶 ≤1.5、extras ≤1.0。
5. 起点必须是 `resume93`，**不从当前 172k 续**；开训前备份 `resume93` 校验 md5。
6. 训练配置的退火边界先确认再定（见 §5 决策 D1）。

## 1. 数据清单（v7 目标配比）

| profile | 目标权重 | 数据来源 | 当前状态 |
|---|---:|---|---|
| new_zh | **6.22B** | `ladder_10b_final` 10B 已审计 | ✅ 可用 |
| new_encyclopedia | **0.40B** | `wikimedia/wikipedia 20231101.zh` 6 parquet | ✅ 已下 1.7G；待 tokenize |
| new_books | **0.40B** | `Mxode/Chinese-Psychology-Books` 白话 EPUB（心理/社科） | 🟡 已下 2.7G，待解压/抽文本 |
| new_foreign_en | **0.80B** | FineWeb-Edu sample-10BT（前 2 shard） | ✅ 4.2G，待 tokenize |
| new_foreign_code | **0.50B** | codeparrot-clean + smollm python-edu | ✅ 1.9G+615M，待 tokenize |
| new_foreign_math | **0.30B** | OpenWebMath（前 6 shard） | ❌ 下载失败（0G），待补 |
| replay_en | 0.80B | corpus-v21 `en_edu` | ✅ |
| replay_code | 0.80B | corpus-v21 `dl_code`/`dl_code2` | ✅ |
| replay_math | 0.40B | new4 `reasoning_bins` + `cot_math` + `dl_math` | ✅ |
| replay_zh | 0.50B | `zhwiki_clean`（1.725B tokens，已清历史页） | ✅ 待建 manifest |
| agent_traj | 0.38B | DSH/工具轨迹 | ✅（低熵结构化，保留） |
| table_rag | 0.45B | 表格/RAG | ⚠️ **必须洗掉 `【依据】/【资料】/【问题】/【回答】` 模板标签** |
| instr | 0.20B | UltraChat | ✅ |
| new_behavior | 0.25B | 清洗 SFT 178,970 条 / 38.7M token + OASST/Belle 子集 | ✅ 已 tokenize（019） |
| extras_knowledge | 0.30B | 新中文百科/知识（白话） | ✅ |
| extras_empathy | 0.15B | 知乎共情/事实型 | ✅ |
| extras_style | 0 | **文言 → 删除** | ❌ |
| **合计** | **12.50B** | 回放 2.50B = **20.0%** | |

## 2. 数据闸（每项都要有日志/统计）

- [ ] **完整性**：每个 profile 的 manifest、shard 数、token 数、无 0 字节分片、无跨目录 symlink 逃逸。
- [ ] **去污**：13-gram/8-gram 与 bench500/610 的重叠 <0.5%；与旧训练语料的文档级重叠 <5%（13-gram 指纹）。
- [ ] **质量**：每 profile 抽 300 篇，统计 长度 p10/CJK 比例/junk（SEO/农技/导航/模板）/重复 8-gram/截断率；全桶通过率 ≥95%。
- [ ] **长度**：文档 <50 token 直接丢；单文档 >8k token 截断或切段（EOS 对齐）。
- [ ] **EOS**：每池 EOS/千 token 在 0.8–2.5 之间；尾部无截断。
- [ ] **模板清洗**：`table_rag` 中 `【依据】/【资料】/【问题】/【回答】` 出现率 → 0（重建或改写成普通段落）。
- [ ] **书籍抽取**：EPUB 抽文本后 CJK ≥0.75、无乱码替换符、无目录/版权页重复；抽 100 页人工看。
- [ ] **新百科去重**：wiki dump 与 `zhwiki_clean` 的 13-gram 重叠报告；重叠 >30% 则降权到 replay 类。
- [ ] **冻结指纹**：`md5sum manifest.json` + corpus 版本号写入 launch doc。

## 3. 采样器闸

- [ ] `V2Sampler` 随机窗口 + 低熵 guard + 同 profile 重抽（已验证 3000 次过滤 27 个，配比不漂）。
- [ ] dry-run 100k 样本：每个 profile 实际占比与目标差 <1.5pt；agent/table 不被 guard 饿死。
- [ ] 零/近零 batch 跳过守卫有效；不会连续 2000 次跳过。
- [ ] 每池有效 epoch 复算并打印；`new_zh` 0.62（6.22/10）、zhwiki 0.29（0.5/1.725）。
- [ ] 采样速度：单步取数 <5ms（CPU），不会拖慢 21k tok/s。

## 4. 训练配置闸

- [ ] 从 `resume93` 加载（model+opt+首步 LR 校验），**不是**从 172k。
- [ ] `save-every 250`、`log-every 10`、`micro 3 × seq 4096 × accum 8`、2×A800。
- [ ] 磁盘：开训前 002 ≥45G 空闲（ckpt 原子写峰值 +18G）；watchdog + disk guard 再确认。
- [ ] 中途监控：loss/gnorm/NaN；GNORM>5 告警（>8 人工检查）；连续 NaN → 终止并回滚。
- [ ] 退火段结束做 **checkpoint averaging**（最后 8–10 个保存点，hf 格式）。
- [ ] 数据切换只允许在预定义阶段（base→mid→decay），不允许再临时改 corpus。

## 5. 决策点（开训前必须回答）

- **D1 退火边界**：`config-1_5b.yaml` 是 `0.75,0.93`；`_relaunch.sh` 历史上有 `0.75,0.905`。
  需要确认 base 36B 实际从 90.x% 还是 93% 开始退火（用 `resume93` 的 `opt.param_groups[0].lr`
  与峰值 LR 对比，确认它是否已在 decay 中）。若 90.x%，v7 同口径用约 **0.90** 边界，
  让最后 ~4.5B 都退火（对复读更友好）；若 93%，保持 0.93。
- **D2 table_rag 洗法**：重建（有 builder 源数据）还是 token 级把模板标签替换为换行？优先重建。
- **D3 books 范围**：心理/社科 EPUB 质量抽检后，若 CJK/知识密度不达标，降权或改 `jetaudio/chinese_web_novels` 白话叙事切片。

## 6. 预检基线评估（必须先做）

- [ ] 在 `resume93` 上跑 610/500 semantic（基线分数）与复读探针（dist4/maxrep4/repeats，5 prompt）。
- [ ] 在 `resume93` 上跑每桶 loss（CPU 版已有 `_perbucket_loss.py`，seq 1024）。
- [ ] 记录：`docs/bench/v7-baseline-resume93.json`。
- [ ] 定终检 gate（暂定）：610 semantic ≥ resumee93 基线 +8；复读 ≥3/5 prompt 不循环（maxrep4 ≤6）；
      per-bucket new_zh loss 下降 ≥25%。

## 7. 执行顺序（全部通过才启动）

1. 补下载 OpenWebMath（精确文件名）→ 019。
2. 解压/抽取 白话书籍（EPUB→txt）→ 019 tokenize。
3. 019/002 CPU tokenize：百科、书籍、英文、代码、数学 → bins。
4. `table_rag` 模板清洗（重建或 token 级）。
5. 建 `corpus-v2-full-v7`：profiles + manifest + 权重；`zhwiki_clean` 接入 replay_zh。
6. 全量审计：去污/质量/长度/EOS/重叠（脚本落 `_audit_v7.json`）。
7. 采样器 dry-run 100k + 配比/epoch 报告。
8. 预检基线评估（§6）。
9. 写 launch doc（含 manifest md5、D1 决策、监控项），**此时才 kill v6e、从 resume93 启动 v7**。

## 8. 回滚

- `resume93_latest.pt` 在 002/019 双份；v6e 最终 ckpt 保留不删。
- 任何数据闸/训练异常：停止 v7，回滚到 v6e 或 resume93，记录原因。
