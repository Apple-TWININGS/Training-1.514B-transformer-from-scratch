# 下一轮 CPT 的百科/教材数据扩产方案（2026-12-08 决策）

## 决策
- **把 `new_encyclopedia` 从 739.5M（占 v8i4 24.26B 的 3.05%）提升到 8–10%（约 1.9–2.4B token）**，并补充**校验过的教材/百科**数据。
- 本轮 4 个 SFT 增训实验（common25k / commonA / calibD / commonE）已证明：**1.5B 的 SFT 分布太窄，续训塞不进新知识，反而掉 610**。知识只能靠 CPT 的预训练语料解决。

## 现状（v8i4/v8i5）
| 桶 | tokens | 占比 |
|---|---:|---:|
| new_zh | 4.51B | 18.6% |
| new_zh_mnbvc | 1.04B | 4.3% |
| new_encyclopedia | 739.5M | 3.05% |
| new_project_code | 34.8M | 0.14% |
| instr | 200M | 0.82% |

## 目标配比（下一轮 CPT，24B 语料口径）
| 桶 | 目标占比 | 备注 |
|---|---:|---|
| new_zh | 16–17% | 略降，给百科让位 |
| new_zh_mnbvc | 4–5% | 保持 |
| **new_encyclopedia** | **8–10%** | 1.9–2.4B token；含百科 + 教材 |
| replay_* | 合计 ~20% | 保持回放防遗忘 |
| 其他 | 其余 | 不变 |

## 数据要求
1. **来源**：中文维基百科（清洗后全文）、百度百科/互动百科（需版权评估，优先可商用/自有）、中小学教材（语文/历史/地理/生物/物理/化学/数学）、大学通识教材、权威科普（中科院/科协公开内容）。
2. **校验**：章节级去重（MinHash）、事实一致性抽检（API 校验 + 人工抽检）、过滤 infobox 噪声、过滤广告/低质段落。
3. **切分**：按文档（标题+正文）切分，避免表格/模板碎片；`new_encyclopedia` 保持长文档形态（当前 p50 ~2.9k tok/doc）。
4. **配比采样**：在 trainer mix 里把 `new_encyclopedia` 权重提到 8–10%，同时可用 `sample_weight` 控制桶内子来源（教材 vs 百科）。

## 复现/工具
- 清洗：`ops/corpus/_clean_v8i5_fast.py`（篇内 8-gram + 跨篇 MinHash）
- 桶体检：`ops/corpus/_bucket_stats.py`（跨篇近重复/篇内重复/语言比）
- 组装：`ops/corpus/_build_v8i5.py`（symlink + manifest 更新模式）
- 评估：610（`ops/eval/_eval610.py`）+ trick 20 + 常识 20（`.cache/knowledge20.json` 等）

## 验收
- 下一轮 CPT 出 ckpt 后，跑 610 总分不低于本轮同阶段基线，`trick` 与常识 20 题关键词命中率有明显提升（目标 ≥18/20），且不出现 SFT 式能力回退。
