# mix_v7 + fact_fix 泄漏审计（2026-12-15，051 实跑）

文件：`/root/autodl-tmp/mix_v7_factfix.jsonl`（196,166 行 = mix_v7 195,594 + fact_fix 572）
口径：问题文本去标点/空白后完全重复（exact），或 char 6-gram Jaccard ≥ 0.5（near）。

| 评测集 | exact（语料行） | near（语料行） | near（不同评测题） |
|---|---:|---:|---:|
| 610（607 唯一题） | **12 行 / 11 题** | 2010 | 75 |
| fact227（224 唯一题） | **2 行 / 1 题** | 54 | 14 |
| open20 | 0 | 0 | 0 |
| open20_v2 | 0 | 0 | 0（修正后） |

## 关键发现
- 610 存在 **11 道题的原题**直接出现在 mix_v7 训练语料中（12 行）：
  - 知识：“世界上最长的河流是哪一条？”×2
  - 英文：“What is the capital of Australia?”、“What is the past tense of the verb 'go'?”
  - 格式（fmt）6 题（读短句/推荐电影/概括读书意义/四个词描述夏天/早起好处/节约用水）
  - 工具/agent 2 行（同一工具提示题）
- fact227 有 **1 道原题**：最长河流（×2）；另有 14 道知识/领域题在 SFT 中以更长问法出现（near 54 行），如“面积最大的海洋/人体遗传物质/最深海沟/最大器官/DNA 双螺旋”等。
- 610 的 near 2010 行主要来自 **tool/agent 共用前缀模板**（可用工具：get_weather... 同一工具列表），属于模板相似而不是逐题泄漏；但仍需按题目正文进一步清洗。
- open20 无泄漏；open20_v2 原 1 条 near（自注意力 sqrt(d_k)）已改成“为什么 Transformer 需要位置编码”，复查为 0。
- fact_fix 572 条自身对所有评测集：exact/near 均为 0。

## 影响与结论
1. **之前所有用 mix_v7 训出的 SFT 臂（V7@216.5k / SFT224.5k / 本次 factfix）在 610 与 fact227 上的绝对分数受污染**，尤其 fmt 和部分事实题会被记忆抬高。
2. 本次 factfix 臂与 SFT224.5k 是同一 mix 基座上的对照，相对差异仍有参考意义；但对外/最终交付必须用**去泄漏后的 SFT 语料**重训基线并重测 610/fact227。
3. 去泄漏建议：删除/改写 exact 命中的 12 行（610）+2 行（fact227）；tool 类 near 需剥离工具公共前缀后按题目正文匹配；knowledge/domain near 按事实去重或移出训练集；再做 open20_v2 复查。
4. 之后每轮 SFT 训练前都跑 `ops/sft/_audit_sft_leakage.py`（本报告由该脚本生成，remote 原始报告 `/root/_sft_leakage_051.md`）。
