# extra_empathy 桶审计（2026-12-04）

## 结论

桶名与内容不符：`extra_empathy` 实际是 **知乎问答/个人故事长文**，不是共情对话。

## 证据

- 来源：`corpus-v2-full-v6d/extra_empathy` → 实体 `corpus-v2-buckets/extras/extra_empathy/part-000.bin`（300MB，150M tokens，1 shard）；
- 生成端：`ops/corpus/_build_v2_extras.py` 第 171 行用 `fact_density(t) < 0.8` 过滤，第 246 行输出 `q[:300] + "\n" + a`；
- 规模：**240,472 篇**，长度 p10/p50/p90 = 164 / 523 / 1,188 tokens，max 4,323；重复 149 篇（0.06%）；
- 样本：OceanBase 与 Oracle 之争、27 岁糖尿病日记、微软/春招求职、游戏长评——第一人称、口语、长文，**没有共情/情绪支持结构**。

## 为什么 loss 4.61（当前最高）

- 长文 + 口语 + 第一人称叙事，与 CPT 主粮（百科/新闻/代码）分布差异大；
- 1 epoch 只 0.15B，模型还没适应这种文体；
- 高 loss 不代表"难学"，而是"分布远/标签不纯"。

## 影响

- 权重 0.15B（1.2%），当前 v7c 不改（重启成本 > 收益）；
- 真正的问题是**教不了共情**，并把"知乎长文体"带进 CPT；
- 后续若保留，应改名为 `extra_zh_story`，或直接砍掉；
- 真正的共情/情绪支持数据应从 SFT 的 `eq_action2`/chatfix empathy 行单独构建短对话，而不是知乎长文。

## 下轮建议

1. v7d 把该桶改名 `extra_zh_story`（≤0.10B）或删除；
2. 检查 `fact_density` 是否把"篇幅长/数字多"误判为"事实密度高"；
3. 若要共情，用 500–2,000 条短对话（情境 + 回应）单独建桶，不进 CPT 知识桶。
