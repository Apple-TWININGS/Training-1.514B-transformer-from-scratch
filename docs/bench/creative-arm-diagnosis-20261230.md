# Creative / story 为什么弱：数据构成与“没有人专门教”的诊断（2026-12-30）

## 0. 先把尺子说清

- **610 板的 creative 是 30 题**，不是 125 题（125 题是 agent/tool）。SFT-Soup creative **17/30**，base **13/30**，V44a **13/30**。
- SFT-Soup 五臂 = base 0.40 + V31 knowledge 0.12 + V31 format 0.12 + V32 agent+code 0.12 + V33-DPO2 0.12 + V28 English 0.12。**没有 creative 专用臂**。
- V44a 是后来单独训的 dedicated story arm（raw base + V44 story mix，3750 步），但**没有并入 SFT-Soup**；它当前在 610 上 319（通用让位），creative rule 13/30，LLM judge 在短 creative 题上高于 base，但 10 篇完整命题故事仍只有 overall 1.1/5。

## 1. SFT-10.2 里 creative 到底占多少

文件：`/root/autodl-tmp/sft_v20/sft10_2_full_mix_v1.jsonl`（307,680 行 / 248,182 唯一 prompt / 52.38M token；答案 token 39.06M）。

| 项 | 行 | 答案 token | 占 307k SFT 答案 token |
|---|---:|---:|---:|
| `e_creative`（唯一） | 10,194 | 2.12M | **5.43%** |
| `e_creative_boost`（同样内容） | 10,194 | 2.12M | 5.43% |
| **creative 两份合计（训练实际看到）** | **20,388** | **4.24M** | **10.85%** |

- 我逐行做了 SHA1：`e_creative` 与 `e_creative_boost` 的 10,194 条 `(prompt, answer)` **完全重合**（intersection 10,194，union 10,194）。所以唯一 creative 内容只有 10,194 条，训练时被重复两遍。
- 答案长度：char p10/p50/p90 = **158 / 271 / 402**；是偏短的创意任务，不是完整长故事。
- 样例：产品文案、年会致辞、现代诗、古典白话对话、旧书店散文、毕业致辞、广告文案等。**不是“标题+续写片段”**；但也不是“完整叙事弧”的短篇故事。

### 1.1 creative 内部分类（按 prompt 关键词粗分；仅用于看构成）

| 类别 | 行 | 答案 token | 占唯一 creative |
|---|---:|---:|---:|
| 文案/产品说明 | 3,370 | 0.56M | 26.5% |
| 对话/剧本 | 1,346 | 0.36M | 17.2% |
| 散文/文章 | 1,410 | 0.34M | 15.9% |
| **故事/小说/童话/寓言** | **1,452** | **0.32M** | **15.2%** |
| 诗 | 1,516 | 0.29M | 13.7% |
| 致辞/演讲/信 | 1,073 | 0.24M | 11.3% |
| 其他 | 27 | 0.00M | 0.2% |

**故事类只占 307k SFT 答案 token 的 0.82%（唯一）；算上重复是 1.64%。** 所以：
- 如果问“creative 类是否被压到个位数” → **不是**，整体 creative 训练份额 10.9%（唯一 5.4%）。
- 如果问“完整故事是否被认真教过” → **没有**，story 子类不到 1% 的唯一答案 token；且这些 story prompt 中很多仍是短篇/片段，而不是“从标题写完整起承转合”。

## 2. SFT-Soup 没有 creative 臂

| soup 成分 | 权重 | 负责方向 |
|---|---:|---|
| SFT-10.2 final | 0.40 | 通用 |
| V31 knowledge | 0.12 | 知识 |
| V31 format | 0.12 | 格式/指令 |
| V32 agent+code | 0.12 | 工具/代码 |
| V33-DPO2 | 0.12 | 翻译 |
| V28 English | 0.12 | 英语 |

没有 story/creative 专用臂；`creative 17/30 vs base 13/30` 的 +4 只能来自通用 SFT 中的 10.9% creative 混合任务。**这跟 soup 配方一致：整个项目在“广度”上发力，creative 没有专门的一条腿。**

## 3. 预训练 45.8B 里长叙事密度

预训练 = 41.5B 主训练 + 4.3B 退火；从 manifest 取 sample_weight（不是 pool 大小）：

| 阶段 | 总权重 | `extra_zh_story` | `new_story_zh` | `new_fiction_zh` | 说明 |
|---|---:|---:|---:|---:|---|
| v8h | 12.5B | 0.05B（0.40%） | — | — | |
| v8i | 12.5B | 0.05B（0.40%） | — | — | |
| v8i3 | 12.5B | 0.05B（0.40%） | — | — | |
| v8i4 | 12.5B | 0.05B（0.40%） | — | — | |
| v8i17 | 15.39B | 0.05B（0.325%） | 5M（0.032%） | 20M（0.13%） | 严格 story+fiction = 0.16%；另有 `new_rpg_rules` 40M（0.26%，规则不是叙事） |
| anneal-fixed | 6.356B | 63.6M（1.0%） | 0（0%） | 0（0%） | 退火里 strict story/fiction 为 0 |

- `extra_zh_story` 的池子是 98.9M token，但**内容是知乎体长回答（问答/观点/个人经历），不是小说/短篇叙事**；v8i17 的 `new_story_zh` 池只有 0.82M token，`new_fiction_zh` 1.58M。
- 另有 `new4/webnovel_bins` 142.8M + `webnovel_bins2` 218.5M = **361.3M 中文网文 token 没进这轮 CPT manifest**（有版权/重复风险，记录为“叙事类另议”）。
- 主训练的主体是：`new_zh` 中文网页 37.7%、百科 11.5%、`mnbvc` 8.4%、代码 12%、英文/数学等；**严格 story/fiction 在最后主跑阶段 <0.2%，算上知乎体也只有 ~0.5%**。
- 结论：**45.8B token 的数量够了，但长叙事的密度极低，而且几乎没有“完整起承转合”的小说/短篇数据。** 这与“模型不会维持人物绑定、不会收束情节”的观察一致。

## 4. 那 10 篇“梦游故事”该怎么归因

V44a 的 10 篇来自 **V44 story mix**，不是 SFT-10.2 的 e_creative：
- V44 story mix：58,141 行 / 15.36M token；domain 25,954 行 / 11.06M，唯一故事 9,041 行 / 3.85M，重复 2.87×；E 续写 2,752 行。
- 其中 `fiction_long`/`fiction_long_chunk`/E 续写等占比不低；E 答案中 1,492/2,752 ≤40 字。E 只占答案 token 5.4%。
- “老周”在 25,954 条 domain 行里出现 **2,244 行（8.6%）/17,216 次**；`陈默` 1,046 行。
- 所以 10 篇里 5 篇写“老周”，是 V44 数据人物分布 + 续写/短块学习的直接映射，不只是 greedy。

**归因顺序**（按证据强弱）：
1. **训练/预训练的完整叙事数据不足**：预训练 <0.2% strict story/fiction；SFT-10.2 story 子类 0.82%；V44 故事很多是续写块/E/短篇。
2. **没有 creative 专用臂进入 soup**：soup 五臂没有 creative；V44a 是独立臂且没有 merge。
3. **解码**：greedy + ban=3 会放大循环；但引导 prompt + 更长输出没有改善（judge 0.9→0.7），说明不是只靠解码能救。
4. **人物/命名偏置**：老周 8.6%；未来需要 name/role dropout、人物去重。
5. **判官**：单 LLM 判官、10 篇小样本；1.1/5 的具体值有噪声，但和文本观感一致，且 610 creative 17/30 也是低。

## 5. 建议的下一步（结合你的优先级）

1. **先做 dedicated creative arm 的数据体检与重建**：
   - 目标：完整短篇（有起承转合、人物一致、结尾收束）优先于“标题+片段”；story 子类至少提到 SFT 答案 token 的 5–10%，不是 0.8%。
   - 去重后只保留 10,194 条唯一 e_creative，别让 boost 复制两遍；其中 story 1,452 条需要补大量完整短篇。
   - name/role dropout：对高频人名（老周/陈默等）做随机替换/删除，强制模型不靠名字模板。
   - 至少先用 V44a 的 data audit 作为底，再做一个 V44d 数据版本；V44c 的 long-heavy 只改长度，未必改 coherence。
2. **给 SFT-Soup 加 creative 臂**：可试 0.08–0.12 的 V44a 或 V44d；但先看 V44d 的 judge/610，避免把 319 的通用损失带进 soup。
3. **解码**：对故事生成用 top-p 0.9 + repetition penalty 1.1；greedy 留给 610/v7probe 可比评测。需要单独做 decoding ablation，不能把采样结果混进 greedy 对比。
4. **预训练 anneal（如果还有预算）**：加真正长叙事（公版小说/短篇/文学），而不是知乎问答；webnovel 有版权风险，别直接用。
5. **判官**：当前 1.1/5 的样本只能当筛子，不能当训练目标；先把一个可读基线做到 2.5+，再谈 best-of-N。

## 6. 造数据记录在哪

- SFT-10.2 全量：`/root/autodl-tmp/sft_v20/sft10_2_full_mix_v1.jsonl`；按 `tag` ∈ {`e_creative`, `e_creative_boost`} 过滤即可复现本报告 §1。
- SFT-10.2 审计：`docs/audit/sft10-1-sft10-2-20261225.md`。
- V44 story mix：`/root/autodl-tmp/sft_v20_extra/v44_story_mix.jsonl`；审计 `docs/audit/v44-story-data-20261230.md`。
- V44 10 篇故事与质量复盘：[v44a-10-stories-20261230.md](v44a-10-stories-20261230.md)、[v44a-10-stories-review-20261230.md](v44a-10-stories-review-20261230.md)。
- 预训练 manifest：`/root/autodl-tmp/corpus-v2-full-v8{i,i3,i4,i17}/manifest.json`、`corpus-v2-full-v8h/manifest.json`、`corpus-v2-full-v8ianneal-fixed/manifest.json`。
- 预训练配比账本：`docs/data/pretrain-mix-ledger-20261210.md`、`docs/data/anneal-mix-20261210.md`、`docs/data/pretrain-fact-density-20261211.md`。

## 7. 一句话

**不是“儿子不努力”，也不只是 1.5B 太小**：他读的 45.8B token 里严格叙事 <0.2%；SFT 里 story 只占 0.82% 唯一答案 token；soup 的五条腿没有 creative；解码还一直用 greedy。三件事叠加，10 篇才会像“每个字都认识、连起来不知道在干嘛”。下一步先把完整故事教材补上，再谈 dedicated arm/merge。
