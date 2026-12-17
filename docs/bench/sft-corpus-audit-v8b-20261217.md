# V8b SFT 语料审查 + 结果（2026-12-17）

## 结论
- **训练步数先不加**；V8b 1800 步 × batch4 × seq2048 = 7,200 样本 ≈ 1 epoch（7,185 条），并未欠训练；加步数只会开始背语料。
- **条目先不加总量**；先清掉 ~10% 体裁/指令错配，再补 600–800 条 outline→story 与 800–1,000 条主题明确的微故事；目标 ~7k–8k 干净数据，不是硬凑 20k。
- V8b 结果 **0.87/5**（V7d 1.20/5），不采用；再次证明问题不在步数/长度。

## V8b 训练与评测
- 数据 7,185 条：micro_story 4,000、story_cont 1,881、eq_boost 300、humor_story 249、joke 245、literary 150、story_clean 120、outline_story 120、code 100、refusal 20；无 persona/边界。
- 初始化 V7d；1800 步 / batch4 / seq2048 / lr1e-6；13:40–14:03；末 loss 2.14；输出 `ckpt_sft_233000_v8b_outline_micro.pt`。
- 30 题：overall **0.87**（eq0.8/clarity1.0/literary1.2/creative0.7）；V7d 1.20；不采用。

## 语料审查（7,065 条 seed，另 120 条 code/refusal）
### 表面统计
| tag | n | 答案中位字 | 最大字 | prompt 重复 | answer 重复 |
|---|---:|---:|---:|---:|---:|
| micro_story | 4,000 | 282 | 380 | **2,494（62.4%）** | 0 |
| story_cont | 1,881 | 327 | 815 | 0 | 0 |
| eq_boost | 300 | 90 | 118 | 0 | 0 |
| humor_story | 249 | 324 | 449 | 83 | 0 |
| joke | 245 | 47 | 82 | 99 | 0 |
| literary | 150 | 55 | 200 | 107 | 0 |
| outline_story | 120 | 450 | 667 | 2 | 0 |
| story_clean | 120 | 336 | 566 | 2 | 0 |

- 无乱码、无答案完全重复、句级重复率≈0；答案文本本身多数可读。
- 抽样 LLM 审查 50 条：平均 **3.48/5**，合格（≥3）**41/50（82%）**，9/50 应剔除/改写。
  - micro 4/12 不合格；story_cont 1/10；story_clean 1/6；humor 1/5；joke 0/5；eq 0/4；**literary 2/2 不合格**。

### 主要问题
1. **体裁/指令错配（最大问题）**：002 `story_letter` 与 E `creative` 混有信件、独白、产品说明、议论文；统一贴成 `micro_story` 后，prompt 要求“幽默微故事/生活小故事”，答案却是“给老师的信/独白”。抽样中 4 条 micro、1 条 story_cont、1 条 story_clean、2 条 literary 属此类。
2. **prompt 太泛、缺少主题绑定**：4,000 条微故事只用了 6 个通用 prompt，重复率 62.4%；模型无法从 prompt 学到“这篇要写什么”，评测换主题就答非所问。需要从故事生成具体主题/主角/场景，或保留原 prompt。
3. **outline 配对太少**：120 条 only（采样 3.5%），且 `twist` 截断到 60 字，部分要点断句；计划数据权重太低，压不住 4,000 条微故事。
4. **literary 碎片不可用**：`creal_*` 拼接的 150 条存在标点/拼接问题，2/2 抽样不合格；应删或改写。
5. **humor 个别 prompt 变成元指令**：如“写 25 组 JSONL”进入训练语料，应过滤。

## 处理方案（V8c）
1. 对 002 `story_letter` / E `creative` 做**体裁分类**：只保留真故事；信件/议论文/产品说明单独建 tag 或删；给 micro 用**故事自己的主题/主角/场景生成具体 prompt**，不再 6 个模板复用。
2. outline→story 补到 **600–800 条**（固定要点不截断、plan 与正文一致）；story_clean 同步；采样权重要让 outline/clean 占 10–15%。
3. 删除 literary 碎片与格式错误 prompt；保留 002 story_cont 的高质量部分。
4. 训练：从 **V7d** 重新起；清理后约 7k–8k 条；**1800–2200 步（1–1.5 epoch）**，先不做 4000 步；验收按“答非所问/人物漂移/结尾接不上”分类。
5. 若清洗后仍 1.x，再做叙事 CPT 或换更大模型；不继续硬堆 SFT。


## V8c 改造后（2026-12-17）
- 已解决审查中 5 个问题：
  1) 体裁过滤：`story_letter` 3,600→2,490（去掉信件/议论文/说明）；E `creative` 3,561→1,439（只留故事类 prompt）；
  2) 微故事不再用 6 个通用模板：micro 1,439 条全部保留原具体 prompt；
  3) 续写：2,488 条（给开头 1–2 句，写完后半并收尾）；
  4) outline→story 补到 **500 对**（+500 clean），要点不再截断；
  5) 删掉 literary 150 条碎片和格式坏 prompt；humor 189 / joke 245 过滤元指令；eq 300。
- 数据 5,781 条（另 code 100 / refusal 20）；无 persona；V7d 起，2000 步 / batch4 / seq2048 / lr1e-6；14:48–15:13；输出 `ckpt_sft_233000_v8c_clean_story.pt`。
- 30 题：overall **1.07**（eq0.9 / clarity1.2 / literary2.0 / creative0.7）；仍低于 V7d 1.20；**不采用**。
- 结论：审查发现的问题是真实的，但改造后不涨反降一点；说明 **瓶颈不在语料脏/体裁混**，在 1.5B 从零基座的叙事能力与训练目标。下一步不应再做纯 SFT 小修：优先做叙事 CPT（故事/小说/对话继续预训练）或换更大模型，其次 best-of-N/偏好优化。
