# SFT master 集（2026-10-31）

共 **10647** 条 → `master_sft.jsonl`

| tag | 来源 | 条数 |
|---|---|---|
| persona | 人设（用户逐条改过） | 33 |
| knowledge | 知识（百科摘抄→简化为小模型口吻） | 2 |
| code | LeetCode 全量题库 | 4,428 |
| debug | 故障排查（CPU/GPU/网络/安全/大模型工程） | 1,500 |
| notes | 学堂在线课程笔记/面试问答 | 1,612 |
| persona_story | 陈深人设故事（336M 第十六轮） | 912 |
| persona_identity | 身份问答 v1 | 159 |
| persona_identity | 身份问答 v2 | 155 |
| persona_identity | 身份问答 v3 | 0 |
| creative | 情绪/创作（S11） | 338 |
| tool | 工具调用 / JSON 输出（R9） | 557 |
| persona_life | 生活向（小吃/烤鸭/毛肚/清华/地理）从老配方提取 | 951 |

答案长度 min 1 · 中位 471 · max 3775 字

## 按 tag 分布

| tag | 条数 | 占比 |
|---|---|---|
| code | 4,428 | 41.6% |
| notes | 1,612 | 15.1% |
| debug | 1,500 | 14.1% |
| persona_life | 951 | 8.9% |
| persona_story | 912 | 8.6% |
| tool | 557 | 5.2% |
| creative | 338 | 3.2% |
| persona_identity | 314 | 2.9% |
| persona | 33 | 0.3% |
| knowledge | 2 | 0.0% |

> 对抗样本（`shen_adv.jsonl` 8 条）**没有并进来**——只做评测，不进训练。
> 人设只有 33 条：混训时建议占比 3–8%，靠重复采样，别靠文件条数。