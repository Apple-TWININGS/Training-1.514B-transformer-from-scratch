# 退火语料配比（cleaned，2026-12-10）

加权总量 11.31B token，33 个桶；下刷为占比（与清洗前一致，只去重去噪）。

| 桶 | 权重 | 占比 |
|---|---:|---:|
| new_zh 中文网页 | 3.465B | 30.6% |
| new_encyclopedia 百科 | 2.268B | 20.0% |
| replay_code 代码回放 | 1.173B | 10.4% |
| new_foreign_code 英文代码 | 0.767B | 6.8% |
| replay_en 英文回放 | 0.712B | 6.3% |
| new_foreign_en 英文 | 0.669B | 5.9% |
| replay_math 数学回放 | 0.537B | 4.7% |
| new_zh_mnbvc 中文网页 | 0.449B | 4.0% |
| new_foreign_math 英文数学 | 0.318B | 2.8% |
| replay_zh 中文回放 | 0.197B | 1.7% |
| 其余 23 桶（教育/法律/技术/推理/工具/Agent 等） | 0.759B | 6.7% |

清洗规则：跨桶 128-token 哈希去重、license 头过滤、网页样板词过滤、<8 token 丢弃、replay_math 数学内容过滤；总保留率约 95%。
