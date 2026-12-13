# 610-long v1（2026-12-13）

把 knowledge/domain/reasoning/english/translation/creative 六维从“短答”改为“结构化长答”：
- 删除 len_max，新增 len_min（知识/领域 200 字）
- max_tok 128 → 512
- 题面追加：结论先行 + 分点依据 + 不确定要说明

| 文件 | 题数 | 改造数 |
|---|---:|---:|
| bench300-v3-long.json | 299 | 164 |
| tool_125.json | 125 | 0 |
| supp_200-long.json | 200 | 200 |
