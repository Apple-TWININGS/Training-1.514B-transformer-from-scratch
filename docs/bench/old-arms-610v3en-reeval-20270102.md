# 保留旧臂的 610-v3en 重评（2027-01-02，进行中）

对象：权重仍在 002、此前只有 610-v1/v2 分的 10 个保留旧臂。按用户要求重跑 **610-v3en**（当前主榜）；规则 `judge_v5.6+patch+key1123b`；语义按统一口径 **hybrid 历史（300+：规则 pass 保留 + 规则失败用历史 2026-11-26 rubric 重判）**；独立历史 rubric 全题重判作为次要检查。语义为 2027-01-02 同批 API run。

| 旧臂（raw base 上的权重） | 610-v3en 规则 | 统一语义（hybrid 历史） | 独立历史 rubric | 备注 |
|---|---:|---:|---:|---|
| V5 clean | 328 | 352 | 240 | 历史短答参考 |
| V21 code/tool | **343** | **364** | 263 | 旧臂中最高；高于 raw SFT-10.2（334/362），低于 raw SFT-Soup（354/376） |
| V21 story | 327 | 347 | 239 | long-story 专家，通用低 |
| V27-2x | 325 | 345 | 252 | arith/logic 专家 |
| V28 English | 待跑 | 待跑 | 待跑 | 重评中 |
| V29 Agent+code | 待跑 | 待跑 | 待跑 | 重评中 |
| V31 knowledge | 待跑 | 待跑 | 待跑 | 重评中 |
| V31 fmt | 待跑 | 待跑 | 待跑 | 重评中 |
| V32 Agent+Code | 待跑 | 待跑 | 待跑 | 重评中（此前 610-v3 337） |
| V33-DPO2 | 待跑 | 待跑 | 待跑 | 重评中 |

对照（2027-01-02 同批或已验证，610-v3en）：raw SFT-10.2 334 / 统一语义 362；raw SFT-Soup 354 / 376；base 317 / 347；V21 CPT code/tool 331 / 353；V42b CPT 335 / 358；CPT SFT-Soup 331 / 355。

## 读法

- **V21 code/tool 在 v3en 上确实有高分**：规则 343（高于已发布 SFT-10.2 的 334）和统一语义 364（高于 SFT-10.2 的 362）。它仍是专项臂（agent/code），但这次重评说明“旧臂只有 v1/v2 分、可能被低估”的担心至少在 V21 code/tool 上成立。
- **V21 story / V27-2x / V5 clean 没有通用高分**：规则 325–328、统一语义 345–352，均低于 raw SFT-10.2（334/362）。
- 规则和统一语义基本同向；V21 code/tool 两者都高；V21 story 两者都低。
- 其他臂完成后补全；语义来自 `/root/autodl-tmp/eval/sem_v3en/oldarms_hist/`，聚合 `ops/bench/_hybrid_semantic_eval.py`。
- 注：V21 code/tool 原先在公开表里只有 610-v1 339；本轮已在 README/HF 主卡加上 v3en 343 / 统一语义 364。权重仍在，尚未发布。

（2027-01-02；进行中，剩余臂跑完后更新。）
