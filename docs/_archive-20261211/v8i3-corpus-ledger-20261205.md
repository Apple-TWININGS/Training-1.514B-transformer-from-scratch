# v8i3 语料台账（2026-12-05）

> 训练：002 `corpus-v2-full-v8i3`，12.50B 权重，从 step 172,150 续跑，日志 `_v7_full15.log`。
> 本表由 manifest 权重 + 实际 bins 统计；详表见 v8h 台账与各审计报告。

| 桶 | 权重B | 数据B | epoch | docs | 说明 |
|---|---:|---:|---:|---:|---|
| `new_zh` | 5.800 | 4.511 | 1.29 | 10,464,370 | v8i2_zh_clean：SPAM/广告/软文过滤 185,971 篇，内部去重 |
| `new_zh_mnbvc` | 1.300 | 1.041 | 1.25 | 1,885,153 | v8i2_mnbvc_clean：专利 169,153 篇剔除；法律文书按 10% 抽样保留 |
| `new_subject` | 0.150 | 0.116 | 1.29 | 117,680 | OCR 中文/英文教材，术语索引页剔除 2,236 篇；中英保留 |
| `new_k12` | 0.015 | 0.013 | 1.11 | 15,809 | 原有 K12 7.4M + 魔搭 OpenDataLab/K12textbook 6.07M，合并去重 |
| `new_project_code` | 0.035 | 0.035 | 1.00 | 5,533 | 本地真实项目代码，保留 repo/path/README；Raft C++ 大文件仍受限 |
| `new_letter` | 0.0006 | 0.00048 | 1.24 | 3,154 | API v9 letters/intel/polish + v11 letters，内部 SHA 去重 |
| `new_user_dialogue` | 0.0002 | 0.000165 | 1.21 | 1,894 | QQ/NapCat 单聊记录抽成 1,894 组问答；本地/内部使用 |
| `new_encyclopedia` | 0.600 | 0.739 | 0.81 | — | 百科；从 extra_knowledge 挪入 0.2B |
| `new_foreign_code` | 0.782 | 0.782 | 1.00 | 764,855 | codeparrot 过滤版 |
| `new_foreign_en` | 0.680 | 0.682 | 1.00 | 1,472,622 | FineWeb-Edu 100BT，已与 replay 全量去重 |
| `new_foreign_math` | 0.490 | 0.492 | 1.00 | 162,798 | OpenMathReasoning CoT |
| `replay_en/code/math/zh` | 2.157 | — | ≤1.0 | — | en 0.8 / code 0.8 / math 0.4 / zh 0.157 |
| `其它（table/agent/instr/story/behavior）` | 0.490 | — | ≤1.0 | — | format maintenance |

## 已验证的清洗/去重

- `new_zh ↔ new_zh_mnbvc` 全量文档 hash 互查：**交集 38 篇 / 14,337 token**（占 MNBVC 0.002% 文档、0.001% token），可忽略；
- `new_subject` 与 v8h 全桶做文档级去重（shared 0）；OCR 索引/术语表页剔除 2,236 篇；
- `new_k12` 与 subject/new_zh/MNBVC/百科/math 做文档级去重；K12textbook 与现有 K12 去重后合并；
- `new_project_code` 每个文件带 `# repo:` / `# path:` 头，保留 README 与目录结构；项目代码内部按文件去重；
- 旧 `new_dialogue`（dialog_zh3 碎片）整桶移除；`extra_knowledge`（游戏百科）整桶移除；`new_behavior` 0.038→0.020B；
- EOS：new_subject 117,680 docs / new_k12 15,809 / project 5,533 / user_dialogue 1,894 均 docs==EOS，空 EOS 与烂尾 0。

## 已知不足

- `new_project_code` 实际 34.85M token，未到 50M：Raft C++ 大文件受 1MB 单文件上限影响，仅进 8 个；
- `new_k12` 13.47M，未到 20–30M：魔搭 K12textbook 仅 6.07M，MNBVC 干净 K12 已接近上限；
- `new_subject` 保留中英教材 116.26M；如果只留中文仅 43.8M；
- 分桶 loss 是训练 step 的 batch loss，不是每桶验证集 loss，样本少，只能看趋势。