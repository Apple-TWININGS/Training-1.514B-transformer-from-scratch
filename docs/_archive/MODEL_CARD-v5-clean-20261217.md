> **Historical / archived (2026-12-26).** This is the OSS-1.5B-v5-clean card from 2026-12-17, retained for reference. V5 clean is **not** the public release: the released checkpoint is **SFT-10.2 final** on Hugging Face ([WILL-GSL/Laniakea-1.5B-from-scratch](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch)). The “HF 尚未发布” status below is superseded.

# OSS-1.5B 模型卡（2026-12-17）

> 当前主推：**OSS-1.5B-v5-clean**（SFT233k，clean 610）。本文替代 2026-12-13 的 v6 模型卡；v6/V7/SFT224.5k 为历史对照臂。

## 一、身份
| 项 | 值 |
|---|---|
| 名称 | OSS-1.5B-v5-clean（内部代号 Laniakea） |
| 参数 | 1,513,627,776（d=2304, L=28, h=16, kv=4, hidden=5120, vocab=65536） |
| 架构 | 自研 GPT500（modern: RMSNorm + SwiGLU + GQA + RoPE + QK-norm + tied embedding） |
| 训练方式 | **从零训练，无任何外部预训练权重** |
| 算力 | 2 × A800 80GB |
| 训练量 | 45.8B token（CPT 41.5B + 退火 4.3B）；基座最新保存 **step 233,000 / 45,809,811,456 tokens** |
| 基座状态 | 233,070/233,078 时因缺旧分片 `k12__zhwiki_clean__zhwiki_p0_0024.clean.bin` 退出；latest=233,000，未生成 233,078（差 78 步≈0.03%）。无 NaN/gnorm/磁盘问题；15:00 审计 PPL **12.5802**（CE 2.5321，09:00 12.6674，−0.69%） |

## 二、SFT 与数据
| 项 | 值 |
|---|---|
| 臂 | `ckpt_sft_233000_v5_style80_deleak.pt`（051 `<CKPT_DIR>/`） |
| md5 / 大小 | `f081c7a6996b4e83ab15733a7654528f` / 6,054,635,195 bytes（5.7G） |
| 基座 | `ckpt_a3_233000.pt`（md5 `0546af1a10d506e0c814be9a2f871d37`） |
| 数据 | `mix_v7_deleak` 195,266 行 + **`fact_fix_v2` 1,000 行** = **196,266 行**（md5 `a20ada704fe64379c87c06a158527ab2`） |
| 去泄漏 | 610 exact/near/contain 已清；fact227 exact/near 已清；open20_v2 已清；610 可重新作为独立评测 |
| 配比 | style80：`fact_fix 80 / short_know 1.5 / open_chat 2.0 / long_regen 0.6 / long_answer 0.8`；实测 fact_fix 30.3% 采样 |
| 训练 | 051 单卡；1500 步、batch 4、seq 2048、lr 1e-6、warmup 100；2026-12-16 20:17–20:38；末 loss 1.7762 |

## 三、评测（clean 口径）
| 指标 | V5 clean | 历史对照 |
|---|---:|---|
| **610 规则（clean）** | **330 / 610（54.1%）** | style80 311；raw228.5 312；v6 327 |
| **610 语义（clean，旧 rubric）** | **361 / 610** | v6 340；V7 343；style80 343；SFT224.5k 339；ctV3 338 |
| 610 分维（语义） | knowledge 70/87、domain 94/140、agent 44/125、safety 38/49、creative 19/30、code 6/25、reasoning 17/47、translation 23/30、english 23/30 | — |
| **新题集 80 题（独立）** | **21/80，helpful 1.75** | raw228.5 21/80 1.74；style80 17/80 1.65；v2 19/80 1.75；v3 20/80 1.69；v4 19/80 1.73 |
| open20 | 中位 **61 字** / mean 81.5 / rep 0.029 | style80 75；SFT224.5k 153.5 |
| open20-v2 | 6/22 fact_ok，helpful 1.50 | style80 6/22，1.73；v2 6/22，1.59 |
| 事实 227（clean） | **待重测**（`mix_v7_deleak` 已清 fact227 exact/near；旧 style80 为 35.7%） | 旧臂 41–59% |

> 610 语义 361 是 `sem610.py` 旧 rubric（规则判错后交 DeepSeek 重判，与 v6/V7/style80 的 343 同尺），不是 0/1 严格 judge v5 的 236。610 已去泄漏，但仍是自建题；新题集与 open20-v2 同步披露。

## 四、已知弱项（主动披露）
1. **答案短**：open20 中位 61 字；长答未解决；长答 v1/v2/v3 尝试（51.5/78/73 字）失败。
2. **新题推理/代码/工具弱**：reasoning 0/10、code 1/10、tool 2/10；knowledge 2/10（raw 4/10）；SFT 仍压新知识。
3. **事实错误率**：clean fact227 尚未重测；历史旧臂 41–59%，style80 最好 35.7%；仍需人工复核。
4. **长答/人格/故事/EQ**：V5 clean 不是通用长答或人格模型；陈深人格臂（故事、笑话、接地气、EQ、代码、人格；法律合规权重 0）数据已定位 E:，尚未训练。
5. **自建评测**：610/newbench 均为自建；无第三方榜单/红队；610 旧 rubric 有 ±few 波动。

## 五、用途与 HF 状态
- **适合**：内部风控/合规短中答、事实型问答、结构化审查；作为后续专精臂的干净基线。
- **不适合**：长文写作、开放长答、生产级代码/工具 Agent、无人工复核的正式结论。
- **HF 状态：尚未发布。** 发前清单：① clean fact227（≤约 35–40% 且可披露）；② safety/红队 + 拒答/共情抽检；③ 导出 HF 格式（safetensors）与 GGUF（f16/q8）；④ 模型卡、LICENSE、数据来源/去泄漏说明、评测脚本与随机种子；⑤ 与 Qwen2.5-1.5B/Puro 同尺对照与限制声明。
- **V5 clean 的定位**：可作为 HF 的“短中答/合规”候选；若要通用/人格/长答模型，先训练陈深人格臂或长答专臂，再决定单发还是分开发布。

## 六、复现
- 基座：`ckpt_a3_233000.pt`（051；002 有 `latest_233000_backup.pt` 全量备份）
- 数据：`mix_v7_v5_clean.jsonl`（051 `<CKPT_DIR>/`）
- 训练：`ops/train/_sft_from_ckpt_051.py`，`_mix_v8_style80.json`
- 评测：`ops/eval/_board610_run.py` + `_board610_score.py`（规则）+ `.cache/sem610.py`（旧 rubric 语义）；`_judge_open.py`（新题集/open20-v2）
- 冷备：049 `<CKPT_DIR>/cold20261212/sft_v5_clean_233000.pt`（2026-12-17 00:47:36 完成，md5 `f081c7a6996b4e83ab15733a7654528f`；E 盘同 md5 已校验）；E 盘目标 `E:\checkpoint\oss-v5-clean\`（本地下载带宽限制 ~0.17MB/s）
- 历史：V6 340/355（fact 55.9%）、V7@216.5k 343/354（fact 59.0%）、ctV3 338/347（tool 48/125）、SFT224.5k 339/350（long 153.5，fact 52.4%）、style80 343/350（fact 35.7%）
