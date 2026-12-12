# 12/14 执行手册（终态基座 → CPT → 事实清洗 → SFT → 评测）

> 目标：610 事实校正分 ≥ 280（当前 ctV3 278）、事实错误率 ≤ 25%（当前 41–44%）。
> 原则：**事实闸不过不训练；数据不清洗不上基座。**

## 0. 前置（12/14 傍晚，002 到 233,078）
| 机器 | 状态 | 用途 |
|---|---|---|
| 002 | A 退火完成（233,078） | 冻结基座、两段 0.5B 代码 CPT |
| 019 | 开机（无卡即可先跑数据） | 数据清洗、审计、SFT、评测 |
| 049 | 冷备 | 220k/终态基座备份 |

## 1. 002：冻结终态基座 + CPT（`ops/train/_post_final_cpt.sh` 已就位）
```bash
nohup setsid bash ops/train/_post_final_cpt.sh > /root/_post_final.log 2>&1 &
```
- 自动等 step 233,078 → 冻结 `_base_final.pt`
- **CPT-A**：codetool 配比 0.5B，lr 1e-5（复刻 ctV3 的 338 配方）
- **CPT-B**：退火配比 + 代码加权（代码约 35%），lr 5e-6（保守）
- 产物：`ckpt_post/oss_final_cptA.pt` / `oss_final_cptB.pt`，各带 md5

## 2. 拷贝到 019
```bash
# 在 019 上
scp -P 20639 -i ~/.ssh/id_ed25519 root@<002>:/root/autodl-tmp/ckpt_post/oss_final_cptA.pt /root/autodl-tmp/ckpt_final_cpt.pt
```
（或先跑 CPT-B，用 `BASE=` 覆盖）

## 3. 019：事实清洗 → 审计闸门 → SFT（`ops/sft/_chain_1214_sft.sh`）
```bash
nohup setsid bash ops/sft/_chain_1214_sft.sh > /root/_chain1214.log 2>&1 &
```
链路：
1. `_filter_sft_facts.py`：对 knowledge/know/wikidata/k12 逐条核查，剔除事实错误行（缓存复用，约 2–3 小时、¥3–5）
2. `_audit_sft_facts.py --max-rate 0.15`：**抽检 >15% 直接退出，不训练**
3. SFT 1,500 步（lr 1e-6，warmup 100）
4. 610 + K12 + 事实闸（knowledge/domain）

## 4. 决策门槛
| 指标 | 门槛 | 处理 |
|---|---|---|
| 事实错误率（数据） | ≤15% | 否则回到清洗/替换数据 |
| 610 事实校正分 | ≥280 | 否则回退 ctV3（278） |
| 事实错误率（模型） | ≤25% | 否则继续清洗或加事实训练块 |
| K12 | ≥15% | 低于则调混料 |

## 5. 交付
- 通过门槛后：导出 bf16 + f16/q8 GGUF（`ops/serve/export_gguf.py`）
- 更新账本、榜单（带事实错误率列）、评审包
- 冷备终态臂 + 基座到 049，md5 双向校验
