# v2 全量 CPT 已开跑（2026-12-03 16:27 CST）

> 接 `HANDOFF-20261203-v2-pilot.md` / `v2-data-plan-20261203.md`。本文记录：pilot 提前收尾的原因、全量语料构成、启动命令、监控与判据。

## 1. 状态

- 16:27 起，002（2×A800）从 **resume93（step 169,500 / 33.33B token）** 继续训 **12.5B token**，
  直到预算 **45.825B**：`总步数 233,078`，剩余约 **63,578 步**。
- 日志：`/root/_v2_full.log`；输出：`/root/autodl-tmp/ckpt_v2_full/latest.pt`（每 1000 步原子写，约 2.5h 一次）。
- 启动即 `续训 step 169500 · 进度 73%（base 阶段）`；首步 loss 3.1–3.5，gnorm 0.5–1.4，19.6k tok/s 爬坡中（稳态 ~21.7k）。
- 按 21.7k tok/s 估算：**ETA ≈ 6.7 天**（12.5B tokens；2026-12-10 前后）。
- 2h 巡检：`.cache/pilot_monitor.py` → `docs/bench/v2-full-monitor.jsonl`（loss/tok/s/gnorm/val/ckpt/磁盘）。
  val baseline（resume93，seq4096）：**3.9506**。

## 2. 为什么 pilot 提前停（0.33B 而非 1B）

- pilot 硬闸：1B 后 val ≤ **3.9006**（baseline 3.9506 − 0.05）、NaN=0、gnorm p99<5。
- 实际在 **step 171,200（≈0.33B）** 时 val = **3.8840（−0.0666）**，NaN=0、gnorm 0.5–1.4，已提前过闸；
  剩余 0.67B 的边际验证收益低，而 GPU 停一天=全量晚一天。
- 因此 16:26 停 pilot（checkpoint 保留在 `/root/autodl-tmp/ckpt_v2_pilot1b3/latest.pt`，step 171,000），
  16:27 起全量；pilot 的 4-profile 语料不动（留作对照/复跑）。

## 3. 全量语料 `corpus-v2-full`（15.73B，11 profiles）

目录：`/root/autodl-tmp/corpus-v2-full`（全部 symlink，不额外占盘）。采样按 profile 文件大小加权
（`V2Sampler` 原有逻辑），训 12.5B ≈ 接近一遍过 15.73B，实际消耗约：

| profile | 语料 | 预计训练 tokens（按比例） |
|---|---:|---:|
| new_zh（新 10B 中文） | 10.00B | 7.95B |
| replay_book（书/叙事） | 1.81B | 1.44B |
| replay_code | 1.23B | 0.98B |
| replay_math | 0.42B | 0.33B |
| replay_en | 0.68B | 0.54B |
| replay_wiki | 0.33B | 0.26B |
| replay_qa | 0.21B | 0.17B |
| replay_dialog | 0.01B | 0.01B |
| **agent_traj（新行为桶）** | 0.38B | 0.30B |
| **table_rag（新行为桶）** | 0.45B | 0.36B |
| instr（UltraChat） | 0.20B | 0.16B |
| **合计** | **15.73B** | **12.5B** |

说明：这是"新 10B 主料 + 行为桶 + 回放"的可行配比；review 里"指令 23%"没法用现有数据硬凑，
指令/格式主要留给 CPT 后的 SFT（见 §5），避免把新 10B 知识挤掉。Agent/table 共 5.3%，
比原 2%/3% 略高，且是"真轨迹+合成"混合（DSH 真日志 6.1M 在 pilot 版里已验证）。

## 4. 启动命令（可复现）

```bash
cd /root/repo && TRAIN_COMPILE=1 SAMPLER_FF=0 \
  V2_CORP=/root/autodl-tmp/corpus-v2-full \
  NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 PREFETCH_DEPTH=16 \
  torchrun --nproc_per_node=2 --master_port=29612 \
  ops/train/_train_1b_v2_smoke.py --config config-1_5b.yaml \
  --micro 3 --seq 4096 --accum 8 --out /root/autodl-tmp/ckpt_v2_full \
  --tokens 45.825e9 --stages 0.75,0.93 --save-every 1000 --log-every 10
```

重启注意：`latest.pt` 必须先存在（现在软链到 `resume93_latest.pt`）；启动日志必须出现
`续训：ckpt step 169500` 和 `进度 73%`，否则是从零跑，立刻停。

## 5. 之后的"救回来"路径

1. **CPT 期间并行准备**：故事续写 SFT（5–10 万对：prefix 65%→continuation 35%，负例：重开/总结/出戏/改人名）、
   agent/table 桶继续扩、RAG 库扩充（中台 1,872 篇已接进 chat 索引）。
2. **CPT 结束后**：故事续写 SFT + 小 DPO → story probe（≥300 字、不重开、不改人名）；610/Bench500 净提升、安全不降。
3. **判据**：610 semantic > 304（现最佳 304=293）；Bench500 不降；en150 掉 ≤2；HardBench v1 不崩。
4. 如果 CPT 后知识/格式提升不明显：review 的"指令/格式 23%"要在 SFT 阶段补，不回头重烧 CPT。
