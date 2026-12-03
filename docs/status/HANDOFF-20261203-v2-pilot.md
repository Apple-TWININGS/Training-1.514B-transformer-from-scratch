# HANDOFF — 2026-12-03 v2 CPT 1B pilot

> **Post-compression first read.** If you are resuming after context compression, read this file first, then check the live training/monitor below. Do not start new GPU jobs from old memory.

## 1. TL;DR

- **v2 text CPT is running**, not planned: 002 (2×A800), 1B-token pilot **from `resume93_latest.pt`**.
- ⚠️ **2026-12-03 10:51 修正**：09:23 启动的那次实际是**从零初始化**（`latest.pt` 不存在，trainer 没有加载 ckpt；日志无「续训」、进度 0%、loss 10.9→5.2）。10:51 停掉，恢复 `latest.pt -> resume93_latest.pt` 软链，10:52 重开。旧日志 `/root/_v2_pilot1b3.log` 只留档，**不要引用它的指标**。
- Live at 2026-12-03 11:00 CST: step **169,5xx**（= resume93 的 169,500 + 已跑 ~60 步；pilot 目标 5,086 步 / 1B token），**~20.8k tok/s**，loss **2.2–3.2**（resume93 在新 mix 上的正常水平），68 GB/card，gnorm 0.5–1.2。
- Baseline held-out val（新 10B，seq 4096）：**3.9506**；pilot 硬闸：1B 后 val ≤ **3.9006**（−0.05）且 NaN=0，见 `v2-data-plan-20261203.md` §4。
- Data is **doc-aligned, EOS-safe**; no mid-document truncation. 1B pilot corpus: `999,982,186` tokens.
- Checkpoint every 1000 steps (single atomic `latest.pt`, 17G, overwritten)。首次保存在绝对 step 170,000。
- 2h 巡检：`docs/bench/pilot1b-resume-monitor.jsonl`（loss/val/gnorm/tok/s/ckpt/磁盘）。
- **Do not connect the full 10B from the pilot checkpoint.** Full run restarts from `resume93` with a proper base→mid→decay schedule; new mix + gates in `v2-data-plan-20261203.md`.
- 021 is shut down; 019 is storage/no-GPU; 002 is the only active machine.

## 2. Live training (002)

| item | value |
|---|---|
| machine | 002, 2×A800-80GB, 2026-12-03 |
| start | from `resume93_latest.pt` (33.325B tokens)，通过 `ckpt_v2_pilot1b3/latest.pt` 软链加载 |
| trainer | `/root/repo/ops/train/_train_1b_v2_smoke.py` (copy of 002-era `_train_1b_v2.py` + V2Sampler + save-at-smoke-stop) |
| sampler | `/root/repo/ops/train/_v2_sampler.py` (`V2Sampler`, sequential memmap, 4 profiles) |
| data | `/root/autodl-tmp/corpus-v2-pilot1b3` |
| output | `/root/autodl-tmp/ckpt_v2_pilot1b3/latest.pt` |
| log | `/root/_v2_pilot1b3_resume.log`（旧 `/root/_v2_pilot1b3.log` 是从零跑，留档勿用） |
| command | see §2.1 |
| checkpoint | every 1000 steps；原子 tmp+replace；只留一个 latest，不累积；首次在 step 170,000 |
| monitor | `.cache/pilot_monitor.py` 2h loop → `docs/bench/pilot1b-resume-monitor.jsonl`；val 脚本 `ops/train/_val_loss_smoke.py`（bf16 + CE 分块，训练中可跑，~36s），val bin `corpus-v2-pilot1b3/val/val.bin`（2M tokens） |

### 2.1 exact launch

**重启前必须确认 checkpoint 存在**（trainer 只自动读 `<out>/latest.pt`，没有 `--resume` 参数）：

```bash
ln -sf /root/autodl-tmp/resume93_latest.pt /root/autodl-tmp/ckpt_v2_pilot1b3/latest.pt
# 启动后日志必须出现：续训：ckpt step 169500 · 已看 33.33B token
# 且「进入 base 阶段（进度 73%）」；若进度 0% / 无「续训」= 从零，立刻停
```

```bash
cd /root/repo && TRAIN_COMPILE=1 SAMPLER_FF=0 \
  V2_CORP=/root/autodl-tmp/corpus-v2-pilot1b3 \
  NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 PREFETCH_DEPTH=16 \
  torchrun --nproc_per_node=2 --master_port=29611 \
  ops/train/_train_1b_v2_smoke.py --config config-1_5b.yaml \
  --micro 3 --seq 4096 --accum 8 --out /root/autodl-tmp/ckpt_v2_pilot1b3 \
  --tokens 45.825e9 --stages 0.75,0.93 --smoke 5086 \
  --save-every 1000 --log-every 10
```

Notes:
- This uses the **old fast trainer** (13,140 tok/s single card, ~21.6k dual). Our `_train_v2.py` was only 12.7k total on 2 cards and has `module._orig_mod.`/optimizer-state/arch loading pitfalls; do not switch back without re-testing.
- `--smoke 5086` stops at ~1B tokens; save-at-smoke-stop was patched in.
- `SAMPLER_FF=0` starts the new corpus from its beginning; no fast-forward replay.

## 3. 1B pilot corpus

Path: `/root/autodl-tmp/corpus-v2-pilot1b3`, manifest there. All profiles **end on token id 1 (EOS)**; slices are whole EOS-terminated docs; no mid-doc cut.

| profile | tokens | EOS | EOS/M | provenance |
|---|---:|---:|---:|---|
| zh_high | 399,999,962 | 1,057,290 | 2,643 | new 10B `ladder_10b_final`, audited new material |
| instr | 199,998,510 | 153,093 | 765 | UltraChat-200k `train_sft`, unseen; EOS per conversation |
| code_math | 199,994,839 | 100,046 | 500 | corpus-v21 replay, explicit replay |
| en | 199,988,875 | 182,963 | 915 | corpus-v21 `en_edu` replay, explicit replay |
| **total** | **999,982,186** | | | |

Dedup policy（2026-12-03 修订，分语言/分桶，详见 `v2-data-plan-20261203.md` §3）：
- zh_high: new 10B, 13-gram audit already done; do not replace with corpus-v21 (seen in 36B).
- instr: UltraChat, never in pretraining.
- code_math/en: **replay**, do not count as new.
- 行为桶：合成数据只做精确哈希；真实文本（年报/glaive）才走 n-gram；英文按 13 词、中文按 13 字。
- Never mix corpus-v21 MNBVC/books/wiki into zh_high without dedup; v21/v22 were largely consumed by the 36B run.

Builders:
- `ops/corpus/_build_instr_bin_eos.py`
- `ops/corpus/_build_pilot1b_v3.py` (doc-aligned/EOS copy)
- `ops/corpus/_build_val_bin.py` (held-out 2M from new10B, offset 410M; pilot uses first 400M)

## 4. Why not `_train_v2.py` / BlockSampler

- `_train_v2.py` on 2 cards: ~12.7k tok/s total; old trainer single card: 13.1k. The bottleneck is the trainer, not DDP/data/CE/bucket (old agent tested; CE bf16 was slower, micro3 no gain, prefetch no gain).
- `BlockSampler` on `corpus-v2-46b` fails (`_shards` empty → “采样失败”); its v21/mask layout is incompatible.
- `V2Sampler` is the working adapter: 4 profiles, sequential memmap, returns `need+1` tokens, sets `last_prof`.

## 5. Pending / next steps (priority order)

1. **Watch 1B pilot** to 5,086 steps（10:52 起，ETA ~23:40 CST）。硬闸见 `v2-data-plan-20261203.md` §4：
   val ≤ 3.9006、NaN=0、gnorm p99<5；任一不过就不开 10B。
2. **Agent + table/RAG 桶**：pilot 版已落盘（各 ~30M token，`/root/autodl-tmp/corpus-v2-buckets/`，
   构建器 `ops/corpus/_build_v2_buckets.py`）。全量 10B 前需补真实数据：
   - Agent：重下 xlam/API-Bank/ToolACE（raw 数据当时被删，~600MB）→ 真实轨迹 + 合成补足 300M；
   - 表格/RAG：合成可扩，但真实中文表格源只有年报节选 ~24M，需再找 1–2 个源（财务/统计年鉴）。
3. **Story work**（用户优先级）：10% 中文叙事桶；现有 guten/novel 是 corpus-v21 → **replay**，真新料不足。
   续写 SFT：prefix 65% → continuation 35%，5–10万对，加负例（重开/总结/出戏/改人名）；小 DPO；CPT 后再做。
4. **Full 10B** only if pilot passes: restart from `resume93`（not pilot checkpoint）, total ~45.825e9,
   stages 0.75/0.93, new mix 30/10/23/20/3/4/10（§6）。

## 6. 10B mix target (revised 2026-12-03)

| bucket | share |
|---|---:|
| Chinese knowledge/encyclopedia/books | 31% |
| Chinese narrative/story | 10% |
| Chinese-English instruction/format | 22% |
| code + math (with process) | 20% |
| Agent trajectories | 3% |
| table/RAG grounded QA | 4% |
| high-quality English | 10% |

依据/缺口/闸门：`v2-data-plan-20261203.md`（英文 15→10；13-gram 分语言；pilot 判据写死）。

## 7. Vision + 8K context

- `v2.1-VL` (frozen SigLIP + projector + LoRA) is a **plug-in on the text base**. 10B CPT changes text weights:
  - the **old vision checkpoint remains usable as-is**;
  - a new vision model on the new base must **re-tune projector/LoRA**; text CPT does not preserve vision automatically.
- 8K/32K context is a **separate length ladder**. 4K CPT does not create it; old 8K/YaRN checkpoint is unaffected. After full CPT, rerun context extension on the new base if needed.

## 8. Infra

- 002: `ssh -p 20639 root@connect.nma1.seetacloud.com`, key `D:\from-laptop\.ssh\a800`; 2 GPUs; disk ~91G free.
- 021: shut down (was 2×A800); data copied to 002.
- 019: storage, no GPU; `/root/autodl-tmp/from002_unused/from021/` holds old 021 archives.
- 002 balance was low on 2026-12-02; user said will recharge. Check balance before launching multi-day full 10B.

## 9. Artifacts / commits

- README / README.zh / docs/PAPER.md updated: `cc4f8e9`, `7e21dcb`.
- 配比/去重/判据修订：`docs/status/v2-data-plan-20261203.md`
- 行为桶构建器：`ops/corpus/_build_v2_buckets.py`（agent / table_rag 子命令）
- val 脚本：`ops/train/_val_loss_smoke.py`（bf16 权重 + CE 分块，训练中也能跑，~36s）
- HardBench v1 board: `docs/bench/hardbench-v1-leaderboard-20261202.md` / `.png`; v0 archived.
- Story probe: `docs/bench/story-probe-20261202.md` (our 1.5B collapses; Qwen/MiniCPM normal; R1 meta).
- Table-tool negative result: `docs/bench/table-tool-v0-20261202.md`.

## 10. Don'ts

- **不要在 `<out>/latest.pt` 不存在时启动**：trainer 没有 `--resume`，只会静默从零初始化；启动后必须看到「续训：ckpt step 169500 · 已看 33.33B」和「进度 73%」。
- 不要引用旧 `/root/_v2_pilot1b3.log` 的 loss（那是从零初始化的一次误跑，10:51 已停）。
- Do not resume training from the pilot's checkpoint into a 12B schedule (LR would jump decay→mid).
- Do not use `corpus-v21` MNBVC/books/wiki as “new” zh data; they are seen.
- Do not launch a multi-day full run without a 2h monitor and checkpoint/val plan.
- Do not “fix” table/agent by adding direct-answer SFT; use tool execution/system layer.
