# 500M 0.8B CPT 停跑诊断：重启 LR 3e-5 太高（2027-01-01）

## 0. 结论

**0.8B 续训的 val 变差不是 mix_v3 的锅，是续训起点 + LR 的问题**：50M dense 结束时 lr 已 cosine 降到
**3e-6**；0.8B 脚本 warm 200 步后**常值 3e-5（= 10×）**，fresh AdamW，直接把它从低 lr 的谷底踢了出来。
1000 步（8.19M token）对照实验（起点同 50M dense、同 batch/opt/seed、warmup 200、之后常数 lr）：

| 实验（1000 步，起点 val=3.4086 / val2=2.6902） | val(wiki) | Δ | val2(in-dist) | Δ | train loss |
|---|---:|---:|---:|---:|---:|
| v3 mix, lr **3e-5**（= 0.8B 原配置） | 3.4824 | **+0.074** | 2.7734 | **+0.083** | 2.6538 |
| v3 mix, lr 1.5e-5 | 3.4041 | −0.005 | 2.7185 | +0.028 | 2.6155 |
| v3 mix, lr **3e-6** | **3.3663** | **−0.042** | **2.6895** | **−0.001** | 2.5973 |
| v2 mix（50M 那套）, lr 3e-5 | 3.5721 | **+0.164** | 2.7803 | +0.090 | 2.3908 |

→ **同 lr 3e-5 下，v2 mix 也变差（wiki 更差 +0.164）**；同 v3 mix 下，降到 3e-6 反而变好。
LR 是主因；mix_v3 无责。train loss 在 3e-5 下反而更高（2.65 vs 2.60）/ v2 3e-5 最低（2.39，纯能力分布）——
是「偏离原分布」还是「优化尺度太大」：两版 mix 在 3e-5 都比 3e-6 差，且原 50M run 是 cosine 衰减到 3e-6 收尾。

## 1. 停跑时的状态

- 0.8B CPT（`ops/scaling/_cpt_500m_continue.py`，15553）2026-12-31 20:58 本地启动；
  **停在 step 64,000（≈0.524B token）**（2027-01-01 01:12 本地；脚本 `_cpt_500m_continue.py` 已被杀，GPU 释放）。
- 起点：`M500L_S16_CPT50M.pt`（50M dense）；6,103 步（50M token）@ lr 3e-5，**cosine 3e-5→3e-6**（`lr_floor=0.1`），
  warmup 200 → 结束时 lr=3e-6；val 3.6583→3.4086、in-dist 3.3745→2.6902。
- 0.8B 脚本：warm 200 从 0.25× 起（7.5e-6→3e-5），之后**常数 3e-5**，最后 10% 衰减到 1e-6。

| 检查点（0.8B run） | step | val(wiki) | val2(in-dist) |
|---|---:|---:|---:|
| start（=50M dense） | 0 | 3.4086 | 2.6902 |
| 0.2B | 24,414 | **4.1431** (+0.73) | **2.8194** (+0.13) |
| 0.4B | 48,828 | **4.3926** (+0.98) | **2.8073** (+0.12) |
| （0.6B 未到，73,242；停在 64,000） | | | |

0.4B ckpt 的 610-v1 也退步（三套判据全退）：

| 臂 | L0 | strict | LLM 0/1 |
|---|---:|---:|---:|
| S16（起点） | 104 | 82 | 26 |
| S16+50M CPT dense | **151** | **131** | **50** |
| 0.8B CPT @0.4B | **130** | **123** | **41** |

0.4B 分维（L0）：safety 9→**32**（大量短拒答式输出反而过安全题），knowledge 36→19、domain 33→25、
agent 17→12、english 9→6、translation 4→0、eq 15→13、code 1→0、creative 7→5；属于整体行为漂移，不是能力涨跌互换。

## 2. 诊断实验（15553，2027-01-01 02:13–02:29，GPU 独占）

脚本 `/root/_diag_cpt_lr.py`（复用 `_cpt_500m_continue.py` 的 build/eval_val/lr_at；不存 ckpt）：
起点 `M500L_S16_CPT50M.pt`、bs 8×seq1024、AdamW (0.9,0.95) wd 0.1、clip 1.0、seed 20261231、
**warmup 200 后常数 lr**（与 0.8B 前 90% 的 regime 一致）；每 run 1000 步 = 8.19M token，末尾评 wiki/in-dist val。
原始：`docs/bench/cpt-500m-0p8b-diag-20270101/_diag_*.json`、`_diag_cpt_lr.log`。

补充：`val2`（4 个 held-out 切片各 262k：fineweb_edu-001 / zh_edu-001 / math clean__part-001 / parallel_0002）
在 v3 mix 里已把对应 4 个池子（部分）加进训练分片，**不再严格 held-out**（但仍是「同分布」监控；wiki val 是干净监控）。
两把 val 在这几组实验里同向，结论不变。

## 3. 建议（若要重跑 0.8B）

1. **从 50M dense 重起，peak lr 用 3e-6 ~ 5e-6**（不是 3e-5）；warmup 200 从 ~1e-6 起，全程 cosine/线性降到 1e-6；
   或两段式：先 0.2B @ 3e-6（val 有改善再抬到 5e-6）。
2. **先设守门**：0.2B 里程碑要求 val ≤ 起点（wiki ≤ 3.41、in-dist ≤ 2.69）；不满足就停（本次 0.2B 就该停）。
3. mix 仍可用 v3（capability 80% + replay 20%）；本诊断未发现 v3 本身有害。
4. 保留的 ckpt：`moe500_ctp_200M_step24414.pt`、`moe500_ctp_400M_step48828.pt`（未删；仅作诊断/对照）。
   0.8B @0.4B 的 610 答卷：`docs/bench/cpt-500m-0p8b-diag-20270101/cpt_800m_400M_610v1.jsonl`。

## 4. 按建议重跑（2027-01-01 02:35 本地启动）

- 从同一个 50M dense 重启：`--lr 4e-6`（peak 4e-6；warm 200 从 0.25×=1e-6 → 4e-6；最后 10% 衰减，终值 ≈1.33e-7）、
  mix_v3 不变、800M token（97,656 步）、`--guard-at 0.2`。
- **守门**：0.2B 里程碑（step 24,414）若 `val(wiki) > 3.4086` 或 `val2 > 2.6902`（起点）→ 脚本打印 `GUARD_FAIL` 并返回 3 停跑；
  通过则继续到 0.4/0.6/0.8B。起点：val 3.4086 / val2 2.6902。
- 产物：ckpt `/root/autodl-tmp/moe_500m_toy/cpt_800m_lr4e6_ckpts/`；结果 `/root/autodl-tmp/moe_500m_toy/cpt_800m_lr4e6_results.json`；
  日志 `/root/_cpt_500m_800m_lr4e6.log`（15553）。0.2B 里程碑 ETA ≈ 本地 04:05（02:35 + 1.5h）。
- 磁盘：15553 只剩 ~5.4G；已后台把旧失败的 0.8B ckpt（0.2B/0.4B）与旧 lr1e-4 玩具的 `capability_ckpts` 搬到冷备
  （脚本 `/root/_move_old_ckpts_cold.sh`，md5 校验后删本地，日志 `/root/_move_old_ckpts_cold.log`），腾 ~10G 给新 4 个 ckpt。

## 5. 第三、四次重跑（2027-01-01）

### 5.1 第二次重跑（lr 4e-6 + 0.2B 守门，2027-01-01 02:35 本地起）—— 0.2B 守门失败

- 结果（05:08 本地，step 24,414）：**val(wiki) 3.5392**（起点 3.4086，**+0.1306**）/ val2(in-dist) **2.6957**（起点 2.6902，+0.0055）
  → 打印 `GUARD_FAIL -> stop`（返回 3）。跑了 95.1 min、35,154 tok/s。
- 产物：ckpt `/root/autodl-tmp/moe_500m_toy/cpt_800m_lr4e6_ckpts/moe500_ctp_200M_step24414.pt`（2.04GB，保留）；
  结果 `/root/autodl-tmp/moe_500m_toy/cpt_800m_lr4e6_results.json`；日志 `/root/_cpt_500m_800m_lr4e6.log`；15553。
- 结论：4e-6 仍偏大；in-dist 基本持平但 wiki 明显漂（+0.13）。"1000 步 3e-6 略变好"不能外推到 0.2B。

### 5.2 第三次重跑（lr 2e-6 + 0.2B 守门，2027-01-01 09:00 本地起，方案 ①）—— 进行中

- 参数：从同一 50M dense；`--lr 2e-6`（peak；warm 200 从 0.25×=5e-7 → 2e-6；最后 10% 衰减）；mix_v3 不变；800M token（97,656 步）；
  `--guard-at 0.2`（0.2B 里程碑若 val>3.4086 或 val2>2.6902 → GUARD_FAIL 停）。
- 产物：save-dir `/root/autodl-tmp/moe_500m_toy/cpt_800m_lr2e6_ckpts/`；结果 `/root/autodl-tmp/moe_500m_toy/cpt_800m_lr2e6_results.json`；
  日志 `/root/_cpt_500m_800m_lr2e6.log`。0.2B 守门 ETA ≈ 本地 10:30–10:40（~95 min）。
- 同刻已**关闭 7B 聊天页**（停 15553 上 `_ds7b_chat_server.py` 与本机 SSH 隧道；脚本/记录保留），GPU 让给 CPT。

### 5.3 预置 fallback：replay 加权 mix（方案 ②，待用）

- `/root/autodl-tmp/moe500_mix_v3_r15/`：符号链接复用 v3 的 16 个 profile 目录 + 改 `manifest.json`：
  `old_wiki.sample_weight` 55M→**150M**（相对权重 15%；总权重 1,095M → **实际占比 13.7%**，capability 73.1% / replay 26.9%）；
  sampler 自测（`SAMPLER_SELFTEST=1`，2 万次）old_wiki **13.9%**。
- 用法（若 2e-6 也守门失败）：
  `--corp /root/autodl-tmp/moe500_mix_v3_r15 --lr 4e-6 --guard-at 0.2`
  仍保留 lr 2e-6 这版守门结果作对照；mix 变体仅此一处（old_wiki 加权），其余 profile 权重未动。

### 5.4 方案 ① 结果（lr 2e-6）与方案 ② 启动（replay 加权 mix + lr 4e-6）

- **① lr 2e-6：0.2B 守门 FAIL** —— step 24,414，val(wiki) **3.4404**（起点 3.4086，**+0.0318**）/ val2(in-dist) **2.6824**（起点 2.6902，**−0.0078**），
  88.4 min 自动停；ckpt `cpt_800m_lr2e6_ckpts/moe500_ctp_200M_step24414.pt`（保留），结果 `cpt_800m_lr2e6_results.json`，日志 `/root/_cpt_500m_800m_lr2e6.log`。
  对比 4e-6（+0.1306）→ wiki drift 降到约 1/4；in-dist 小好（−0.008）。低 lr 方向对，但"val ≤ 起点"仍过不了。
- **② mix_v3_r15 + lr 4e-6（2027-01-01 10:28 本地起，进行中）**：`--corp /root/autodl-tmp/moe500_mix_v3_r15 --lr 4e-6 --guard-at 0.2`；
  r15 = v3 + old_wiki 相对权重 5.5%→15%（实际占比 **13.7%**，capability 73.1% / replay 26.9%；sampler 自测 13.9%）；
  起点 val 3.4086 / val2 2.6902；0.2B 守门 ETA ≈ 本地 12:05。产物：`cpt_800m_v3r15_lr4e6_ckpts/`、`cpt_800m_v3r15_lr4e6_results.json`、
  日志 `/root/_cpt_500m_800m_v3r15_lr4e6.log`。
- 同时：`deepseek-ai/deepseek-llm-7b-chat` 已确认在 ModelScope（2023-11-29 创建），正在 002 下载（`/root/autodl-tmp/models/ds7b_chat_ms_sd`）。
  002 盘：0.75B 快照→冷备 45932、0.5B 快照→新机 13597（21G 空闲，无 GPU）搬完 md5 校验后删源，为最终快照与 chat 模型腾位。

### 5.5 15553 盘清理（2027-01-01 11:46 服务器；用户授权"失败臂 + 低价值"）

- **释放 ~31G**：`/root/autodl-tmp` 12G 空闲 → **43G** 空闲（50G 盘，used 39G→7.9G）。
- 删：
  - 失败臂 ckpt `cpt_800m_lr4e6_ckpts/`、`cpt_800m_lr2e6_ckpts/`（各 2.04G，0.2B guard-fail；结果 JSON + 文档保留）
  - 旧玩具臂 `capability2_ckpts/`（11G：dense = `M500L_S16_CPT50M.pt` 的**逐张量同值副本**（前 6 张量 max diff 0.0，265 keys 全等）→ 删重复；top1/top2 两个 4.8G MoE 上采样玩具臂）
  - 旧 lr 1e-4 玩具 `ckpts/moe500_dense.pt`（1.9G）；旧 mix v1（`moe500_mix`，1.1G）
  - 残缺的 `sft_v20/sft10_2_full_mix_v1.jsonl`（31MB 残留；完整版在 002）
  - **7B base 副本 `models/ds7b_ms_sd/`（13G）**：002 有同份、聊天的 LoRA 适配器仍在 15553 `/root/_ds7b_lora.pt` + 本地 `.cache/cpt_audit/_ds7b_lora.pt`（150,046,837 B）；今后跑陈深-7B 用 002 的 base + 这份 LoRA（或等 002 的 chat-7B 下完做 A/B）
- 保留：`moe500/`（M500L_S16.pt、**M500L_S16_CPT50M.pt** = 当前所有 0.8B 重跑的起点，3.8G）、`moe500_mix_v3`（2.2G，当前 ② 在用）、`moe500_mix_v2`（1.9G，50M dense 臂/诊断用）、`moe500_mix_v3_r15`（符号链接，8K）、
  所有结果 JSON / eval 答案 / 日志、tokenizer65k、wmt23_data、val 文件、LoRA（144MB）。
- 当前 ② run（v3_r15 + lr 4e-6）不受影响：清理时 step ~4,000、37.2k tok/s、GPU 25G/100%。
- 另：002 上本地→002 的 LoRA 传输太慢（~0.05–0.4MB/s，被两笔快照搬运挤占），已清掉不完整 `/root/_ds7b_lora.pt`；LoRA 完整副本在本地 `.cache/cpt_audit/` 和 15553 `/root/_ds7b_lora.pt`，待网络空闲再给 002 补一份。

### 5.6 事故与修复：清理 mix v1 打断 v3 符号链接，② 崩在 step ~4,000（2027-01-01 11:45 服务器）

- 现象：②（mix_v3_r15 + lr 4e-6）跑到 step 4,000 后崩溃：`FileNotFoundError: /root/autodl-tmp/moe500_mix_v3_r15/new_reasoning/clean__part-000.bin`；GPU 空闲、无 ckpt 落盘（首个里程碑才 0.2B）。
- 根因：§5.5 清理删了 `moe500_mix`（v1），而 `moe500_mix_v3` 有 **5 个 shard 是经 v2→v1 的符号链接**：`code_clean/clean__part-000.bin`、
  `new_reasoning/clean__part-000.bin`、`new_english/fineweb_edu-000.bin`、`encyclopedia/zh_edu-000.bin`、`old_wiki/clean__part-000.bin`
  （其余 profile 是实体/其他链接；崩溃在第一次抽到这些 profile 时）。
- 修复：从 002 的 `corpus-knowledge-cpt` 源文件 rsync 回 15553 `moe500_mix_v3`（原路径）：
  `cpt_new/reasoning/clean__part-000.bin` 174,693,408B、`cpt_new/english/fineweb_edu-000.bin` 200,000,908B、
  `cpt_v19/new_encyclopedia/zh_edu-000.bin` 118,762,960B、`corpus-v2-full-v8ianneal-fixed2/new_foreign_code/clean__part-000.bin` 400,395,498B、
  `cpt800m_round2/wiki/clean__part-000.bin` 183,073,950B（合计 ~1.08GB）；v2 的对应链接改指 v3；`find -L ... -type l` 在 v3/r15 下已无坏链。
- 另清 `moe500_mix_v2` 的旧链接（v2 unused，old_wiki 目录不存在那条 ln 失败，无害）。
- ② **12:03:36 服务器（11:03 本地）重新开跑**（同参数、同 seed、从 step 1）；日志 `/root/_cpt_500m_800m_v3r15_lr4e6.log`
  （崩溃日志存 `_cpt_500m_800m_v3r15_lr4e6_crash1.log`）；0.2B 守门 ETA ≈ 本地 **12:35**。
- 教训：删任何 mix 目录前先 `find -L <mix> -type l` 查坏链/反查被引用；`moe500_mix` v1 虽然权重旧、但它是 v3 5 个 shard 的源头，不能算"低价值"——已从 002 源恢复。

### 5.7 ②（mix_v3_r15 + lr 4e-6）0.2B 守门也失败；0.8B 续训小结（2027-01-01 13:32 服务器）

- ② step 24,414：val(wiki) **3.5175**（起点 3.4086，**+0.1089**）/ val2(in-dist) **2.6962**（起点 2.6902，+0.0060）→ `GUARD FAIL -> stop`；
  88.6 min；ckpt `cpt_800m_v3r15_lr4e6_ckpts/moe500_ctp_200M_step24414.pt`（保留）；日志 `/root/_cpt_500m_800m_v3r15_lr4e6.log`。
- 四连对照（都从 50M dense `M500L_S16_CPT50M.pt` 起；原 3e-5 那轮列 0.2B 点）：

| run | lr | mix | val(wiki) | Δ | val2(in-dist) | Δ | 守门 |
|---|---:|---|---:|---:|---:|---:|---|
| 原 0.8B @0.2B | 3e-5 | v3 | 4.1431 | +0.7345 | 2.8194 | +0.1292 | —（当时无守门） |
| ① @0.2B | 4e-6 | v3 | 3.5392 | +0.1306 | 2.6957 | +0.0055 | FAIL |
| ② @0.2B | 2e-6 | v3 | 3.4404 | +0.0318 | 2.6824 | −0.0078 | FAIL |
| ③ @0.2B | 4e-6 | v3_r15（old_wiki 13.7%） | 3.5175 | +0.1089 | 2.6962 | +0.0060 | FAIL |

- 读法：lr 降到 2e-6 把 wiki drift 压到 +0.032（约为 4e-6 的 1/4），但仍过不了"val ≤ 起点"；r15 提高 old_wiki replay 只从 +0.1306 → +0.1089（帮助有限）；
  in-dist（4 个 held-out 切片）一直在 ±0.008 内。→ 在 0.2B 这个点上，0.8B 续训的所有变体都过不了这个守门。
- 下一步探针：对唯一保留的 0.2B ckpt（② r15/lr4e6）跑 610-v1，对比 50M dense **151/610**（旧 3e-5 0.4B ckpt 130）；
  若能力 ≥151 → 说明"只看 wiki val"的守门过严，可改为 in-dist 或 610 口径；若 <151 → 停这条线。
  注：第一次 4e-6 与 2e-6 的 0.2B ckpt 已在 15553 清理中删掉（结果数字已记在本表）；只剩 r15/lr4e6 的 0.2B ckpt。

### 5.8 0.2B 探针（② r15/lr4e6 唯一保留的 ckpt）：610-v1 L0 143；结论——**停 0.8B 续训线**

- 610-v1（15553，334s；judge_v5 L0）：**143/610（23.4%）**；LLM 0/1 **57/610（9.3%）**；分卷 v3 86/285、tool 16/125、supp 41/200。
- 对照（同尺）：**50M dense（起点）151 / strict 131 / LLM 50**；旧 3e-5 0.8B @0.4B：130 / 123 / 41。
  → 0.2B 探针比 50M dense **L0 −8**（但 LLM +7）——指标互相打架，**没有看到能力收益**；wiki 却漂 +0.109。
- 综合：0.8B 续训四次变体（3e-5 / 4e-6 / 2e-6 / 4e-6+r15）在 0.2B 全部守门失败；降 lr 能压 drift（+0.032）但 0.2B 探针没收益；
  replay 加权帮助有限（+0.109 仍 > 0）；in-dist 一直 ±0.008 持平。**决定：停这条 0.8B 线**（方案 ③ 的"停"）。
  500M 线的最佳 CPT 臂保持 **S16 + 50M dense（`M500L_S16_CPT50M.pt`，610 L0 151 / strict 131 / LLM 50）**；
  之后要做 500M 就基于它做 SFT/DPO，不再加 CPT。
- 产物：答卷 `cpt-500m-0p8b-diag-20270101/cpt_800m_v3r15_lr4e6_200M_610v1.jsonl` + LLM 判定 `llm_..._200M_610v1.json`；
  15553 上唯一 0.2B ckpt 在 `cpt_800m_v3r15_lr4e6_ckpts/`；15553 GPU 已空。

