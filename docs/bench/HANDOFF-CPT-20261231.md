# CPT v2 / 1B pilot 交接（2026-12-31）

> **最新状态（2026-12-31 21:10 本地 / 15553 服务器 22:10）**：
> - **002 的 1B pilot 已切到 v3 并从 base 整段重启**（18:12:36）：`cpt_v20_1b_pilot_mix_v3` 17 profiles，
>   replay 加到 **23%**（old_wiki 6 + old_core_code 3 + new_zh_clean 6 + new_zh_mnbvc_clean 3 +
>   misc_behavior 3 + misc_cn_edu 1.5 + replay_en_clean 0.5），lr 降到 **1.5e-5**；v2 只跑了 0.07B。
>   21:56 服务器 step 233,890 / 13,137 tok/s；0.25B 快照 ≈ 本地 **23:30**，最终 238,087 ≈ **01-01 14:25**。
> - **500M 玩具三臂已完成**（capability2：S16 起点、能力向配比、50M token/臂、lr 3e-5、noise 0）：
>   in-dist val dense/top1/top2 = 2.6902 / 2.6917 / 2.6846（起 3.3745），wiki = 3.4086 / 3.4256 / 3.4117（起 3.6583）。
>   **4 专家上采样无收益**（top1≈dense；top2 多 45% 激活只赢 0.0056；专家 cos 0.998+、usage 全 0.25）。
> - **610-v1：S16 104/610（17.0%）→ S16+50M CPT dense 151/610（24.8%），+47**（同尺同判分；knowledge +13、
>   domain +8、agent/english/eq/reasoning 各 +6；safety/creative 持平、fmt −1）。
> - **0.8B 续训已在 15553 启动**（服务器 21:58）：从 `M500L_S16_CPT50M.pt` 起，`moe500_mix_v3` 16 profiles
>   （能力向 80% + replay 20%，池 2.68B），lr 3e-5，97,656 步 / 800M token，里程碑 0.2/0.4/0.6/0.8B；
>   ETA 本地 **01-01 ~02:55–03:10**。脚本 `ops/scaling/_cpt_500m_continue.py`。
> - **代价：陈深人格被 50M CPT 洗淡**（sniff：S16 "我叫陈深，白天是 DeepSeek…/老姚是清华姚班…" →
>   CPT50M "我是你的朋友…/老姚是《战狼2》男主角…/陈深是导演…"）。**用户决定：人格留到 SFT 阶段再加回来**
>   （2026-12-31 22:13），0.8B 保持能力向、不加 persona replay、不重启；S16 的人格数据
>   `docs/sft/n336_s16.json`（1,512 条 / 264,935 tok）留作 SFT 阶段人格数据源。
> - **备份完成**：15553 旧数据 28G → 冷备 45932，md5 **1534/1534 通过**；15553 已删旧文件 freed 23.71GB；
>   冷备留 V5 clean / V7d / V11，V15/V16/ckpt_a3_233000 已按要求删。ms 臂（E 盘 armB）用户说放那不管。
> - 详细：`docs/bench/moe500-cpt-20261231.md`（500M 线）＋ 审计文档 §8（v3 配方/重启/备份）。
>
> **以下为 16:45 的状态（历史，保留原文）**：
> - **第二遍审计发现 replay 重复 bug**：v1 mix 里的 old_math/old_en/old_multicode 是 cpt_extra 三个目录的
>   别名（sha256 逐字节相同，14 分片 / 550,239,180 token）；已建 **v2 mix**（`cpt_v20_1b_pilot_mix_v2`，
>   12 profiles）去掉别名、replay 全给 old_wiki + old_core_code（200:80 分摊）；详见审计文档 §7。**不要用 v1。**
> - **1B pilot 已于 16:40:58 在 002 的 1×A800 80GB 上重启运行**（v2 mix，base step 233000，新增 5,087 步，
>   GPU ~70GB/100%）；14 个失败旧实验后重启的日志仍在 `/root/_cpt_v20_pilot.log`（追加）。
> - 500M 玩具 MoE：脚本 `ops/scaling/_moe_upcycle_500m.py` 已写好（3 臂：dense/top1/top2）+ CPU tiny 冒烟通过；
>   等 pilot 结束或另一张卡再跑。500M 权重用 **S16**（`500MS16/M500L_S16.pt` 或 E 盘 S9Lite~S17），
>   **不要用可能已坏的 M500L pretrain base**（用户确认）。
> - 56236 资产：`corpus-md`（原语料 raw md，暂不用）、`k12_out`（154 本教材 md，同源已在 k12 池）、
>   `from-051/_lesson9`（N336 336M/32k 词表 SFT 数据，与 65k 体系不兼容）——评估记录见审计文档 §7.5。
>
> **以下为 15:30 的状态（历史，保留原文）**：
> **以下为 15:30 的状态（历史）**：
> - 会话日志裁剪器已落地并**实际应用**：session 164 MB → ~11 MB（保留最近 20 轮），原日志备份在
>   `~/.dsh/session-backups/session-6945b043-…-20261231-135955/`。2.0.0 曾因漏掉切点前 pending 的
>   inbox splice 导致 GUI 打不开，已由 v2.0.1 修复并从备份恢复；`3ac8d06` 已提交/push。
>   已拆为独立仓库 + DSH Host 插件：`https://github.com/Apple-TWININGS/dsh-session-trim`（本地 `C:\my_projects\dsh-session-trim`；插件提供 `/trim-session`、`/trim-sessions`）。
> - **CPT v2 数据审计完成**：71 个分片全量 EOS 完整性通过；10-gram 污染命中的是通用短语（详见
>   `docs/bench/cpt-v2-data-audit-20261231.md`）；16-gram 复核结果见该文档。
> - **1B pilot mix 已构建**：`/root/autodl-tmp/corpus-knowledge-cpt/cpt_v20_1b_pilot_mix/`
>   （15 profiles、71 软链分片、池 4.97B token、sample_weight 996,650,385）。
> - **launcher + watcher + 训练器 final-save 补丁已就绪**：有卡后 002 上执行
>   `bash /root/_launch_cpt_v20_pilot.sh`；0 卡会打印 `NEED_GPU` 退出 3（已验证）。
> - **002 仍 0 GPU**，所以 pilot **尚未开跑**；没有任何删除。
> - 详细审计/配方/runbook/gate 全部在 `docs/bench/cpt-v2-data-audit-20261231.md`。
>
> 用途：会话日志过大（520 MB / 17.9 万事件）导致 DSH host 启动时 JS heap OOM；
> 换新 session 后从这里继续。旧 session 完整日志保留在备份目录（`~/.dsh/session-backups/…-20261231-135955/`，164 MB），未删除。

## 约束（用户明确要求）
- **不删除任何文件/ckpt/数据**；只新增。base 冻结只读，不跑 cleanup。
- 用户已批：**先跑 1B pilot**；但 002 当前**无 GPU**（无卡模式），先做 CPU 审计 + 1B mix 构建 + runbook，有卡再开跑。
- 主指标：610-v3en；GSM100 保留；不再讨论 CMMLU/IFEval 低分项。

## 002 状态（2026-12-31 12:12 CST）
- SSH：`connect.nma1.seetacloud.com:20639`，root，key `D:/from-laptop/.ssh/a800`；实例 `304c4b8481-b1c13239`。
- `/root/repo`，`/root/autodl-tmp`；Python `/root/miniconda3/bin/python`；CPU 112 核，RAM 1 TB。
- `nvidia-smi`：**No devices were found**；`/root/autodl-tmp` 130G 空闲（401G/530G used）。
- 数据根：`/root/autodl-tmp/corpus-knowledge-cpt/`。

## CPT v2 设计（capability-balanced 3B 主配方；1B pilot 同比例）
起点：raw 233k base `/root/autodl-tmp/ckpt_a3/latest.pt`（45.81B，只读，记 md5）。

| 桶 | 来源 | 3B tokens | 3B 占比 | 1B pilot tokens |
|---|---|---:|---:|---:|
| 推理/数学 | cpt_new/reasoning 698.8M + cpt_extra/math 240M | 0.94B | 31% | 0.31B |
| 英文 | cpt_new/english 467.8M + cpt_extra/general en 160M | 0.63B | 21% | 0.21B |
| 中文百科/知识 | cpt_new/encyclopedia 497.4M + subject 116.3M + edu 56.1M + k12 12.3M | 0.68B | 23% | 0.23B |
| 代码 | cpt_extra 多语言 150M + cpt800m_clean code 250M | 0.40B | 13% | 0.13B |
| 旧 replay | old_wiki 200M + old_core_code 80M + old_math 30M + old_en 20M + old_multicode 11M | 0.34B | 11% | 0.11B |
| **合计** | | **2.99B** | 100% | **1.0B** |

- 不用：CWT 249.9M（PII）、old_mnbvc（软广残留）、cpt_extra 被剔除脏源。
- 训练：`ops/train/_train_1b_v2_smoke.py` + `config-1_5b.yaml`；全局 batch 196,608 tok/step；
  lr 2e-5，re-warm 5e-6→2e-5（200 步），最后 10% 线性降到 1e-6；
  `RELWARM=1 WARM_FLOOR=0.25`；1B = 5,086 步（3B = 15,259 步）。
- 输出新目录（如 `/root/autodl-tmp/ckpt_cpt_v2/`），**所有 ckpt 保留**；save-every 3000（约 5 个 × 17GB）。

## 验收（同 SFT 对照）
- Baseline 现成：SFT-10.2 = **334/610**（GSM100 11/100）；SFT-Soup = **354/610**（GSM100 22/100）。
- Treatment 1：CPT base → 同配方 SFT-10.2（307,680 行/6,000 步/lr 1e-6/batch 2×2048）→ 610-v3en + GSM100。
- Gate：610 ≥ 340，或分维明确涨（reasoning ≥35、English ≥34、code ≥4）且 knowledge ≥81、safety 不塌；否则 no-go，base 不动。
- Treatment 2（gate 过才做）：在 CPT base 上重训 SFT-Soup 5 组件（V31 knowledge、V31 fmt、V32 agent+code、V33-DPO2、V28 English）→ 新 soup vs 354，目标 ≥360。

## 审计已确认
- `cpt_new` 3.6G：reasoning 8 shards / 698,829,161 tok；english 5 shards / 467,762,870；encyclopedia 958M / 497,418,486；cwt 477M / 249.9M（不用）。
- `cpt_extra` 1.1G：math 8 shards / 240M（reasoning_bins 124.5M + new_foreign_math 115.5M）；
  general：en = replay_en 100M + new_foreign_en 60M；code = go 30M + rust 30M + java 40M + cpp 50M（合计 150M）。
- `cpt800m_clean`（symlink 目录，12K）：wiki 8 shards、subject 2、edu 1、k12 1、code 4、mnbvc 22；
  unique 3.226B，sample weight 800M；wiki 1,396M、subject 116.3M、edu 56.1M、k12 12.3M、code 704.6M、mnbvc 940.4M。
- `cpt_v19_mix`（V19 2.5B）：profiles new_reasoning 698,829,161 / new_english 467,762,870 / new_encyclopedia 497,418,486 /
  old_wiki 694,989,483 / old_core_code 80,000,000 / old_math 30,000,000 / old_en 20,000,000 / old_multicode 11,000,000；
  可照 `/root/_build_v19_mix.py` 的 `add(name, srcs, weight, note)` 模式新建 `cpt_v20_1b_pilot_mix/`。
- 已有 QA：`cpt_v19_mix/_qa1_eos.json`、`_qa20_v19*.json*`；`cpt_new/*/_*_stats.json`、`_qa20`；`cpt_extra/*/_*stats.json`、`_sample10.json`、`_validation.json`。

## 待办（按优先级）
1. 完成审计：全量校验 shard 数/bytes==2×tokens/尾 EOS/EOS 密度/无相邻 EOS/软链目标；读 `_qa1_eos.json`、`_qa20_v19_summary.json` 等；检查污染与 PII 残留。
2. 写 1B mix builder（CPU，新目录 `cpt_v20_1b_pilot_mix/`）：按 0.31/0.21/0.23/0.13/0.11 比例、权重 sum=1e9、manifest + `_qa1_eos.json`；QA 抽检 20 篇/桶（模板/乱码/PII/语言）；源池不动。
3. 写 runbook/队列（`-tokens 1e9`、lr 2e-5、warmup 200、`--stages 0.0,0.9`、RELWARM=1/WARM_FLOOR=0.25；1 卡 torchrun nproc 1、micro 3/seq 4096/accum 16 保持 196,608；save-every 3000；输出 `ckpt_cpt_v2/`），带 gate。
4. 期间轮询 `nvidia-smi`/AutoDL；有卡就 nohup 开跑；无卡则交审计报告与就绪状态。
5. 写 `docs/bench/cpt-v2-data-audit-20261231.md`（池清单/审计/1B mix 表/QA/风险/就绪状态/GPU 状态）。

## DSH session 事故（本次）
- 崩溃日志：`C:\Users\夜神月GSK\AppData\Roaming\@deepseek-ai\dsh-desktop\logs\crash-2026-12-31T01-23-10-149Z-host.log`
  → `FATAL ERROR: MarkCompactCollector: young object promotion failed Allocation failed - JavaScript heap out of memory`（约 4 GB 堆）。
- 巨型 session：`~/.dsh/sessions/--C-my_projects-Training-a-transformer-from-scratch--/session-6945b043-c522-4988-b9b2-d78ff8c93ce6/session.v4.jsonl.zstd`
  163.06 MB（压缩）/ 519.9 MB（解压）/ 179,442 行；`assistant/message` 22,252 条共 361.4 MB（含 reasoning）。
- DSH `dsh-compaction-basic` / `/compact` 只压缩模型上下文（隐藏被替换事件，不删磁盘记录）；每个打开的 session 会整份载入内存。
- 处理：**新开 session**（旧 session 文件保留）；`docs/bench/HANDOFF-CPT-20261231.md`（本文件）作为续接入口。
  `/compact` 命令仍可用于降低模型上下文，但不减小磁盘日志。
- **日志裁剪器已完成并验证**：已独立为仓库 `C:\my_projects\dsh-session-trim`（https://github.com/Apple-TWININGS/dsh-session-trim ，DSH 插件 `/trim-sessions` `/trim-session` + CLI）
  - `trim_session.mjs`（`--turns N`，默认 20，可 15–30；默认 dry-run；`--out` 出副本；`--apply` 备份后原地替换）、
    `validate_trimmed.mjs`（DSH 原生 `validateSessionLog` + `JsonlSessionPersistence.open` 实际加载校验）、
    `run.cmd`、`apply-this-session.cmd`、`README.md`。
  - 实测（实时会话快照）：15 轮 → 5.10 MB（3.1%）；20 轮 → 10.5 MB（6.4%）；30 轮 → 13.18 MB（8.0%）；
    均通过 `VALID … persistence=OK`。裁剪后在临时 DSH_HOME 的会话副本上完整跑通 `--apply --force`
    （备份 164 MB、sha256 校验、替换、projcache 重置）。
  - 结构：合成 turn 1（system prompt + 切点 surface 上最新的 compaction checkpoint，包在 turn/step 里以通过 v4 生命周期校验）
    + 最近 N 轮原始事件（turn 重编号为 2..N+1，step 不变，seq/引用全部重映射；窗口内 compaction checkpoint 丢弃）。
  - 正式应用需**先完全退出 DSH**，再双击 `apply-this-session.cmd` 或运行
    `.\run.cmd --session session-6945b043-c522-4988-b9b2-d78ff8c93ce6 --turns 20 --apply`。
    备份目录：`%USERPROFILE%\.dsh\session-backups\<session-id>-<时间戳>\`；原日志不删除。
  - 注意：切点前不属于最近 N 轮、又在 checkpoint 之后的少量 surface 节点（20 轮模式为 159 个，属于 turn 2414 尾部）
    不会带入新日志（只在备份里）。最近 N 轮本身是完整原始事件；模型上下文会变大，后续由 DSH 自动 compaction 再折叠。
