# ops/ —— 运维脚本

这里只放**可复用**的脚本：跑一次就没用的诊断/临时补丁不进库（放到仓库外的 `ops_oneoff/`）。
凭据不进库：远程连接配置放在仓库外（例如 `~/.dsh/gpu.env`），脚本通过 `ssh_run.py --env <名字>` 读取。

## 起臂与预检

| 脚本 | 作用 |
|---|---|
| `_preflight.sh` | **七道闸**：cwd 必须是 repo 根 / 脚本绝对路径 / 目标卡真空（按 GPU UUID 过滤）/ 没有同名任务 / 数据能加载且预算够 / `--init` 血缘与 offset 对得上 / 盘够 / 危险 pgrep 模式自查。**任何 ✗ 都不许起** |
| `_launch_m500.sh` | 起 M500（modern+Muon，seq 2048→4096，三段课程，10B token）。先跑 seq 4096 冒烟量峰值显存，超 74 GB 自动退 3072 |
| `_launch_m500l.sh` | 起第二条腿（legacy+AdamW），与 M500 逐字同配方，只差架构与优化器 |
| `_chain_restart_m500.sh` | 等补语料收工 → 重建课程表 → 核对语料确实变完整 → 归档旧 run → 重启 M500。三道闸任一不过就不重启 |
| `_stop_m500l.sh` | 停第二条腿并核对没有留下半成品权重 |
| `_build_m500_curriculum.py` | 从 `manifest.json` 现读存量，按**目标遍数**反推三段课程权重并复核每路遍数（超上限直接拒绝） |

## 语料

| 脚本 | 作用 |
|---|---|
| `_build_stepdata_profiles.py` | 把盘上现成的指令数据（glaive/hermes/when2call、gsm8k/orca-math/MATH-500）摊平成一 profile 的 raw 分片 |
| `_wave_stepdata.sh` | 零下载波次驱动：摊平 → 追加 `tool` / `mathwp`（带字节对账与 manifest 回读闸） |
| `_aug_tool2.py` | 工具调用**结构化增广**：只替换参数值（结构键不动，并自检函数名集合不变）+ 中英指令外壳 |
| `_run_aug_tool2.sh` / `_redo_tool2.sh` | 增广 → 抽查 → 追加 `tool2` 的驱动 |
| `_launch_wave5.sh` + `_wave_jobs_5.txt` | HF 新 profile 波次（law / ic2_* / math），带幂等闸与 6G 磁盘硬闸；起之前置 `HF_HUB_DISABLE_XET=1` |
| `_corpus_inventory_now.sh` | 语料台账：每路 token / 占比 / 片数 / 磁盘 |
| `_knowledge_probe.py` | 知识密度探针（每百万字命中），用来决定"该补哪几格" |
| `_novel_genre.py` | 小说那一路的题材普查（按 EOS 切段后分类） |

## 评测与报表

| 脚本 | 作用 |
|---|---|
| `_merge_bench200.py` | 合并多家模型的 200 题结果（口径统一后才合并） |
| `_bench_dims.py` | 按维度（know / iq / instr …）汇总严格率 |
| `_progress.sh` / `_status_all.sh` | 训练进度与全局状态（步数、loss、吞吐、ETA、显存、盘、队列） |
| `_disk_report.sh` | 磁盘占用排行（决定先删谁） |
| `_copy_arms_to_d.py` | 把归档盘上的臂复制回主盘并核大小 |
| `_md2pdf.py` | 文档 MD → PDF（带图片内联） |

## SFT 臂（人格线）

| 脚本 | 作用 |
|---|---|
| `_launch_xl_v1617.sh` / `_relaunch_xl_v1617.sh` | 起 / 重起 336M SFT 臂（语料身份闸 + 每句遍数闸） |
| `_queue_after_xl.sh` | SFT 臂之间的串行队列 |
| `_sft_epochs.sh` | 算某条 SFT 臂"每句被看几遍"（>3 遍 = 背书，拒绝起跑） |
| `_check_page_mounts.py` | 网页端挂载的模型清单一致性检查 |

## 约定

1. **起臂前一定过 `_preflight.sh`** —— 本项目两次大损失都是"判据跑在错的信号上"（没进程≠跑完、没 cd≠能跑）。
2. **计数用锚定匹配**：`pgrep -f '^bash /abs/path/script.sh'`，否则会匹配到自己的 `bash -c` 包装。
3. **远程执行只走脚本文件**（`ssh_run.py -f script.sh`），不在命令行里拼带引号的长命令。
4. **每一个"追加语料"的动作都要字节对账**（新增 token × 2 == 文件增长），并对账后才允许删原料。
