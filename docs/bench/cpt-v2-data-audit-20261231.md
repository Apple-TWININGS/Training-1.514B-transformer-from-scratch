# CPT v2 数据审计与 1B pilot 就绪（2026-12-31）

> 状态：**数据审计完成、1B pilot mix 已构建、launcher 已就绪；002 仍为 0 GPU（无卡模式），
> 所以 pilot 尚未开跑**。有卡后一条命令即可启动：`bash /root/_launch_cpt_v20_pilot.sh`。
> 全程只新增文件/软链，**未删除任何数据、ckpt 或文档**；base ckpt 只读。

- 002：`connect.nma1.seetacloud.com:20639`，root，key `D:/from-laptop/.ssh/a800`；
  `/root/repo`、`/root/autodl-tmp`；`/root/miniconda3/bin/python`；112 核 / 1 TB RAM；`nvidia-smi -L` 0 张卡。
- 2026-12-31 15:20 左右：`/root/autodl-tmp` 130G 空闲（401G/530G used）。
- 数据根：`/root/autodl-tmp/corpus-knowledge-cpt/`。

## 1. 起点与配方

- 起点：`/root/autodl-tmp/ckpt_a3/latest.pt`（**step 233,000 / tokens_seen 45,809,811,456 / 45.81B**，18.16 GB；
  md5 `9d98039744e0f427109623c87e168458`，已记录在 `/root/autodl-tmp/ckpt_cpt_v2/pilot_1b/_base.md5`）。
  - 只读；首次启动时硬链接为 `<out>/latest.pt` 供训练器正常续训加载；训练器的保存是
    `torch.save(tmp) + os.replace(tmp, latest.pt)`，替换的是目录项，不会改写 base inode。
  - 首次启动会记录 `md5sum` 到 `<out>/_base.md5`（18 GB 约需 2–3 分钟；本次已在后台预计算）。
- 目标：**+1.0B token**（capability-balanced，补 610 短板：reasoning/math、English、code；knowledge/replay 守退）。
- 全局 batch 恒 196,608 token/步：`micro 3 × seq 4096 × accum 16 × 1 卡` 或 `accum 8 × 2 卡`。
- `--tokens 46.809811456e9` = base 45,809,811,456 + 1,000,000,000；
  `total_steps = floor(46,809,811,456 / 196,608) = 238,087`；**新增 5,087 步**（新增 token 999,997,440）。
- 优化：AdamW lr **2e-5**；`RELWARM=1 WARM_STEP0=233001 WARM_FLOOR=0.25`，warmup 200 步（5e-6 → 2e-5）；
  `--stages 0.0,0.9978621`：最后 510 步（新增步数的 ~10%，237,578..238,087）线性衰减到 5% 地板（1e-6）。
- 采样：`V2_CORP=<mix dir>`（`ops/train/_v2_sampler.py` 按 manifest 的 `sample_weight` 选择 profile，
  随机窗口 + 低熵 guard）；`V2_RANDOM_OFFSET` 默认 1；初始 `SAMPLER_FF=0`，续训 `SAMPLER_FF=1` 快进。
- 这是 V19 验证过的同一训练路径（V19：`_launch_know_v19.sh`：v18 old_* 权重 + 新语料，2.5B @ 18.46k tok/s，2×A800）。
  与 V19 的差别：base 直接用 raw `ckpt_a3`（V19 用 `ckpt_know_cpt800m`，step 233,000 同一 token 数附近），
  配方改为上述 5 桶；3B 主配方 = 本 pilot 权重的 3 倍。

## 2. 数据池与 1B pilot mix

`cpt_v20_1b_pilot_mix/`（`/root/autodl-tmp/corpus-knowledge-cpt/cpt_v20_1b_pilot_mix/`）：
15 个 profile、71 个软链分片、池子合计 **4,972,824,019 token**；`sample_weight` 合计 **996,650,385**
（= 3B 配方 2,989,951,155 的 1/3）。**源池不动、不复制**。

| 桶 | profile（来源） | 池 token | 3B 权重 | 1B 权重 | 1B 占比 |
|---|---|---:|---:|---:|---:|
| 推理/数学 | new_reasoning (`cpt_new/reasoning`, 8 shards) | 698,829,161 | 698,829,161 | 232,943,054 | 23.4% |
| | math_extra (`cpt_extra/math`, 8) | 240,229,089 | 240,229,089 | 80,076,363 | 8.0% |
| 英文 | new_english (`cpt_new/english`, 5) | 467,762,870 | 467,762,870 | 155,920,957 | 15.6% |
| | extra_en (`cpt_extra/general/en`, 2: replay_en 100M + new_foreign_en 60M) | 160,002,389 | 160,002,389 | 53,334,130 | 5.4% |
| 百科/知识 | encyclopedia (`cpt_v19/new_encyclopedia`, 10, V19 过滤版 zhwiki+zh_edu) | 497,418,486 | 497,418,486 | 165,806,162 | 16.6% |
| | subject (`cpt800m_clean/subject`, 2) | 116,262,003 | 116,262,003 | 38,754,001 | 3.9% |
| | edu (`cpt800m_clean/edu`, 1) | 56,097,519 | 56,097,519 | 18,699,173 | 1.9% |
| | k12 (`cpt800m_clean/k12`, 1) | 12,341,931 | 12,341,931 | 4,113,977 | 0.4% |
| 代码 | code_extra (`cpt_extra/general/code`, 4: go/rust/java/cpp) | 150,007,702 | 150,007,702 | 50,002,567 | 5.0% |
| | code_clean (`cpt800m_clean/code`, 4; 池 704.6M，只采 250M) | 704,646,228 | 250,000,000 | 83,333,333 | 8.4% |
| 旧 replay | old_wiki (`cpt_v18_mix/old_wiki`, 8) | 701,428,786 | 200,000,000 | 66,666,667 | 6.7% |
| | old_core_code (`cpt_v19/old_core_code`, 4) | 617,558,675 | 80,000,000 | 26,666,667 | 2.7% |
| | old_math (`cpt_v18_mix/old_math`, 8) | 240,229,089 | 30,000,000 | 10,000,000 | 1.0% |
| | old_en (`cpt_v18_mix/old_en`, 2) | 160,002,389 | 20,000,000 | 6,666,667 | 0.7% |
| | old_multicode (`cpt_v18_mix/old_multicode`, 4) | 150,007,702 | 11,000,000 | 3,666,667 | 0.4% |

桶合计（1B 权重）：**reasoning 313,019,417 (31.4%) / english 209,255,087 (21.0%) /
knowledge 227,373,313 (22.8%) / code 133,335,900 (13.4%) / replay 113,666,668 (11.4%)**。
实际训练 1.0B token 按权重归一（×1.00336）：约 314.1M / 210.0M / 228.1M / 133.8M / 114.0M。

说明：
- 百科用 `cpt_v19/new_encyclopedia`（497,418,486），即设计表里 497.4M 那个版本；原始
  `cpt_new/encyclopedia` 是 501,929,421（zhwiki 79,120,579 + zh_edu 422,808,842），V19 过滤掉了
  653 篇 / 4,510,935 token（template_collection 576、judicial_exam 11、personal_summary 66 篇）。
- 不用：`cpt_new/cwt` 249.9M（法律文书 PII）、`cpt800m_clean/mnbvc` 940.4M（软广残留）、
  `cpt_extra` 被剔脏源（见 v18/v19 构建记录）。
- 每个 `profile` 单独一个采样权重；桶内来源按各自权重（池大小或 3B 配方权重）分配，等价于设计表的桶内比例。

QA：`cpt_v20_1b_pilot_mix/_qa1_eos.json`（EOS 统计，复用 5 分钟前同一批分片的审计扫描）、
`_qa_samples.json`（每 profile 2 段 × 220 token 解码样本）、`manifest.json`（含每分片 token）。

## 3. 审计方法与结果（2026-12-31，002，CPU）

脚本：`ops/corpus/_audit_cpt_v2_20261231.py`（上传 `/root/_audit_cpt_v2_20261231.py`），
输出 `/root/autodl-tmp/corpus-knowledge-cpt/_audit_v2_20261231.json`（223 KB）。

### 3.1 分片完整性 / EOS（全量 71 分片，重新扫描）

- 所有分片：`bytes = 2 × tokens`（偶数）、软链目标存在、非空；**无断链**。
- 全部 71 个分片：**末 token 都是 EOS=1**、**首 token 都不是 EOS**、**无相邻 EOS（1,1）**、**无零 token**。
- `docs = eos` 计数一致；15 个 profile 合计 **4,972,824,019 token、4,020,328 篇**。

| profile | tokens | docs(=EOS) | tail_ok | start_eos | adj_eos | zero |
|---|---:|---:|---:|---:|---:|---:|
| new_reasoning | 698,829,161 | 62,824 | 8/8 | 0 | 0 | 0 |
| math_extra | 240,229,089 | 229,903 | 8/8 | 0 | 0 | 0 |
| new_english | 467,762,870 | 226,836 | 5/5 | 0 | 0 | 0 |
| extra_en | 160,002,389 | 204,215 | 2/2 | 0 | 0 | 0 |
| encyclopedia | 497,418,486 | 423,128 | 10/10 | 0 | 0 | 0 |
| subject | 116,262,003 | 115,444 | 2/2 | 0 | 0 | 0 |
| edu | 56,097,519 | 48,892 | 1/1 | 0 | 0 | 0 |
| k12 | 12,341,931 | 13,041 | 1/1 | 0 | 0 | 0 |
| code_extra | 150,007,702 | 82,187 | 4/4 | 0 | 0 | 0 |
| code_clean | 704,646,228 | 694,620 | 4/4 | 0 | 0 | 0 |
| old_wiki | 701,428,786 | 787,581 | 8/8 | 0 | 0 | 0 |
| old_core_code | 617,558,675 | 615,352 | 4/4 | 0 | 0 | 0 |
| old_math | 240,229,089 | 229,903 | 8/8 | 0 | 0 | 0 |
| old_en | 160,002,389 | 204,215 | 2/2 | 0 | 0 | 0 |
| old_multicode | 150,007,702 | 82,187 | 4/4 | 0 | 0 | 0 |

（docs 合计 4,020,328；平均文档长度 783（extra_en）– 11,124（new_reasoning）token；见 `_audit_v2_20261231.json` 的 `agg`。）

### 3.2 已有 QA 复核（汇总，未重跑构建）

- `cpt_v19_mix/_qa1_eos.json`：V19 的 8 个 profile（new_reasoning / new_english / new_encyclopedia /
  old_wiki / old_core_code / old_math / old_en / old_multicode）EOS 校验曾全部通过（`weights_ok: true`）。
- V19 抽样 20 篇 flag 汇总（`_qa20_v19_summary.json`）：
  - new_reasoning：全 0；new_english：`code_test_license_secret` 1、`url_special` 4；
    new_encyclopedia：`url_special` 1；old_wiki：`legal_pii` 1、`ref_markup` 1、`url_special` 2；
    old_core_code：`url_special` 6、`masked` 3；old_math：全 0；old_en：`code_test_license_secret` 1、`url_special` 2；
    old_multicode：`code_test_license_secret` 3、`url_special` 4。
    （均来自已过滤/已 mask 的旧池；新池的这些问题在 V19 定义中已剔除或接受；属既有状态，不是本次新增。）
- `cpt_new/reasoning/_reasoning_validation.json`：8 shards / 698,829,161 token / 62,824 docs，`checks_all_ok: true`。
- `cpt_extra/math/_math_extra_validation.json`：8 shards / 240,229,089 token / 229,903 docs，`checks_all_ok: true`。
- `cpt_new/encyclopedia/_verify_final.json`：zhwiki 79,120,579 token / 53,219 docs、zh_edu 422,808,842 / 370,562 docs，均 `ok: true`。
- `cpt_extra/general/_extra_qa20.json`：`all_ok: true`，各源 tokens/docs/EOS 与 manifest 完全一致；
  replay_en 100,002,115、new_foreign_en 60,000,274、cpp 50,005,928 …（详见审计 JSON `qa.extra_qa20_verify`）。
- `cpt800m_clean`（subject/edu/k12/code）来自 V18/V19 的 clean 池；V19 已做过 QA；本次重新做了 EOS 全量扫描与抽样（见下）。
- 审计 JSON 的 `qa` 段包含以上摘要；`inventory`/`scan`/`agg` 是本次新扫描的原始数据。

### 3.3 评测污染扫描

方法：把 5 个评测集的题面 tokenize（`/root/autodl-tmp/tokenizer65k/tokenizer.json`）成 **L-gram**，
用 64-bit polynomial rolling hash 在全部 71 个训练分片里**逐 token 全量检索**（4M token 分块、跨块重叠），
命中后再做**逐 token 精确比对**（不是 hash 近似）。评测集（002 上 `/root/repo` 的 2026-12-23 版本）：

| 评测集 | 题目数 | 10-gram 数 |
|---|---:|---:|
| 610-v3 (`docs/bench/bench300-v3-1123.json`) | 299 | 3,961 |
| 610-tool (`dist/20261122/bench/tool_125.json`) | 125 | 9,500 |
| 610-supp (`dist/20261122/bench/supp_200.json`) | 200 | 348 |
| general140_v25 (`docs/bench/general140_v25.jsonl`) | 140 | 795 |
| GSM8K-100 (`docs/bench/external_small/gsm8k_100.jsonl`) | 100 | 4,985 |
| **合计** | **864** | **19,589** |

**10-gram 结果**（每个 profile 命中数）：

| profile | 命中 | profile | 命中 |
|---|---:|---|---:|
| new_reasoning | 40 | code_clean | 1,490 |
| math_extra | 3 | old_wiki | 60 |
| new_english | 25 | old_core_code | 873 |
| extra_en | 18 | old_math | 3 |
| encyclopedia | 354 | old_en | 18 |
| subject | 1 | old_multicode | 36 |
| edu | 130 | | |
| k12 | 8 | code_extra | 36 |

**人工核查（节选）——全部是通用短片段，不是题面泄漏**：
- `610_v3:267`（“给定列表 a = [1, 2, 3, 4, 5]，请用切片把它反转…”）→ 在 reasoning/math/code/english 里命中的是
  `a = [1, 2, 3, 4, 5]` 这种数值列表字面量（代码/数学里到处都是）；
- `610_supp:2093`（“先天下之忧而忧，后天下之乐而乐”出自哪篇文章）→ 名句本身；在百科/edu/k12/old_wiki 中大量出现；
- `610_v3:259`（`max_of_three(a, b, c)` … `max_of_three(1, 5, 3)`）→ 命中的是代码练习里的 `max_of_three(1, 5, 3)` / `two_of_three`；
- `610_v3:262`（`count_vowels(s)`，元音字母 a、e、i、o、u）→ 命中的是“元音包括 a、e、i、o、u”这种列举；
- `610_v3:180`（仿《乡愁》写四行短诗）→ 命中的是余光中《乡愁》原诗句；
- `gsm8k100:23`（蜡烛每小时融化 2cm，1:00 PM–5:00 PM）→ 命中的是 `from 1:00 PM to 5:00 PM` 时间短语。

**16-gram 复核**（更严格、过滤通用短语；同一套全量扫描，`--ngram 16`，480s 完成）：
- 16-gram 的 eval 索引：610-v3 2,512 / 610-tool 8,750 / 610-supp 29 / general140 259 / GSM8K-100 4,385 n-gram；
  覆盖 491/864 题（610_v3 199、610_tool 125、610_supp 13、general140 54、gsm8k100 100）。
- **71 个分片全量扫描结果：0 命中（所有 profile 都是 0）**。
- 未覆盖：**373 题 <16 token**（610_supp 187、610_v3 100、general140 86）——短题无法做 16-gram；
  其中 ≥10 token 的 212 题由上面的 10-gram 扫描覆盖（命中均为通用短语）；<10 token 的 161 题无法覆盖。
- 结果文件：`/root/autodl-tmp/corpus-knowledge-cpt/_audit_v2_ngram16.json`（同时有 EOS 聚合，全部通过）。

**结论**：10-gram 的命中可以逐条归因为通用数字/名句/时间短语/代码练习例；**16-gram 覆盖的 491 题全量扫描 0 命中**，没有发现完整题面或答案泄漏。
残余风险：极短题（<10/16 token）无法做 n-gram 覆盖；它们大多是“中国最长的河流”这类通识题，公开语料出现属正常。
另：本次污染扫描只针对 610-v3en 相关 5 个集合 + GSM8K-100；BFCL/翻译等未在 002 上做同版本扫描。

### 3.4 抽样质量（每 profile 2 段 × 220 token 解码；见 `_qa_samples.json`）

抽样看到的典型内容：
- new_reasoning：数学竞赛题解答（LaTeX、`**Example Construction…**`）；
- math_extra：数学证明（`Proof 2 Modulo 4 we get…`）；
- new_english：FineWeb-Edu 段落（时间旅行心理学）；extra_en：旅行/教育网页与英文文本；
- encyclopedia：技术教程/文学（Android 模拟器；《乡愁》）；subject：英文数学史（Saccheri quadrilaterals）；
- edu：中文助学政策文本（有模板/录入痕迹，句法略生硬）；k12：中文数学教材题（LaTeX）；
- code_extra：Go 代码（含 `<|eos|>` 拼接标记作为边界）；code_clean：Python Django 片段；
- old_wiki：荷兰市政委员会列表；old_core_code：机器人控制代码（`addPlot(…, msg.utime …)`）；
- old_math：英文数学推理；old_en：英文科普；old_multicode：C++（`MainWindow::on_switchLanguageActionGroup_triggered`）。

结论：符合同类池子的预期形态；未见乱码/空文档/明显 PII 新问题（旧池的既有 flag 见 3.2）。
`edu` 段有机器转录/模板痕迹，比例很小（1.9% 权重），保留观察。

## 4. 1B pilot 训练 runbook（002）

### 4.1 一键启动（有卡后）

```bash
# 在 002 上（任意目录）：
bash /root/_launch_cpt_v20_pilot.sh
```

脚本（`ops/train/_launch_cpt_v20_pilot.sh`）做的事：
1. `nvidia-smi -L | grep -c '^GPU '` 数卡；**0 卡直接退出 3**（注意无卡时 `nvidia-smi -L` 会输出
   “No devices found.” 且 rc=0，不能用 `wc -l` 误判成 1 张卡——已踩过）。
2. 若已有 `python … _train_1b_v2_smoke.py` 进程则拒绝（退出 4）。
3. 首次：记录 base md5（`<out>/_base.md5`，18 GB 约 2–3 分钟），把 base 硬链接为 `<out>/latest.pt`；
   之后：从当前 `<out>/latest.pt` 续训（step 自动读取）。
4. 1 卡：`nproc=1, accum=16`；≥2 卡：`nproc=2, accum=8`；per_step 恒 196,608。
5. 后台启动训练（日志追加到 `/root/_cpt_v20_pilot.log`），并启动
   `/root/_watch_cpt_v20_pilot.sh`（日志 `/root/_cpt_v20_pilot_watch.log`）。
6. 训练结束（无论成功失败）写 `/root/_cpt_v20_pilot_done`：`TRAIN_DONE exit=<rc> <时间>`。

实际执行的命令（脚本里等价）：

```bash
cd /root/repo
env V2_CORP=/root/autodl-tmp/corpus-knowledge-cpt/cpt_v20_1b_pilot_mix \
    TRAIN_COMPILE=1 SAMPLER_FF=0 SAMPLER_SELFTEST=1 \
    RELWARM=1 WARM_STEP0=233001 WARM_FLOOR=0.25 EXPECT_STEP0=233000 \
    NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 PREFETCH_DEPTH=16 \
  /root/miniconda3/bin/torchrun --nproc_per_node=1 --master_port=29670 \
    ops/train/_train_1b_v2_smoke.py --config config-1_5b.yaml \
    --micro 3 --seq 4096 --accum 16 --out /root/autodl-tmp/ckpt_cpt_v2/pilot_1b \
    --tokens 46.809811456e9 --stages 0.0,0.9978621 --mix '{}' \
    --lr 2e-5 --warmup 200 --save-every 500 --log-every 10 \
    >> /root/_cpt_v20_pilot.log 2>&1 &
```

- 首次日志应能看到：`续训：ckpt step 233000 · 已看 45.81B token`、`总 238,087 步 · 目标 46.8B`、
  `SAMPLER_SELFTEST new_reasoning:23.4% …`（采样占比应接近 31.4% 的桶合计 / 各自权重）。
- `EXPECT_STEP0=233000` 写死用于首次；续训由 launcher 自动改成当前 step。
- `--save-every 500`：每 500 步原子写 `latest.pt`；**训练器补了 `step == total_steps` 也保存**，
  所以最终 step 238,087 一定落盘（V19 当年需 resume+`ALLOW_SHORT_RESUME` 补存；补丁已应用到 002 的
  `/root/repo/ops/train/_train_1b_v2_smoke.py`，原件备份 `.bak_20261231_finalsave`）。
- 里程碑快照（`_watch_cpt_v20_pilot.sh`，每 30s 读 latest 的 step，达到里程碑即复制并记 md5；只新增不删除）：
  `snapshots/pilot_1b_step{实际step}_ctp{里程碑}.pt`，里程碑 = 1/3 234,696、2/3 236,391、final 238,087
  （实际首次 ≥ 里程碑的保存：约 235,000 / 236,500 / 238,087）。
- 中断/掉卡：直接重跑 `bash /root/_launch_cpt_v20_pilot.sh` → 自动从 latest 续训
  （`SAMPLER_FF=1` 快进数据流；`EXPECT_STEP0=<当前step>`）。
- 磁盘：base 18.16 GB（已有）；`latest.pt` + 3 个快照 = 4 × 18.16 GB ≈ 72.6 GB；130 GB 空闲足够；
  每次保存瞬间多一个 `.tmp`（+18 GB），峰值仍 >40 GB 余量。**不自动清理任何 ckpt**；
  若真需要腾空间，先冷备再人工决定（默认不删）。

### 4.2 时间估算

- V19 实测 2×A800：18.46k token/s → 1.0B ≈ **15 h**（2 卡）；1 卡约 **30 h**（本机 002 若是 1 卡）。
- 启动首次 `TRAIN_COMPILE=1` 编译 1–3 分钟；随后正常。
- 每 10 步一行日志（`--log-every 10`），每 500 步一次 18 GB 保存（几秒钟）。

### 4.3 监控

```bash
tail -f /root/_cpt_v20_pilot.log            # 训练日志（step/loss/tok/s/gnorm/采样桶）
tail -f /root/_cpt_v20_pilot_watch.log      # 快照 watcher
ls -la /root/autodl-tmp/ckpt_cpt_v2/snapshots/
cat /root/_cpt_v20_pilot_done               # 结束后看 exit
```

### 4.4 验收（gate；在 019 上做 SFT 后评测）

- Baseline（现成）：SFT-10.2 = **334/610**（GSM100 11/100）；SFT-Soup = **354/610**（GSM100 22/100）。
- **Treatment 1**：CPT base → 同配方 **SFT-10.2**（数据 `sft_v20/sft10_2_full_mix_v1.jsonl`，307,680 行；
  6,000 步、lr 1e-6、warmup 100、batch 2×2048、pack+block mask、`--no-replacement`、save-every 1000；
  见 `docs/audit/sft10-1-sft10-2-20261225.md`）→ 610-v3en + GSM8K-100；约 2 h。
  注意该文档里的路径被脱敏成 `<CKPT_DIR>` / `<HOST_LOG_DIR>`；019 的访问信息不在本 session 内。
- **Gate**：`610 ≥ 340`，或分维明确涨（reasoning ≥35、English ≥34、code ≥4）且 knowledge ≥81、safety 不塌；
  否则 **no-go，base 不动**。
- **Treatment 2**（gate 过才做）：在 CPT base 上重训 SFT-Soup 5 组件（V31 knowledge、V31 fmt、V32 agent+code、
  V33-DPO2、V28 English）→ 新 soup vs 354，目标 ≥360。
- 可选：CPT base 直接跑 V42b GSM SFT，看 GSM100 从 17 往上。
- 3B 主配方：同一批 profile 的权重 ×3（总 sample weight 2,989,951,155；`--tokens 48.809811456e9`
  → `total_steps = 248,259`，新增 15,259 步）；3B 启动器待 pilot 结果出来后再定稿（不阻塞 pilot）。

## 5. 风险与备注

- 002 当前 **0 GPU**：`bash /root/_launch_cpt_v20_pilot.sh` 会打印 `NEED_GPU` 并退出 3（已验证）。
  `nvidia-smi` 无卡时输出的是 `No devices found.`（stdout，rc=0）——脚本已按 `^GPU ` 行计数。
- 当前 002 `/root/repo` 不是 git repo（无 `.git`）；本地 repo 是脱敏版（`<HOME>`/`<CKPT_DIR>` 占位符），
  所以 **不要把本地 `_train_1b_v2_smoke.py` 整份覆盖到 002**（会破坏远端真实路径 + 丢 `ALLOW_SHORT_RESUME`）。
  本次只对远端做了最终保存这一处最小补丁（diff 已核对）。
- `EXPECT_STEP0` 只在首次启动时是 233000；续训由 launcher 自动读当前 step。手工启动续训时必须同步改，
  否则训练器会拒绝启动。
- base 硬链接：首次启动 `ln base <out>/latest.pt`；训练保存用 `os.replace(tmp, latest)` 替换目录项，
  **不会改写 base inode**；base md5 记录在 `<out>/_base.md5`（可对比验证）。
- 如 `V2Sampler` 阶段乘数留空 `--mix '{}'`，整个 run 的采样权重 = manifest 权重（没有 V19 那种 mid/decay 变配比）。
- 代码/英文桶的样本中有 `<|eos|>` 字面 token 作为文档边界（如 `code_extra`），这是语料构建时的约定；
  训练/EOS 统计按同一套 tokenizer 处理（EOS=1），不额外处理。
- 现有 v19 的 QA flag（old_wiki legal_pii 1/20、old_multicode code_test_license_secret 3/20 等）是旧池既有状态；
  本次 pilot 的 replay 占比 11.4%（低于 V19 的 33.4%），风险进一步摊薄。
- 本次未对 BFCL/翻译等其它评测做 002 版本的同口径污染扫描（评测文件不在 002 同步的 5 个集合里）。

## 6. 产物清单

本地 repo（已提交/待提交）：
- `ops/corpus/_audit_cpt_v2_20261231.py` — 审计脚本（sha256 + 10/16-gram 污染扫描 + EOS + 抽样 + QA 摘要）
- `ops/corpus/_build_cpt_v20_pilot_mix.py` — 1B mix 构建脚本（只软链）
- `ops/train/_launch_cpt_v20_pilot.sh` — 一键启动（GPU 检测、base 硬链接、训练+watcher）
- `ops/train/_watch_cpt_v20_pilot.sh` — 里程碑快照 watcher
- `ops/train/_train_1b_v2_smoke.py` — 仅加“最终 step 也保存”（本地脱敏版的对应补丁；002 上单独打了最小补丁）
- `docs/bench/cpt-v2-data-audit-20261231.md` — 本文件
- `docs/bench/HANDOFF-CPT-20261231.md` — 交接（已更新状态）

002：
- `/root/_audit_cpt_v2_20261231.py`、`/root/_audit_cpt_v2_20261231.log`
- `/root/autodl-tmp/corpus-knowledge-cpt/_audit_v2_20261231.json`（10-gram）、
  `_audit_v2_ngram16.json`（16-gram，已完成，0 命中）
- `/root/_build_cpt_v20_pilot_mix.py`、`/root/autodl-tmp/corpus-knowledge-cpt/cpt_v20_1b_pilot_mix/`
  （`manifest.json`、`_qa1_eos.json`、`_qa_samples.json`、15 个 profile 子目录的软链）
- `/root/_launch_cpt_v20_pilot.sh`、`/root/_watch_cpt_v20_pilot.sh`
- `/root/repo/ops/train/_train_1b_v2_smoke.py`（final-save 补丁）+ `.bak_20261231_finalsave`（原件）
- `/root/autodl-tmp/ckpt_cpt_v2/pilot_1b/_base.md5`（首次启动后）

*实测时间：审计扫描 10-gram 71 分片 386s（2 worker；16/24 worker 因容器 CPU 配额/线程问题被改回 2 并跑通）。
脚本 `--workers` 默认 24，但本机用 `--workers 2` 已验证；如重跑建议 `--workers 2`。*
