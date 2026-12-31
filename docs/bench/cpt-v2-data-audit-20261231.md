# CPT v2 数据审计与 1B pilot 就绪（2026-12-31）

> **更新（2026-12-31 21:10 本地）：pilot 已切到 v3 并从 base 整段重启**——`cpt_v20_1b_pilot_mix_v3`
> （17 profiles，加中文通用/行为 replay 到 23%、lr 降到 1.5e-5，18:12:36 启动；见 §8）。v2（16:40–18:12）
> 只跑了 ~0.07B 就被替换，`latest.pt` 仍是 base。500M 线（capability2 玩具、610 对比、0.8B CPT）见
> `moe500-cpt-20261231.md`。
>
> 状态（2026-12-31 16:45）：**第二遍审计发现并修复了 replay 重复 bug（v2 mix）；1B pilot 已于
> 16:40:58 在 002 的 1×A800 80GB 上重启运行**（12 profiles / v2 mix，base step 233000，新增 5,087 步）。
> 启动命令 `bash /root/_launch_cpt_v20_pilot.sh`（默认 CORP 已指向 `cpt_v20_1b_pilot_mix_v2`）。
> 全程只新增文件/软链，**未删除任何数据、ckpt 或文档**；base ckpt 只读。
> 注意：**不要用 `cpt_v20_1b_pilot_mix`（v1）**——它把 old_math/old_en/old_multicode 这三个
> cpt_extra 的别名当成了 replay，replay 有效占比从 11.4% 掉到 9.4%；v2 已修正，详见 §7。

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

`cpt_v20_1b_pilot_mix_v2/`（修复后的当前版本；v1 保留但**不要使用**，见 §7）：
12 个 profile、71 个软链分片、池子合计 **4,422,584,839 token**；`sample_weight` 合计 **996,650,383**
（= 3B 配方 2,989,951,155 的 1/3）。**源池不动、不复制**。

> v2 与 v1 的差别：v1 的 15 个 profile 里 old_math / old_en / old_multicode 与 math_extra / extra_en /
> code_extra 是同一批文件（别名），导致 replay 样本权重有 20.33M（2.04%）是重复的新数据；v2 删除这 3 个
> 别名，把 replay 权重（113,666,666）全部给真旧数据 old_wiki（81,190,476）+ old_core_code（32,476,190）。
> 下表里 old_math/old_en/old_multicode 三行仅在 v1 中；v2 的桶占比仍为 31.4/21.0/22.8/13.4/11.4%。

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
  `snapshots/pilot_1b_step{实际step}_ctp{里程碑}.pt`。**16:48 起改为 4 个等距点**（为“掉分就早停”的 SFT 探针）：
  0.25B 新 token → 里程碑 234,271（首个 save 234,500）；0.50B → 235,543（save 236,000）；0.75B → 236,814
  （save 237,000）；1.00B → 238,087（训练器在 total_steps 强制保存）。共 4 快照 + latest ≈ 91 GB（130G 空闲够用）。
  旧版是 1/3(234,696)、2/3(236,391)、final，已替换。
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


---

## 7. 第二遍审计（pass 2）与 v2 修订（2026-12-31 16:00–16:45）

脚本：`ops/corpus/_audit_cpt_v2_pass2_20261231.py`；输出 `_audit_v2_pass2_20261231.json`（108 KB）在 002。
覆盖 pass 1 没做的：全量文件 sha256、EOS 文档长度分布、全量 token 频次、最长重复 token run、
抽样文档质量 flag、抽样文档前缀 hash 跨 profile 重合。

### 7.1 发现并修复：replay 桶的 3 个 `old_*` 是 `cpt_extra` 的别名

- **证据**（resolved path + 全量 sha256，14 个分片逐字节相同）：
  - `old_math`（8 shards，240,229,089 tok） == `math_extra`（`cpt_extra/math`）
  - `old_en`（2 shards，160,002,389 tok） == `extra_en`（`cpt_extra/general/en`）
  - `old_multicode`（4 shards，150,007,702 tok） == `code_extra`（`cpt_extra/general/code`）
  - 合计 **550,239,180 token** 被算了两次。来源：`_build_v17_mix.py` 里 old math/en/multicode 就直接软链到
    cpt_extra 三个目录，`_build_v18_mix.py` 原样继承为 `old_*`；`_build_v19_mix.py` 又沿用。
  - V20 设计把 `cpt_extra` 用在 reasoning/english/code 桶，同时把 `old_*` 放进 replay → 重复。
- **影响**：v1 的实际采样占比是 reasoning 32.4% / english 21.7% / knowledge 22.8% / code 13.7% /
  **replay 9.4%**（设计 31.4 / 21.0 / 22.8 / 13.4 / 11.4）；replay 只有 old_wiki + old_core_code 是真的旧数据，
  重复的 2.04% 是对 math_extra / extra_en / code_extra 的额外重采样。不算灾难，但不符合设计。
- **修复（v2）**：新建 `cpt_v20_1b_pilot_mix_v2/`（v1 保留不删）：去掉 3 个别名；replay 仍占
  341M（3B）/ 113,666,666（pilot），全部是真旧数据，按原 old_wiki : old_core_code = 200 : 80 分摊：
  `old_wiki` 243,571,429 : `old_core_code` 97,428,571（3B）→ **81,190,476 : 32,476,190**（pilot）。
  v2 = 12 profiles / 71 软链分片 / 池 4,422,584,839 token / `sample_weight` 996,650,383；
  桶占比 31.4 / 21.0 / 22.8 / 13.4 / 11.4% 不变（见 §2 表；v2 无 old_math / old_en / old_multicode 三行）。
- **时间线**：16:20 第一次用 v1 启动 → 16:35 停在 step ~233,050（还没到第一次 save，`latest.pt` 仍是 base
  硬链接）→ 16:40:58 用 v2 重启（运行中）。旧日志保留在 `/root/_cpt_v20_pilot.log`（追加）。

### 7.2 其他重复检查

- **文件级**：除上述 14 个别名分片外，**没有**其它 sha256 相同的分片。
- **内容级**（每分片 300 篇随机抽样文档，前缀 96-token hash）：除别名对外，仅有
  `code_clean × old_core_code` 6/≈1200（≈0.5%）、`edu × k12` 2/≈300（≈0.7%）、`extra_en × old_en` 1 等少量重合；
  没有发现大规模跨池泄漏。
- **来源**：old_wiki = cpt800m_round2/wiki ← cpt800m_clean/wiki ← 主语料 `new_encyclopedia_wiki2`（旧 clean wiki）；
  与 cpt_new/encyclopedia（新 zhwiki dump + zh_edu）不是同一份数据；old_core_code = cpt_v19/old_core_code
  （masked）；与 code_clean（new_foreign_code）抽样重合 ~0.5%。
- **cpt_extra 来源**：math = reasoning_bins 124.5M + new_foreign_math 115.5M；en = replay_en 100M +
  new_foreign_en 60M；code = cpp/go/java/rust 150M（extra_multilang_code 系）。三者都是旧主语料桶，
  不是 2026-12 的新数据；V19 里它们叫 old_math/old_en/old_multicode，本身没有重复问题（V19 没有同时列 cpt_extra）。

### 7.3 全量文档长度 / 词频 / 重复 run

- 按 EOS 切分：15 个 profile **都没有 <16 token 的文档**（`lt16=0`）；`lt8/lt32/lt100` 与 p01/p05/p50/p90/p99/p999
  全部在 JSON `agg[*].doc_stats`。
- 长文档（>100k token）：new_english 10 篇、code_extra 39 篇（最长 197,208 token）、extra_en 3、encyclopedia 3；
  其余 0。最大:new_english 167,416；encyclopedia 111,787；edu 52,754。
- 中位长度：new_reasoning **10,734**；new_english 1,359；math_extra 627；extra_en 552；encyclopedia 757；
  subject 1,012；edu 1,046；k12 1,008；code_extra 809；code_clean 831；old_wiki 497；old_core_code 821。
- 词频：top-10 token 总份额 3.1%–9.4%（new_reasoning 4.6、math_extra 4.4、new_english 3.8、extra_en 3.7、
  encyclopedia 3.9、subject 3.1、edu 6.3、k12 4.0、code_extra 9.3、code_clean 9.3、old_wiki 4.3、
  old_core_code 9.4）；token 0 计数 0；distinct token 18,373（new_reasoning）–66k+；**没有单 token 霸榜的模板塌缩**
  （top-1 最高 9.4%，是代码里的换行 token 202；中文 top-1 是句号 262，最高 edu 6.3%）。
- 最长相同 token run：math_extra 2,798（与 old_math 相同）、new_reasoning 845、code_clean/old_core_code 868、
  code_extra 114、old_wiki 63；≥32 的 run：code_clean 846、old_core_code 661、**subject 554**、code_extra 302、
  new_reasoning 31。属于代码缩进/表格/重复符号（无相邻 EOS）；记作观察项，不阻塞。

### 7.4 抽样文档质量（每 profile 40 篇，启发式 flag；含误报）

- `encyclopedia`：仍有少量 exam/homework-answer 网页（1/40 抽到“七年级暑假语文作业答案 / 出国留学网”）、
  MBA 智库类带 URL 页面；`ads`/`template` 命中多为词语误报（规章文本里的“推广/资源/下载”等）。
- `edu`：1/40 纯乱码（U+FFFD，日文留学段），另有政策/高考类模板化文本 → 后续可清洗（权重 1.9%）。
- `k12`：5/40 带“考试/中考/试题”类文本（k12 池含考试/作文内容）；LaTeX 长串。
- `new_reasoning`：35% 含 “Let me think” 类（正常）；1/40 U+FFFD。
- `code_*`：`char_run10` 70–85% 是代码缩进/符号（误报）；email/url 10–17.5% 是代码内链接（正常）。
- 结论：**没有发现需要再次中止 pilot 的新问题**；encyclopedia/edu 的模板与乱码是后续清洗项。
  完整样本在 JSON 的 `quality` / `quality_examples`。

### 7.5 56236 上的三个资产（用户指出的“有点东西”）

- `/root/autodl-tmp/corpus-md/`：旧语料**原始 markdown**（19 个 `.jsonl.gz`，3.3 G：book 303M、code 457M、
  finance 398M、gov 401M、law 457M、math 172M、news 371M、paper 301M、wiki 519M）。是旧主语料的源；
  002 上已有 tokenized 旧桶（`corpus-v2-full-v8ianneal-fixed2/{replay_*, new_k12, new_subject, ...}`），
  **CPT v2 不需要重新切**；law/gov/finance 有 PII/敏感风险 → 不纳入本次 replay。→ **暂不使用（保留）**。
- `/root/autodl-tmp/k12_out/`：173 本 PDF 的 md 抽取 → 154 个 md（25 MB，`report.json` 估 tok_est ≈ 7.72M；
  22 本扫描版未 OCR，清单 `ocr_queue.csv`）。和现有 k12 池（cpt800m_clean/k12 = 主 corpus `new_k12`，
  12,341,931 token / 13,041 docs）同源/相近；现有 k12 已在 v2 中（权重 0.4%）。→ **暂不必新增**；
  若要做 k12 扩充，可把 7.7M 去重后加。
- `/root/autodl-tmp/from-051/_lesson9/`：**N336（336M，32k 词表）** 的 SFT / persona / safety / story 数据
  （n336_s2..s8.json、persona_block.json、safety_pairs.jsonl、story_samples.json）+ N336/N9/base336 ckpt +
  bench jsonl（3.8 G）。**词表 32k 与 65k 不兼容**，和 CPT v2 1B pilot / 500M(65k) 不同体系；
  属 persona/safety/story SFT 资产，不用于本次预训练。→ 记录备用。
- 另：56236 上 `from-019/pretrain500/M500L.latest.pt`（M500L legacy pretrain，fp16，step 152,588）存在，
  但用户提醒它**可能已坏**（500M 当时“小复读机”）；**S9Lite~S17 才是正常权重**（本地 `E:\checkpoints\m500l\`
  有 M500L_S9lite/S10/S11/S12/S14/S15/S16/S17，各 ~1.9 GB；002 已有 `500MS16/M500L_S16.pt`）。
  500M 玩具 MoE 以 S16 为底；脚本 `ops/scaling/_moe_upcycle_500m.py` 已写好并 CPU tiny 冒烟通过，
  等 pilot 结束或另一张卡再跑（默认 3 臂 × 50M token ≈ 1.5–2 h）。

### 7.6 pilot 重启状态（2026-12-31 16:40:58 起，1×A800 80GB）

- `bash /root/_launch_cpt_v20_pilot.sh`（launcher 默认 CORP 已改为 v2；watcher 的 DONE 误报改成 `-s` 非空判断）。
- 新 run 日志：`V2Sampler: 12 profiles @ .../cpt_v20_1b_pilot_mix_v2`；`续训：ckpt step 233000 · 已看 45.81B`；
  `总 238,087 步`；SAMPLER_SELFTEST：new_reasoning 23.6 / math_extra 8.1 / new_english 15.3 / extra_en 5.5 /
  encyclopedia 16.2 / subject 4.0 / edu 2.1 / k12 0.4 / code_extra 5.0 / code_clean 8.4 / old_wiki 8.0 /
  old_core_code 3.3（桶：**31.7 / 20.8 / 22.7 / 13.4 / 11.3**）。
- 运行状态：GPU ~70 GB / 100%；预计 ~22–30 h（1 卡实测 ~12–13k tok/s 起步）。

## 8. v3 配比与重启（2026-12-31 18:12 起）＋当天其他进展

### 8.1 为什么有 v3

子代理报告（`cpt-v2-pilot-mixture-forgetting-prediction-20261231.md`）指出：V19 的 2.5B 知识 CPT 让 base 610-v1
**316 → 261**，掉分集中在 **agent −19、safety −21、translation −6、creative −5**（knowledge −1、reasoning 0）
——是**行为遗忘**而不是知识遗忘；SFT-2 只回到 311。最大风险是 pilot 缺中文通用/行为/对话/小说 replay + lr 2e-5。
所以 v2（只跑 0.07B）停掉，按报告建议做 v3：**replay 加到 23%，lr 降到 1.5e-5，从 base 整段重启**。

### 8.2 v3 配方（17 profiles，权重合计 1,000,000,000）

| 组 | 占比 | profile |
|---|---:|---|
| 推理/数学 | 25% | new_reasoning 18 + math_extra 7 |
| 英文 | 20% | new_english 15 + extra_en 5 |
| 知识/教育 | 18% | encyclopedia 13 + subject 3 + edu 1.5 + k12 0.5 |
| 代码 | 14% | code_extra 5 + code_clean 9 |
| 旧 replay | 23% | old_wiki 6 + old_core_code 3 + new_zh_clean 6 + new_zh_mnbvc_clean 3 + misc_behavior 3 + misc_cn_edu 1.5 + replay_en_clean 0.5 |

数据可用性修订（实测 002）：报告建议的 `new_zh`（4.5B）与 `replay_en`（12.5B）是断链（指向已清理的
`v8i2_zh_clean` / `corpus-v21/dl_en`）。改用有效的同源切片：

- `new_zh_clean` = `corpus-v2-full-v8ianneal-clean/new_zh`（2 片，199,907,826 tok；6% → 0.30 epoch）
- `replay_en_clean` = `corpus-v2-full-v8ianneal-clean/replay_en`（2 片，199,156,159 tok；0.5%）
- `misc_behavior` = `corpus-v2-full-v8ianneal-fixed6/misc_behavior`（51 片，968,363,750 tok；3%）
- `misc_cn_edu` = `.../misc_cn_edu`（7 片，209,469,443 tok；1.5%）
- `new_zh_mnbvc_clean` = `.../new_zh_mnbvc_clean`（22 片，940,370,232 tok；3%）＝ 用户说的 mnbvc-clean（F 盘没有；
  与 base fixed6 的 `new_zh_mnbvc` 同量同源）。V19 审计标过它软广残留（~30%），所以只给 3%。

QA（`cpt_v20_1b_pilot_mix_v3/_qa1_eos.json`）：新 replay 池 tail_ok 全过、start_eos 0、adj 0；misc_behavior
有 14 个 zero token（可忽略）。

### 8.3 启动与状态

- 18:12:36（002 服务器）`bash /root/_launch_cpt_v20_pilot.sh`；`V2Sampler: 17 profiles @ cpt_v20_1b_pilot_mix_v3`；
  SAMPLER_SELFTEST：new_reasoning 18.0 / math_extra 7.3 / new_english 14.8 / extra_en 5.0 / encyclopedia 13.0 /
  subject 2.7 / edu 1.4 / k12 0.5 / code_extra 4.9 / code_clean 9.2 / old_wiki 6.0 / old_core_code 3.1 /
  new_zh_clean 5.8 / new_zh_mnbvc_clean 3.1 / misc_behavior 3.0 / misc_cn_edu 1.5 / replay_en_clean 0.6
  （桶：推理 25.3 / 英文 19.8 / 知识 17.6 / 代码 14.1 / replay 23.1）。
- lr：`LR=${LR:-1.5e-5}`，warmup 200 从 0.25× 起；`--stages 0.0,0.9978621`（最后 ~510 步到 1e-6）；
  `log.jsonl` step 233020 lr=4.81875e-6（=1.5e-5×0.321 ✓）。
- 21:56（002 服务器）：step **233,890**，13,137 tok/s，GPU 74GB/100%；`latest.pt` 已于 20:19 首次更新（step 233,500）；
  `snapshots/` 仍空（里程碑 234,271 的首个快照在 step 234,500 生成）。
- ETA（本地 Bangkok）：**0.25B ≈ 23:30 今晚**；0.5B ≈ 05:59；0.75B ≈ 10:14；**最终 238,087 ≈ 01-01 14:25**（±1h）。
- **0.25B 探针自动管线（已设，22:06 起）**：002 `/root/_probe025.sh` → 等 `latest.pt` 的 step ≥ 234,500 →
  抽 model-only（bf16，~3GB）`/root/autodl-tmp/probe/cpt_v3_025b_model.pt`（meta arch_cfg=modern/tie；
  注：pilot 实际落到 step 234,500 时是 0.295B）→ sshpass rsync 到 15553 → 15553 `/root/_probe025_run.sh`
  自动跑 `ops/eval/_board610_run.py --ckpt .../probe/cpt_v3_025b_model.pt --out .../eval/board/cpt_v3_025b_610v1.jsonl`
  + `_board610_score.py --name cpt_v3_025b`。日志：002 `/root/_probe025.log`、15553 `/root/_probe025_run.log` /
  `/root/_probe025_score.log`。会与 0.8B 续训共用 15553 的 GPU（25GB 训练 + ~8GB 评测，80GB 够）；
  **<285 触发"考虑停"红线**。若 15553 的 1.5B build 失败，改在 0.8B 跑完后（~03:00）再跑或把 002 的 eval 脚本拷过去。
- 002 磁盘 21:56：113G 空闲（够 4 个快照 ~73G + latest）。
- 旧 v2 run 只到 step ~233,350（~0.07B）即被停；`/root/_cpt_v20_pilot.log` 含多轮历史（追加），看最新 `V2Sampler` 行。

### 8.4 500M 线（详见 `moe500-cpt-20261231.md`）

- 玩具三臂（capability2）：S16 起点、能力向配比、50M token/臂、lr 3e-5、noise 0；dense/top1/top2 的
  in-dist val = 2.6902 / 2.6917 / 2.6846、wiki = 3.4086 / 3.4256 / 3.4117（起 3.3745 / 3.6583）。
  **4 专家上采样无收益**（top1≈dense，top2 多 45% 激活只赢 0.0056；专家 cos 0.998+、usage 全 0.25）。
- 610-v1：**S16 104/610（17.0%）→ S16+50M CPT dense 151/610（24.8%），+47**（同尺同判分；分维普涨）。
- **0.8B 续训**（15553，服务器 21:58 起）：从 M500L_S16_CPT50M.pt 继续，`moe500_mix_v3` 16 profiles
  （能力向 80% + replay 20%，池 2.68B），lr 3e-5，97,656 步，里程碑 0.2/0.4/0.6/0.8B；ETA 本地 01-01 ~03:00。
- **人格代价**：S16 的"陈深/老姚"人设在 50M CPT 后被明显洗淡（sniff 见 500M 文档 §4）。**用户决定：人格
  留到 SFT 阶段再加回来**（2026-12-31 22:13），0.8B 保持能力向不加 persona replay；S16 的人格数据
  `docs/sft/n336_s16.json`（1,512 条 / 264,935 tok）可作为 SFT 阶段的人格数据源。

### 8.5 备份与资产（已完成）

- 15553 旧数据 40G（1,537 文件）→ 冷备 45932 `/root/autodl-tmp/from15553_20261231/`（28G）：rsync 16:53–19:05
  （rc=24 因 3 个已删文件 vanished，预期）。md5 校验 **1534/1534 OK**（`/root/_md5_15553_filtered.txt`）。
- 校验通过后 15553 删 1534 个旧文件（freed 23.71GB；只删 md5 清单里的，`moe500*`/`moe_500m_toy` 保留）。
- 冷备保留：`ckpt_sft_233000_v11_hardbench.pt`、`ckpt_sft_233000_v5_style80_deleak.pt`、
  `ckpt_sft_233000_v7d_story_focus.pt`；`ckpt_a3_233000.pt` 已删；V15/V16 在删除前没传到冷备。
- ms 臂：`E:\checkpoints\armB\armB_S16_B200k_ms5/ms9/ms10.pt`（各 1.94GB）、`E:\checkpoints\S16_arms\s16_arm8.pt`；
  用户决定"综合 SFT 臂、不是专家、放 E 盘不管"。
