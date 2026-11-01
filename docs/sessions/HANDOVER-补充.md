# 交接文档（补充）· 2026-10-26 19:10

> 接 `HANDOVER.md`。这份补三块：
> **① 会话日志位置 ② 用户自有项目的处理方案 ③ 更细的运行手册**

---

## 一、会话日志

原始 session log 已复制进仓库：

```
Training-a-transformer-from-scratch\session-log-2026-10-26.json   2.3 MB
```

来源：`C:\Users\wangx37\.dsh\storages\session_projcache\sessions\session-6202ea97-8fe1-4aa0-b353-bb51d659c17e.json`

**里面是这一整天的完整对话**（JSON，含所有工具调用和输出）。
**如果要查「当时那个数字是怎么来的」，翻这个而不是问我。**

⚠️ 注意：这个 log 会被下一次对话覆盖（同名 session 目录），
**如果要长期保留，改名存到 `docs/history/` 下。**

---

## 二、用户自有项目 → 语料（**零版权风险，最该用的一批**）

### 扫描结果（`D:\my_projects\` 下，只算 md/py/tex/ipynb/bib）

```
52,322 KB  1,324 文件  camel                            ← 天体物理（CAMELS 数据分析）
 9,476 KB    807 文件  Training-a-transformer-from-scratch
 2,357 KB    194 文件  Laniakea-HMMP                    ← 天体物理
 2,343 KB    177 文件  SMAVE
 2,097 KB    110 文件  Project of ChenShen              ← **陈深项目本身**
 1,897 KB    337 文件  DSA+HMMP
 1,881 KB    162 文件  carbon-aware-serving
 1,193 KB    103 文件  Professional Agent
 1,173 KB    136 文件  具身智能
 1,297 KB     18 文件  HTML
────────────────────────────────────────────
约 100 MB · 约 30M token
```

### 为什么这批特别值

| 理由 | 说明 |
|---|---|
| **零版权风险** | 用户自己的东西 |
| **风格一致** | **目标人格 = 陈深 = 用户本人**。用他自己的写作训练，声音才连贯 |
| **定义密度高** | **论文 + README 是「X 是 Y」句式最密集的文体** |
| **补我们最缺的** | `camel` 那 52 MB 是**天体物理** —— 我们物理只有 `paper_tex` 18.7M（已删）+ 高考 54K |

### 建议分三个 profile

| profile | 来源 | 用途 | 判据 |
|---|---|---|---|
| `my_code` | `*.py` / `*.sh` / `pyproject.toml` | 预训练（代码） | 长度 ≥200 + 有函数/类定义 + 精确哈希 |
| `my_docs` | `*.md` / `*.tex` / `*.bib` / `*.ipynb` | **SFT / 退火** | 长度 ≥300 + 有标题层级 + 不做 rep4 |
| `camel_astro` | `camel/` 全部 | **预训练（补物理）** | 长度 ≥300 + 物理术语 ≥2 + 不做 rep4 |

### ⚠️ 三个注意

1. **`_backup_*` 和 `_audit*` 目录要排除** —— 那是备份/中间产物，重复
2. **`.git/` / `node_modules/` / `site-packages/` / `__pycache__/` 要排除**
3. **量小（0.03B），别指望它补预训练体量** —— 它的价值在**风格**和**定义**

---

## 三、运行手册（细到命令）

### 3.1 四台机器的用法

```powershell
cd D:\my_projects\_dsh_gpu

# b1b（训练机，只读语料）
& C:\Users\wangx37\AppData\Local\Python\bin\python.exe -u ssh_run.py --env gpu.env.b1b '<命令>'

# 019（14 核处理站）
& ... ssh_run.py --env gpu.env.nma1b '<命令>'

# worker（i9-9880H，白天用）
& ... ssh_run.py --env gpu.env.worker '<命令>'

# 4932（冷存储，0.5 核）
& ... ssh_run.py --env gpu.env.4932 '<命令>'

# 传文件
& ... ssh_run.py --env <env> put <本地> <远程>
& ... ssh_run.py --env <env> get <远程> <本地>
```

**⚠️ 三条铁律：**
```
① --env 参数是**完整文件名**（gpu.env.b1b 不是 b1b）
② 命令**必须用单引号**（PowerShell 会吃掉 && / $var）
③ 远程 shell 是 PowerShell（worker/4932）或 bash（b1b/019）—— 别搞混
```

### 3.2 现在跑着的东西

| 进程 | 在哪 | 干什么 | 怎么停 |
|---|---|---|---|
| `_transfer_019_to_b1b.py` | 本机 | 传 5.748B（~6 小时） | `Stop-Process -Id <pid>` |
| `_auto_delete_after_transfer.py` | 本机 | 等传完删 019 的 11.5 G | 同上 |
| 数学补量 | 019 | arXiv math + 中文数学 | 找 PID |
| 58 个 PDF 抽取 | 本机（6 个 mp 进程） | 抽文字层 | 同上 |
| 字幕 + 剧本 | 待定 | 公版 + IMSDB | — |

**查进度：**
```powershell
Get-Content D:\my_projects\_dsh_gpu\_xfer019.out -Encoding UTF8 -Tail 20
Get-Content D:\my_projects\_dsh_gpu\_autodel.out -Encoding UTF8 -Tail 20
```

### 3.3 corpus-v14 的硬链依赖（**删任何东西前必须看**）

```
corpus-v14 的 67 个 profile 里：
  63 个是**硬链接**（st_nlink > 1，is_symlink() = False）
  4 个是**实体文件**

真身分布：
  corpus-clean/        26 个 profile 的 .bin
  corpus-v10-t050/     za__00000-19 · zn__00200-07（28 个）
  corpus-v11/          md_*（8 个）
  corpus-v12/          arxiv_ml · ml_en · ml_zh（3 个）
  corpus-v8/           jihu_java · wiki2 · zh_extra（3 个）
  zh-65k/ + zh-new-65k/  分片源
  corpus-v14/          5 个数学 profile（实体）

⇒ **这 6 个目录任何一个被删，corpus-v14 都会断。**
⇒ 但因为是**硬链接**，删目录里的文件只是少一个名字，数据还在（只要能找到别名的持有者）
⇒ **保险做法：删之前跑 `_pre_delete_check.sh`**
```

### 3.4 查「真实算力」的脚本

```bash
# 在任意云盒子上跑
cat /sys/fs/cgroup/cpu.max                    # cgroup v2: "1400000 100000" = 14 核
cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us      # cgroup v1: 50000 = 0.5 核
cat /sys/fs/cgroup/cpu/cpu.cfs_period_us      # 通常是 100000

# 并行加速比（终极判据）
python3 _real_cpu_check.py
```

---

## 四、语料的完整账（截至 19:10）

```
已定稿
  corpus-v14                        10,359,300,000   67 profile ✅
在路上的
  019 skypile                        5,748,329,112   传 b1b 中
  worker skypile                     5,079,000,000   离线，等开机
  公版小说                              14,716,251   已在 b1b + 019
未开始的
  arXiv math.*                   +800M – 1.2B          019 在跑
  中文数学（ape210k 等）              +50M             019 在跑
  58 个 PDF（ml_doc_zh）           +50–70M             本机在跑
  字幕 + 英文剧本                      ?               待定
  用户自有项目（my_code/my_docs/camel_astro）  +30M     未开始
  数学三件套 md                      +110K            未入库
────────────────────────────────────────────────
合并后                           ≈ 21.2B – 22.5B
```

**1B 的 Chinchilla 最优 = 20.6B ⇒ 已达标**

---

## 五、训练怎么起（等语料合并完）

```bash
# 在 b1b 上
cd /root/autodl-tmp
python -u _continue_train_ddp.py \
    --corp /root/autodl-tmp/corpus-current \      # ← 指向最终版
    --arch 1b \                                    # ← 新架构，需要改脚本
    --seq 4096 \
    --save-every-tokens 1000000000 \
    --ckpt-prompts ...
```

**⚠️ `_continue_train_ddp.py` 里的架构定义要改成 1B 那套**（现在写的是 500M 的 GPT-2 风格）。
**改动清单：**
```
learned wpe(4096)     → RoPE
LayerNorm + bias      → RMSNorm
两矩阵 MLP + GELU      → SwiGLU（gate + up + down）
untied                → tied
kv_heads 4            → 2
heads 16              → 12
d_model 1280          → 1536
layers 26             → 32
hidden 3456           → 5120
+ QK-Norm
```

**⚠️ 训练侧的去重闸必须在 `dist.init_process_group` 之前**
（无卡模式下 NCCL 先崩，闸没机会执行 —— 实测 exit 1 而不是 7）

---

## 六、如果明天要问我的三件事

1. **传输完了吗？** → `_xfer019.out` 里找 `ALL DONE`
2. **019 空间够吗？** → `df -h /root/autodl-tmp`，自动删除完应该有 34.5 GB
3. **数学补到几成了？** → 看 `_math_topup_report.md`（如果还没生成，去 019 上看 `data/out/` 里有没有新的 math profile）

---

## 七、最后：这一天的产出清单

| 类别 | 产出 |
|---|---|
| **语料去重** | v5 的 10.55% → v14 的 2.10%（降 5 倍）· 183 对联合闸全 <1% |
| **ML 知识** | 0.165% → 4.28%（`arxiv_ml` 390M + `ml_en` 49M + `ml_zh` 5M） |
| **架构** | 1B 定稿 1,031,905,280（含 O 投影核算修正） |
| **规矩** | 九条硬规矩 + 三条判据失灵 |
| **论文库** | github.com/Apple-TWININGS/Pre-training-cleaning-and-deduplication |
| **仓库** | ops/ 140 个实质脚本 + HANDOVER + session log |
| **权重备份** | E 盘 17.1 GB（9 个唯一臂）+ 3.8 GB（V3 检查点） |
| **公版语料** | 25 本 / 2,381 篇 / 14,716,251 token |
| **发现** | `paper_tex` 整份是 EPS 垃圾（已删）· 055 个 PDF 有文字层（58 个已分类） |

---

**读到这里就够接上了。剩下的问会话日志。**
