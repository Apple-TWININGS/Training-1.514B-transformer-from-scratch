# 交接文档 · 2026-10-26 19:00

> **给下一个对话的我（或任何人）。**
> 读这份就够接上，不用翻历史。
> 最后更新：2026-10-26 18:55

---

## 一、目标（不变）

训 **1B 模型**。架构已定稿：

```
d_model  = 1536
layers   = 32
heads    = 12 (head_dim 128)
kv_heads = 2            GQA 6:1
FFN      = 5120         SwiGLU
vocab    = 65536        自定义 tokenizer（md5 = d35c190f4e43d3ce8c15b1fb470ddb77）
embedding= tied
QK-Norm  = 开
context  = 4096 训练 → 8K 继续 → 32K 推理（YaRN factor≈4）
─────────────────────────────────
参数     = **1,031,905,280**
```

**Chinchilla 最优 = 20.6B token。训练预算：约 260 小时 / ¥1,420（A800 @ ¥5.5/h）。**

核算脚本：`ops/train/_design_800m_v2.py`（输出 `_design_800m_v2.json`）
设计文档：`docs/next-1b-design.md`（`docs/next-800m-moe.md` 顶部已标废弃）

---

## 二、机器清单

| env 名 | 地址 | 规格 | 角色 | 状态 |
|---|---|---|---|---|
| **`gpu.env.b1b`** | <TRAIN_HOST>:20639 | A800 80G · **CPU 0.5 核** · 2 GiB · 186G 盘 | **训练机 + 语料落点** | ✅ 通 |
| **`gpu.env.nma1b`（019）** | <TRAIN_HOST>:41577 | **14 核**（有卡时）· 1007 GB RAM · 80G 盘 | **处理站** | ✅ 通 |
| **`gpu.env.worker`** | <HOST_IP> | i9-9880H 8C16T · 15.9 GB · 400 GB | 白天用 · **MacBook 电池撑不住** | ❌ 离线 |
| **`gpu.env.4932`** | <TRAIN_HOST>:45932 | **0.5 核** · 1007 GB · 50G 盘（20G 空） | **冷存储** | ✅ 通 |
| `gpu.env.<TRAIN_HOST>.bak`（002） | <TRAIN_HOST>:15553 | — | **用户别的项目（GEVSASA），别碰** | ❌ 不通 |
| `gpu.env.a800c` | <TRAIN_HOST>:14655 | A800 | **另一个 Agent 在用（量子论文）** | 🔒 别碰 |

### ⚠️ 密码坑
```
gpu.env.4932 的密码是 `<REDACTED>` —— **带前导斜杠**，不带会被拒
```

### ⚠️ `nproc` 是假的（**今晚最重要的教训**）
```
b1b:  nproc=112 → 实际 **0.5 核**（cfs_quota 50000/100000）
019:  nproc=112 → 实际 **1.6 核**（无卡）/ **14 核**（有卡，cpu.max=1400000）
4932: nproc=112 → 实际 **0.5 核**
worker: 真实 8C/16T

而且「配额小」不只是核少 —— 单线程都被节流：
  019 无卡时单线程 encode 567 篇/s，有卡时 6,828 篇/s（**12 倍**）
```
**⇒ 任何算力判断必须同时测「单线程速度」和「并行加速比」，不许信 nproc / free -g / load。**

---

## 三、语料现状

### 已定稿
```
corpus-v14    67 profile · **10,359,300,000 token**（10.3593B）
              账目精确（记==实）· 0 空 · 0 断链 · 63 硬链 + 4 实体
              R1 残余率 2.10%
              corpus-current → corpus-v14
```

### 在路上的
| 来源 | token | 位置 | 状态 |
|---|---|---|---|
| **019 SkyPile** | **5,748,329,112** | `019:<CKPT_DIR>/data/out/skypile/` | 5 片全闭合 ✅ **正在传 b1b** |
| **worker SkyPile** | **5,079,000,000** | `worker:D:\data\out\skypile\`（4.813B 闭合 + 265M 开片） | 离线，**等开机后我指挥它传** |
| **公版小说** | **14,716,251** | b1b 和 019 各有 `<CKPT_DIR>/public-domain/` | ✅ 完成，25 本 / 2,381 篇 |

**合并后 ≈ 21.2B（20.5 tok/param，超过 Chinchilla 最优 20.6B）**

### ⚠️ 已知的坏数据
| profile | 问题 | 处置 |
|---|---|---|
| ~~`paper_tex`~~ | 18,699,251 token，**text 开头是 `%!PS-Adobe-3.0 EPSF`** —— 全是 EPS 图片头代码，无正文 | ✅ **已从 v14 删除**（68→67 profile），实体仍在 `corpus-clean/paper_tex.bin` |
| **`md_math`** | 29,512,262 token，**Qwen 审计抽到 0 篇**。字段是 `主题`+`回复[]`，且 **`主题` 是累积前缀**（733,768 条记录只有 101,324 会话，逐条读重复 7 倍） | ⚠️ **待重解析**（已派 Agent） |
| `md_finance` | 219,018,535 token，混了 `[{"md5":...}]` JSON dump | ⚠️ 要逐篇过滤 `startswith('[{"')` |

---

## 四、正在跑的任务（2026-10-26 18:55）

| # | 任务 | 位置 | ETA | 产出 |
|---|---|---|---|---|
| 1 | **019 → b1b 传输** | 本机中转 `D:\projects\_skypile_transfer` | **~6 小时**（0.5 MB/s） | b1b:`skypile_from_019/` |
| 2 | **自动删除守护** | 本机 `_auto_delete_after_transfer.py` | 跟随 #1 | 删 019 的 11.5 G |
| 3 | **数学补量** | 019 | 1–2 小时 | arXiv `math.*` +1.2–1.6B |
| 4 | **58 个 PDF 抽取** | 本机 | ? | `ml_doc_zh` profile |
| 5 | **字幕 + 英文剧本** | 待定 | ? | 对话型语料 |

### 每一步怎么验
```bash
# 传输进度
Get-Content D:\projects\_dsh_gpu\_xfer019.out -Encoding UTF8 -Tail 20

# 自动删除
Get-Content D:\projects\_dsh_gpu\_autodel.out -Encoding UTF8 -Tail 20

# 019 磁盘 / skypile
python ssh_run.py --env gpu.env.nma1b 'df -h <CKPT_DIR> | tail -1'
python ssh_run.py --env gpu.env.nma1b 'cat /sys/fs/cgroup/cpu.max; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader'
```

---

## 五、下一步（按顺序）

### ① 等传输完成（~6 小时）
```
b1b 上 skypile_from_019/ 有 5 个文件，合计 11,496,658,224 字节
自动删除守护会核三条断言，全过才删 019 的 skypile
```

### ② 合并成 `corpus-v15`
```
corpus-v14        10.3593B（67 profile）
+ skypile_from_019  5.748B
+ public-domain     0.0147B
──────────────────────────
corpus-v15         ≈ 16.12B
```
**合并脚本照 `_merge_v13.sh` 的模式：硬链接（不用软链）+ manifest 重算 + 账目断言。**

⚠️ **`find_bins` 的优先顺序必须以最终去重版为准** —— 今晚踩过：删过 `corpus-v9` 导致 `java_residual` 断链，又误用 v8 未 trim 版导致超 5% 线。

### ③ worker 开机后
```powershell
# 1. 先禁计划任务，防止它和 019 撞 2021-43_middle / 2021-49_*
Disable-ScheduledTask -TaskName DSH_SkyPile

# 2. 然后我指挥传 5.079B → b1b
```

### ④ 起训练
```
语料 16.12B（15.6 tok/param）就够了；
21.2B 是 Chinchilla 最优。
取决于是「先跑起来」还是「等 worker 那 5B」。
```

---

## 六、九条硬规矩（每条都是今晚踩出来的）

| # | 规矩 | 怎么来的 |
|---|---|---|
| **1** | **每篇必须补回 EOS(=1)** | `en_dedup` v1 漏了 → 748M token 的 **EOS=0** |
| **2** | **临时文件 → 四断言（size==tok*2 / EOS==篇数 / 末token==EOS / token对账）→ `os.replace`** | 抓到过「每 11 篇只写 1 篇」；`os.replace` 在 worker 三次断电中救了 5 亿 token |
| **3** | **+第五项「与已知真值对账」**（`篇数==源行数`、`token==上次值`） | 有脚本 `flush()` 漏 `batch.clear()`，把数据**重复编码 520 遍**（545 MB / 272M token），**四断言全过** |
| **4** | **单进程串行**（写文件时） | 并发写过同一个文件，把 `en_dedup.bin` 写坏过 |
| **5** | **删/移前先解析软链依赖** | 删 `corpus-v9` 断了 `java_residual`；删 `corpus-clean14` 断了 5 个数学 profile |
| **6** | **语料文件用硬链接，不用软链接** | 同一份数据多个名字，源删了不断。零额外空间 |
| **7** | **16-gram 抽样用 MinHash（bottom-32），不用 `hash & mask` 掩码** | 退化重复文本只有几种 16-gram，掩码**可能一个都抽不到** → 去重静默跳过 |
| **8** | **HF 走 Xet，`snapshot_download` 会 401**（`cas-server.xethub.hf.co`） | 绕法：`hf-mirror` 直连 `/resolve/main/` + **sha256 校验**。`HF_HOME` 必须指 `autodl-tmp` |
| **9** | **不用 `pkill -f`** | 脚本经 `bash -c` 执行时自身命令行含该模式，**杀掉自己**。今晚撞了 8 次 |

### 附：三条判据失灵
| 判据 | 失灵方式 |
|---|---|
| 字符 4-gram ≤12% | 字面用会把 `law` 砍到 1.5%、`finance` 砍到 0。**改 `cap = max(0.12, 该批实测 p97)`** —— worker 实测 p97 = **0.3114**，地板值从未生效 |
| LLM 打分（Qwen 0-5） | 人工核 **30 篇只有 47% 准确**，高分段错得最惨（JSON dump 拿 5 分、小说拿 5 分、《元曲》百科只有 1 分）。**同一模型只换 prompt 措辞，Spearman 掉到 0.44** |
| 5 版去重闸 | v1 报 0 对（只读文件头 0.093%）· v2 报 0 对（位置步长相位敏感）· v3 报 0.51%（哈希回读找不到）· **v4 selftest 75.22% 通过但被 5/6 对抗探针骗过**，且 **resurrection 只 print 不 fail（代码上不可能失败）** |

---

## 七、关键文件位置

### 仓库 `D:\projects\Training-a-transformer-from-scratch\`
```
README.md                        32 KB · v7 事实基线
纪律.md                           8 KB
模型金句.md                       35 KB · 十四节（含「三十字打工人问题，250M 比 500M 答得更好」）
论文素材-语料去重闸方法论.md       17 KB · 第 8 节五版闸复盘
docs/
  next-1b-design.md               ⭐ 1B 定稿架构
  next-800m-moe.md                已标废弃
  INDEX.md
ops/
  dedup/README.md                 ⭐ **九条规矩 + 环境红线**
  dedup/                          64 个脚本（四代闸 + 16gram + MinHash）
  train/_design_800m_v2.py        ⭐ 参数核算器
  train/_continue_train_ddp.py    训练主脚本
  corpus/_worker_*.py             worker 的三件套（33+22+24 项自测）
  chat/webchat.py                 对话页
```

### 报告（都在 `D:\projects\`）
```
_worker_report.md               worker SkyPile 全账（含三次断电恢复验证）
_019_skypile_report.md          14 核基准 + 截断续写生产验证
_qwen_scoring_report.md         Qwen 打分方法论 + per-profile 表 + 30 篇人工核
_public_domain_report.md        公版小说（含版权核查表）
_ml_content_audit.md            ⭐ 语料 ML 知识审计（11 个概念的存量）
_v13_joint_gate.md              183 对联合闸
_ablation_A8.md                 A8：逐源 vs 全局去重
_pdfscan.txt                    640 个 PDF 的文字层扫描结果
_math_datasets_report.md        数学数据集
```

### 数据
```
b1b:<CKPT_DIR>/
  corpus-v14/                   67 profile / 10.3593B（**corpus-current**）
  corpus-clean/                 26 个 profile 的实体 bin
  skypile_from_019/             正在接收
  public-domain/                25 本公版小说
  models/                       Qwen2.5-1.5B / 7B / VL-7B（33 GB）

019:<CKPT_DIR>/
  data/out/skypile/             5.748B（传完就删）
  public-domain/
  qwen/                         18 GB 权重
  tokenizer65k/

worker:D:\data\
  out/skypile/                  5.079B
  work/skypile_state.json       ⚠️ 续跑要用
```

---

## 八、用户偏好（重要）

| 项 | 偏好 |
|---|---|
| **语言** | 中文。**说中文就用中文回** |
| **语气** | 直白、不绕弯、承认错误不嘴软。**祖安大帝语气**（用户原话） |
| **不要** | 老认错、老记录错误、过度道歉 |
| **要** | 数字精确、推断标明、别凭印象说数据源名字（**今晚错了 3 次**：MetaMathQA「有中文子集」、`open-compass/GAOKAO-Bench`、SkyPile 桶清单一半不存在） |
| **日志** | 随时拉日志，别等 |
| **人格** | 这个系列的模型**就是要陈深人格**。「我是陈深」在单页对话里是**正确表现**，不是 bug |

### 「人格自激」这条要记住
```
现象：250M 在流式多轮对话里「我是陈深」爆炸，切单页就正常
机制：turn N 的输出进了 turn N+1 的上下文 → 强化循环
推论：1B 会更快自激（模仿能力更强）
处置：多轮场景剪掉模型自己的身份陈述，或每轮重置上下文
```
**⇒ 这是「会话级」现象，不是「权重级」问题。诊断 500M 那些「答非所问」要先排除这个。**

---

## 九、别碰的东西

| 东西 | 为什么 |
|---|---|
| `002`（<TRAIN_HOST>.bak） | 用户别的项目 GEVSASA |
| `a800c`（049） | 另一个 Agent 在做量子论文实验 |
| `4932` 上的 `camels_*` / `Nbody` / `Laniakea` / `hf-cache`（28G） | **用户另一个项目（天体物理）** |
| `pretrain500/*.pt` 那 9 个臂 | 排行榜唯一副本，用户明确不删 |
| `corpus-clean` / `zh-65k` / `zh-new-65k` / `corpus-v8` / `v10-t050` / `v11` / `v12` | `corpus-v14` 的硬链依赖 |

---

## 十、一句话现状

**语料 10.3593B 已定稿（v14），另有 5.748B 正在传、5.079B 在离线的 worker 上、14.7M 公版小说已到。合并后 21.2B，够训 1B。**

**架构定稿 1,031,905,280。训练预算 260 小时 / ¥1,420。**

**剩下的是等传输、合并、起训练。**
