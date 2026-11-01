# ops/ 目录说明

> **约定（2026-10-25 起）：新脚本一律写在这里，不再散落到 `D:\my_projects\_dsh_gpu\`。**
>
> `_dsh_gpu` 里还有约 1100 个一次性调试壳（`_chk1.sh` / `_v9_run7.sh` / `wait_raw3.sh` 这类），
> 它们是某次上下文里的临时工具，没有复用价值，留在那儿当历史存档，**不进仓库**。

## 目录结构

```
ops/
├── dedup/    语料去重闸与审计（23 个核心脚本）
├── train/    预训练、监控、检查点操作
├── corpus/   语料构建、切 token、测量、机器间传输
├── chat/     webchat 服务 + 问答探测
├── quiz/     ML 知识考卷 + 图片去重/重命名 + 文档校验
└── recipes/  SFT 数据集配方（历史，约 50 个）
```

## `ops/dedup/` —— 去重闸的四代演进（**这是本仓库最贵的资产**）

| 文件 | 版本 | 结果 | 说明 |
|---|---|---|---|
| `_gate_corpus.py` | v1 | 报 **0 对**（真值 75%） | MinHash 文档级 + **只读文件头 0.093%** |
| `_gate_corpus_v2.py` | v2 | 报 **0 对** | 64-token 块 + **固定步长**（相位敏感） |
| `_gate_corpus_v3.py` | v3 | 报 **0.51%** | 内容定址，但**实现 bug**（哈希回读原文找不到） |
| **`_gate_corpus_v4.py`** | **v4** | selftest **75.22%** ✅ / 但被 5/6 对抗探针骗过 | resurrection 洞只 `print` 不 `fail`；256-token 单一粒度 |
| `_build_corpus.py` | — | — | 建库入口（MinHash 前置，不过闸不写 manifest） |

**→ 完整复盘在 [`../论文素材-语料去重闸方法论.md`](../../docs/reports/论文素材-语料去重闸方法论.md) 第八节（五版失败的对照表）**

### 可复用的正面资产

| 文件 | 干什么 |
|---|---|
| `_dupcheck_v3.py` | 16-gram 内容定址跨集重复（**`step-1` 全窗口 + 按哈希值抽样**，不是位置步长） |
| `_recover_java.py` | 「派生减残差」的参考实现：从 `java_plus` 减掉 `code_plus` 覆盖部分，捞回 196M 独家 |
| `_dedup_en_v3.py` | **两遍扫描**（第一遍只收哈希 → `np.unique(return_index=True)` → 第二遍写）；**每篇补回 EOS**；`os.replace` 原子替换 |
| `_profile_internal_dedup.py` | profile 内去重：**按窗口新颖度整篇取舍**，保住结构与 EOS |
| `_paper_tex.py` | 从 arXiv `.tex`/`.bbl` 提取（**也是它证明了 `paper_tex` 是物理论文**） |
| `_dedup_and_trim.py` | 整源隔离 + 记录理由 |
| `_merge_v13.sh` | 多版本合并（**注意：`find_bins` 的优先顺序必须以最终去重版为准**，否则会混进去重前的分片） |
| `_pre_delete_check.sh` | **删任何东西前跑这个**：把 manifest 里的软链解析成物理路径，列出「绝对不能删」的目录 |

## 五条硬规矩（每条都是踩出来的）

1. **每篇必须补回 EOS**
   `_dedup_en.py` v1 因为不写回，产出 748M token 而 **EOS = 0**，8.4% 的语料没有文档边界。

2. **临时文件 → 断言 → `os.replace`**
   断言至少四条：`size == tok*2` / `EOS 个数 == 保留篇数` / `末 token == EOS` / `写出 token 数对账`。
   这套断言抓到过一个「每 11 篇只写 1 篇」的 bug，和一次「3 篇正文里出现 token id 1」。

3. **单进程串行，绝不同时写同一个文件**
   今晚因此把 `en_dedup.bin` 写坏过一次（`_de2.py` 被 OOM 杀在中途，`_de3.py` 同时在写）。

4. **删/移任何目录前，先查谁在软链它**
   `corpus-v13` 依赖 `corpus-clean` / `corpus-v10-t050` / `corpus-v11` / `corpus-v12` / **`corpus-v8`** / `zh-65k`。
   我删 `corpus-v9` 时没查依赖，**断了 `java_residual`**（后来从 v8 恢复，反而更好）

5. **不用 `pkill -f <关键词>`**
   脚本经 `bash -c` 执行时自身命令行含该模式 ⇒ **杀掉自己**。今晚撞了 **8 次**。
   绕法：关键词拆两段拼（`K1="_a"; K2="b"`），或按 PID 精确杀。

## `ops/train/`

| 文件 | 说明 |
|---|---|
| `_continue_train_ddp.py` | 预训练主脚本（DDP、`no_sync` +19% 吞吐、**去重闸在 `dist.init_process_group` 之前**、有界检查点） |
| `_monitor_v3.py` | 每 10 分钟自检 + 六项报警（NaN / loss 连涨 / 停药 / GPU<50% / 盘<10GB / eos=0） |
| `_show_ckpt*.py` | 检查点 metrics 可读化 |
| `_design_800m.py` | 800M dense 架构设计（**819,593,216**，`head_dim 128`；`docs/next-800m-moe.md` 里的 `head_dim 88` 已被取代） |

**⚠️ 训练侧的去重闸必须在 `dist.init_process_group` 之前。**
无卡模式下 NCCL 先崩（`ProcessGroupNCCL is only supported with GPUs`），闸根本没机会执行
—— 实测 exit 1 而不是 7。**一个需要 GPU 才能跑的闸，在最该拦人的场合（机器没开卡）是失效的。**

## `ops/corpus/`

含 `ssh_run.py`（远程执行工具）和 `_parallel_put/get.py`（4 连接并行，**8 连接会被对端拒**）。

## `ops/chat/`

`webchat.py` 是本地对话页（`http://127.0.0.1:8765`）。

**关键契约**：必须发 **`问：<问题>\n答：`** —— 模板是**客户端 JS 拼的**，发裸问题会立刻 EOS、输出空。
臂名用**页面上的短名**（`xlSFv4xl` / `r22L`），不是文件名（`sftXL-v4xl.pt`）。

## `ops/quiz/`

`_ml_quiz*.py` / `_work_quiz*.py` 是知识考卷（20 道 ML 题 × 5 个臂；30 字打工人哲学题）。

**结果**：500M 的 `M500L_S11` 和 `M500L_REPAIR` **0 / 19–20 题对**；
336M 的 `xlSFv4xl` 答对了「过拟合」和「注意力机制」的教科书原句；
250M 的臂在「打工人」那批上全胜（`r4c`「你不是我的老板，你是我最喜欢的人」）。

**→ 原话集在 [`../模型金句.md`](../../docs/reports/模型金句.md)**

---

## 环境红线（在 b1b 上跑任何东西之前先看这段）

| 项 | 事实 | 后果 |
|---|---|---|
| **CPU 配额** | **只有 0.5 核**（`cpu.cfs_quota_us=50000/100000`） | **`nproc=112` 和 `load average` 都是假的**。开 5 进程每个只拿 0.08 核 |
| **内存** | **cgroup v1，2 GiB**（`memory.limit_in_bytes`，`memory.max` 不存在） | 6 进程并行会 OOM kill |
| **解码速度** | ≈ 385 ktok/s（单进程） | 全量解码 8.9B = **4 小时** |
| **指纹速度** | **37.6 M tok/s**（只算哈希不解码） | 比解码快 **100 倍** |
| **磁盘** | 186 G，已用 135 G | 临时文件放 `/root/autodl-tmp/`，**别放 `/root`**（overlay 只有 30 GB，被挤爆过两次） |

**`np.asarray(arr, dtype=np.int64)` 会把 2 GB 的 bin 变成 8 GB** —— 一律保持 `uint16`。
**memmap 的页缓存算进 RSS，峰值 ≈ 文件大小** —— 用 `open().read(CH)` 分块，或每块 `posix_fadvise(DONTNEED)`。
**`seen: set[int]` 装 1000 万个 int 要 700 MB ⇒ OOM** —— 用两遍扫描 + `np.unique(return_index=True)`。

## 六、四断言只保证「文件内部自洽」，不保证「内容是对的」

**2026-10-25 实证**：一个重建脚本 flush() 漏了 batch.clear()，
同一批被重复编码 **≈520 遍**，写出 **545 MB / 272,635,335 token / 608,638 篇** 的垃圾文件。

**四断言在这个坏文件上全部通过：**

| 断言 | 为什么过 |
|---|---|
| size == tok*2 | 重复写 N 遍后字节数仍然自洽 |
| EOS 个数 == 保留篇数 | 每遍都补了 EOS，所以 EOS 也翻了 N 倍，比例不变 |
| 末 token == EOS | 最后一篇当然以 EOS 结尾 |
| token 对账 | 自洽 |

**另附一条四断言之外的机械校验（每次建库后跑）：**

```bash
find /root/autodl-tmp/corpus-v14 -type l | wc -l    # 应等于 0（全硬链）
```

**⇒ 必须额外加一条「与已知真值对账」：**

```python
assert 篇数 == 源 jsonl 行数 == 首次构建的保留数
assert token == 首次构建的值
```

**抓住那次错误的，正是「token == 第一次的值」。**

**推广**：任何重建 / 重跑，如果拿不出「与上次逐项对账」的证据，
就只能说「文件没坏」，不能说「数据对」。

## 七、语料文件用硬链接，不用软链接

**今晚软链断过两次：**
1. 删 corpus-v9 → 断了 java_residual（16.4M token 的字节消失）
2. 删 corpus-clean14 → 断了 5 个数学 profile（78.8M token）

**根因是架构性的**：corpus-vNN 里 63 个 profile 是软链，指向 corpus-clean /
v10-t050 / v11 / v12 这些**版本目录**。**任何一个被清理，都会断。**

**修法（2026-10-25 已执行）：换成硬链接。**

```bash
ln -f <真实文件> <corpus-v14/<profile>/<profile>.bin>
```

| | 软链接 | **硬链接** | 实体复制 |
|---|---|---|---|
| 占额外空间 | 否 | **否** | 是（10 GB） |
| 源目录删除后 | **断** | **不断**（数据只是少了一个名字） | 不断 |
| 跨文件系统 | 可以 | 不行 | 可以 |
| os.path.islink() | True | **False** | False |
| st_nlink | 1 | **> 1** | 1 |

**当前状态**：corpus-v14 = **63 硬链 + 5 实体 + 0 软链**，删任何源目录都不会断。

## 八、HF 现在走 Xet，snapshot_download 会 401

```text
cas-server.xethub.hf.co  →  401 Unauthorized
```

**绕法**：用 hf-mirror 直连 /resolve/main/ + **下载后 sha256 校验**。

```bash
HF_ENDPOINT=https://hf-mirror.com
curl -L /<repo>/resolve/main/<file> -o <file>
sha256sum <file>   # 必须与 HF 页面上的 LFS sha256 一致
```

**⚠️ HF_HOME 必须指向 /root/autodl-tmp/**（不是 /root）——
/root 的 overlay 只有 30 GB，**2026-10-25 因为 hf_cache 放在 /root 占了 15 GB，
把 overlay 撑到 96%（剩 1.3 GB），所有写 /root 的操作都开始失败。**

