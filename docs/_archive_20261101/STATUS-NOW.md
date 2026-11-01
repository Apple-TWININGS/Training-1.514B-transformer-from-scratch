# STATUS-NOW · 2026-10-27 10:30

> ⚠️ **本页停在 2026-10-28 06:00，是一份历史快照（按仓库约定不回溯改写）。别拿它当"现在的状态"。**
> 现行状态看这三处（2026-11-01）：
> - **评测/当前最佳臂**：`docs/eval/臂对照-20261031.md` —— 当前最佳 `arm11`，新卷 299 题 **19.7% 逐题 / 17.2% 维度等权**；
> - **1B**：**1.171B（d2048 / 23 层 / 16 头 / kv2 / 65k）**，002 单卡 20,319 tok/s、双卡 30,361 tok/s ⇒ 30B ≈ 11.4 天（`docs/gpu-training/1B-预训练.md` §零）；
> - **语料**：**v21 30.02B 配额 + 掩码**，质量掩码 35/35 完成、近重去重已做并重新配平（`docs/v21-配额与掩码-30B.md`）。
>
> 本页下面提到的 `corpus-v18`（21.65B）、`1B 架构 d1536/L32`、`35B/25B` 排期**全部已过期**。

> 新 Agent 读这一页就够开工（**但先读上面的 2026-11-01 提示**）。详细历史见 `HANDOVER.md`、`docs/history/SESSION-DIGEST-20261026.md`。

## 【2026-10-27 11:05 更新】corpus-v18 已定稿

`
corpus-v18   76 profile · 21,651,729,799 token（21.65B）
验收：账目 记==实 ✅ · 空 profile 0 · 账不符 0 · PASS
联合闸：PASS（最大 containment 0.1% = 注入探针）· 已打戳 dedup_checked=true
corpus-current → corpus-v18
残余率（1/64 抽样，1,012,104 篇）：est≥0.8 的对 523（intra 176 / cross 347）
        精确核 300 对 → 211 真 · 误判率 29.67% · 残余率 ≈0.036%
磁盘：186G 用 157G，剩 30G
`

**已删**：corpus-v14/v15/v16/v17、skypile_from_019、hf_cache_old、sig.npz（空间不够，数据都在 v18）
**未做**：内容清洗（HTML 0.573% / mojibake 0.054% / JSON 0.029% / PS 0.002%）、R3 窗口 200→32 token、containment 通道
**新增脚本**：ops/dedup/_residual2.py（残余率）、ops/corpus/_build_v18.py、_verify_corpus.py


## 一句话

**语料名义 21.844B（v17，76 profile）已达成 21B 目标；修掉去重估计量后保留 20.695B。但「已去重」这句话现在还不能写——残余率没测、内容清洗没做、同源没切。**

## 语料账

| 语料 | token | 状态 |
|---|---|---|
| `corpus-v16` | 15,337,845,166 | ✅ 过 5 轮闸（**但 R2 估计量当时是错的**） |
| `corpus-v17` | **21,844,108,672** | ✅ 硬链合并（v16 + worker skypile + math_web + math_web2） |
| └ skypile_worker | 5,607,252,828 | 4 片 md5 全对；开片截到 state 边界 793,983,755（末 token=EOS） |
| └ math_web / math_web2 | 450.0M / 429.0M | 新 |
| `math_arxiv`（proof-pile-2 arXiv_*） | 进行中（目标 800M） | ⚠️ 第一次选错文件（拿到 algebraic-stack），已改 `startswith("arXiv_")` 重跑 |
| math_numina（019 新跑的 400M） | — | ❌ **不并**：v16 已有同源 profile，并了等于制造 3.8 亿重复 |
| `corpus-current` | → corpus-v16 | ⚠️ **没切 v17**（v17 还没洗过） |

## 去重闸的真实状态（审计员 B 的结论，全部已复现）

| # | 问题 | 状态 |
|---|---|---|
| 1 | R2 估 J 用 `mean(mh[a]==mh[b])`（位置比较）→ `est≥0.85` 实际 = `J≳0.99` | ✅ **已修**（集合交集 + 草图去重 gram），R2 删量 188k→378k |
| 2 | R5 残余率**没实现** | ❌ 脚本写了（`ops/dedup/_residual.py`），Python dict 建 LSH 超时；**要换 numpy 带状哈希** |
| 3 | 40.2% 文档因 `ntok<64` 从未参检 | ✅ 改成 `ntok<47`（草图合法门槛） |
| 4 | 跨源同源：846 对 J≥0.8 里 **86% 是 `skypile_019 × za__/zn__`**（containment 0.999–1.000） | ❌ 未做，需 containment 通道 |
| 5 | 内容污染：HTML 0.573% / mojibake 0.054% / JSON 0.029% / PS 0.002% | ❌ 未做 |
| 6 | J 阈值对片段/加壳/截断盲：`J=c/(2−c)`，c≥0.889 才看得见 | ❌ 未做（需定长窗口 + containment 双通道） |

## 三路审计的结果

- **我**：全量数 EOS（不抽样）—— 15,336,849,793 token / 56,483,095 篇，**账实 73/73 完全一致，末 token 全 EOS**（24.8s）
- **A（成分）**：中文 **76.8%** / 英文 9.3% / 代码 8.2% / 数学 5.6%；域：网页 69.7%、代码 9.7%、数学 5.8%、小说 3.0%、学术 2.7%、百科 2.6%、对话 1.8%、**书籍 0.10%**
  - 报告：`D:\my_projects\_audit_a\report.md`（含每 profile 20 篇样本）
  - 硬伤：`skypile_019` 独占 36.3%；16.4% 是 <100 token 碎片；书籍 0.1%；中文数理 <0.1%；
    名字骗人：`md_news`=民国报纸 OCR、`md_book`=公众号软文、`dialogue` 不是对话、`camel_astro` 是 CAMEL-AI 代码库
- **B（对抗去重）**：报告 `D:\my_projects\_audit_b\AUDIT_B_REPORT.md`（405 行）
  - 关键：R2 估计量错（已修）、R5 没实现、40.2% 未参检、LSH 召回实测 71.4%、每 band 20 万硬截断、
    半篇重复 J=0.494 看不见、短文换壳全漏、小写化 J=0.121 漏、截断到 80% 看不见

## 下一步（按 B 的优先级）

1. `_residual.py` 的 LSH 换 numpy 带状哈希 → 真跑 1/64 残余率（约 10 分钟）
2. R2 灰带 0.70–0.90 逐对精确核（72 万对约 1 小时）
3. `skypile_019 × za/zn` 按 containment 切
4. HTML/mojibake/JSON/PS 内容清洗（解码扫描，约 1.5 小时）
5. 重建 **corpus-v18** → 联合闸 + 打戳 → 出最终配比表 → 才谈训练

## 机器

| env | 端口 | 现状 |
|---|---|---|
| `gpu.env.b1b`（= 控制台 **002 机**，容器 304c4b8481） | 20639 | **有卡**（A800 80G · **14 核** · 120 GiB · 磁盘 186G 剩 16G ⚠️ 紧） |
| `gpu.env.nma1b`（019 机） | 41577 | 无卡 · 1.6 核 · 1007 GB · 34G 空 |
| `gpu.env.4932`（= 控制台 049 机） | 45932 | 冷存储 |
| worker（DESKTOP-ICAH8VH） | — | 已关机，数据已全部拉回 |

**⚠️ b1b 只剩 16G**，重建 v18 前要先删 `corpus-v15`（11G，其数据都在 v14 名下）和 `/root/dedup5/sig.npz`（11G）。

**教训（值得进论文）**：0.5 核的容器连 sshd 都跑不动——无卡模式上传 0.42 MB/s，开卡后 **5.54 MB/s**（13 倍）。之前误判成“家宽上行只有 50KB/s”。

## 【2026-10-28 06:00】1B 开训倒计时（目标：后天）

### 语料
```
corpus-v18          21,651,729,799 token · 76 profile · 账实 100% · 已打戳
新料（待并 v19）     998,129,768 token
  math_arxiv        800,029,560（38,613 篇，arxiv/train 8 片）
  humanities_en     195,426,771（1,985 本 Gutenberg）
  book_cs             2,673,437（131 章教材 → 372 段）
合计                22,649,859,567 token（未去重）
```
**开训前必须做完**：新料签名 → 与 v18 交叉比对 → 重建 v19 → 联合闸 → 打戳。

### MMLU（已建立可信基线）
```
xlv5（336M）  14,042 题 · 24.94%（002）/ 25.01%（019）· 两机一致
字母分布      A 33.9% · D 28.3% · B 20.9% · C 16.9%  ← 系统性偏移，低于随机
关键修复      ① ckpt 是 32k 词表（eos_id 32000），必须用 docs/tok32k/zh32k.json
              ② config.block_size=1024，长 prompt 要截断
              ③ 打分用 A/B/C/D 四个续写的平均 logprob，不用生成
运行位置      019（A800，有卡）· evrepo=/root/autodl-tmp/evrepo
```

### 训练与部署
```
GGUF 五人（人感）   S16 · N336S2 · S10 · r31b · xlSFv3novel
MMLU 五人（聪明）   S11 · REPAIR · S8 · S10 · S12（S8/S10 疑混分）
1B 架构            d1536 / L32 / heads12 / kv2 / FFN5120 SwiGLU / RoPE / RMSNorm / QK-Norm / tied
                   实测 1,031,906,816 参数
```

### 未完成
1. 代码语料：starcoderdata 三试三 OOM（需"每进程 100M 字符"外循环）
2. open-web-math：755M 字符处进程死，需重启
3. E 盘：653 本有文字层（已抽 128）、1,129 本需 OCR（只挑中文教材）
4. 8 类人文/历史/地理/哲学下载：未启动
5. 排行榜 v3 新卷：50 题已写（ops/eval/bench_v3.jsonl），判分器已写，未跑
