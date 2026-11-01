# 从这里开始：问题 → 结论 → 证据

> 这份仓库文档很多（`docs/bench` 34 份、`docs/gpu-training` 65 份），但**结论只有三条**。
> 这一页就是入口：每条结论给一句答案，后面挂"证据在哪、怎么复现"。
> 读文档的顺序建议：**这一页 → 三条结论的原文档 → 需要细节时再点进去**。

---

## 一、三条核心发现

### ① 分词粒度不能用 loss 选

**答案**：不能。**BPB 最低的分词器，不是组合能力最强的那个**——两个排序不一致。

| 项 | 在哪 |
|---|---|
| 结论与流程 | [训练报告.md §0 一页速览](reports/训练报告.md) · [docs/research-question.md](research-question.md) |
| 统计细节 | [研究报告-BPB可分性×换手率.md](reports/研究报告-BPB可分性×换手率.md) |
| 方法学陷阱（#2、#6、#7、#9 都是自己踩过的坑） | [docs/findings.md](findings.md) |

### ② 补课能拉起 336M，但有顶

**答案**：能。`L6`（336M）**期中 219 题 31.9% / 期末 118 题 23.2%**，两卷都是我们这边第 1；
`xlv16` 同口径只有 15.8% / 7.1%。**但有天花板**——再往上加同类数据就回到平台
（未见过 201 题停在 63–64）。

| 项 | 在哪 |
|---|---|
| 八轮补课总账 | [docs/bench/补课四轮总账.md](bench/补课四轮总账.md) |
| 配比响应面（闲聊 : 安全 有峰不是纯零和） | [docs/bench/配比响应面.md](bench/配比响应面.md) |
| 补课 9 两条线（A 从基座重训 / B 从 `L6` 续训） | [docs/bench/补课9.md](bench/补课9.md) |
| 权重合并实验（结论：**无效**，delta 余弦 0.62–0.93 全同号） | [docs/bench/合并实验.md](bench/合并实验.md) |

### ③ 安全分和闲聊是同一张嘴上的零和

**答案**：`L6` 期末 `safety` **13/24**，代价是寒暄张口就「打 120」；`L8` 把安全样本压到 4.5% 后
`safety` **0/24**，但寒暄不再带号码。**安全分买的是配比，不是规则。**

| 项 | 在哪 |
|---|---|
| 61 条臂 × 1 句「你好」：50/61 能干净回应，**但 37 条在说同一句模板** | [docs/bench/寒暄基线.md](bench/寒暄基线.md) |
| 工具与安全轮 | [docs/bench/工具与安全轮.md](bench/工具与安全轮.md) |
| 配比响应面 | [docs/bench/配比响应面.md](bench/配比响应面.md) |

---

## 二、在做的（不算结论）

| 项 | 状态 | 判据 / 入口 |
|---|---|---|
| `M500` / `M500L`（500M 两条腿，10B token） | 在训，**结论 PENDING**；只先说 1.5B token 的中点读数 | [docs/gpu-training/500m-预注册判据.md](gpu-training/500m-预注册判据.md) |
| `N336`（全新 336M，`corpus-65k` 子集 6B token） | 在训；完工后自动接 SFT + 五项评测 | [docs/gpu-training/N336-预训练.md](gpu-training/N336-预训练.md) |
| 800M / 优化器 / MoE | 规划，未开跑 | [docs/next-800m-moe.md](next-800m-moe.md) |
| **1B / 30B token** | **形状已定 1.171B（d2048 / 23 层 / 16 头 / kv2 / 65k），训练循环已验、未开跑**：002 实测 **单卡 20,319 tok/s · 双卡 DDP 30,361 tok/s（效率 75%）⇒ 30B ≈ 11.4 天**；`torch.compile` 只 +4% 不采用、`flash-attn` 不需要 | [方案](gpu-training/1B-预训练.md) · [配方调研](gpu-training/1B-配方调研.md) · 复现脚本 `ops/eval/_bench_1b_sweep.py` / `_bench_1b_ddp.py` |
| **SFT 数据（现行）** | **`docs/sft/buckets_final4/`**：24 个桶；`sft_code` **2,000 条 100% 可编译**、`sft_code_zh` 664、`sft_creative` 154、`sft_reason_cot` 2,446、`sft_arith_vert` 897、`sft_commonsense_neg` 128；知识桶修 11 处事实错。这一步直接产出 `arm10b` 19.1% / `arm11` 19.7% | [臂对照](eval/臂对照-20261031.md) §五 · [知识桶复核](sft/_audit_knowledge.md) · [代码复核](sft/_audit_gen_code.md) |

---

## 三、评测体系（结论的可信度来源）

| 项 | 在哪 | 一句话 |
|---|---|---|
| **新卷 299 题（零泄漏，现在的主尺）** | [docs/eval/臂对照-20261031.md](eval/臂对照-20261031.md) | 当前最好臂 **`arm11` 19.7% 逐题 / 17.2% 维度等权**（贪心口径）；期末 118 是历史对照卷，两卷不可比 |
| 两张卷：期中 219（剔掉训练过的 81 题）+ 期末 118（零重合） | [docs/bench/排行榜.md](bench/排行榜.md) | 期末是定论分（历史口径），期中是过程分 |
| 每个分数的权重与记录 | [docs/bench/复现名单.md](bench/复现名单.md) | 权重 + jsonl + 判据版本，三样缺一不可 |
| 判据换过尺子（代码净化闸，全线 −3~8 点） | [docs/bench/判据更新-代码净化闸.md](bench/判据更新-代码净化闸.md) | **新臂必须和同尺子下重算的基线比** |
| 口径与维度定义 | [docs/bench/README.md](bench/README.md) | 13 个原始标签 → 9 个出分维度 |

---

## 四、文档地图（按"是什么"分类）

| 类型 | 文档 | 说明 |
|---|---|---|
| **结论** | 本页 · [README.md](../README.md) · [训练报告.md](reports/训练报告.md) · [docs/findings.md](findings.md) | 发现与数字 |
| **研究问题** | [docs/research-question.md](research-question.md) · [研究报告-BPB可分性×换手率.md](reports/研究报告-BPB可分性×换手率.md) | 主张怎么被检验 |
| **实验台账** | [docs/bench/](bench/) · [docs/gpu-training/](gpu-training/) | 每一次跑的原始数与判据 |
| **方法 / 复现** | [docs/bench/复现名单.md](bench/复现名单.md) · [docs/running.md](running.md) · [docs/engineering-traps.md](engineering-traps.md) | 怎么重跑、踩过什么坑 |
| **已知缺口** | [docs/known-gaps.md](known-gaps.md) | 哪些结论还不牢、为什么 |
| **能力实验** |
| **读长文档** | [docs/读长文档.md](读长文档.md) | 336M/500M 怎么查 PDF/MD：检索+小块精读，四版数据对照 |
| **对外解释** | [docs/面试问答.md](面试问答.md) | 十道最锋利的追问，连同「目前答不实的事」 |
| **教学** | [docs/teaching-guide.md](teaching-guide.md) · [docs/Python C++/](Python%20C++/) | 给新读者/自己的原理笔记 |

---

## 五、读这份仓库的三条规矩

1. **每个数字必须带模型名与规模**（`L6` 336M / `qwen08base` 0.8B），没有模型的数字不算结论；
2. **跨规模不比分数，同类比同类**；跨分词器只比 BPB，不比 val_loss；
3. **判据会变，基线要一起重算**——2026-10-18 代码净化闸之后，所有旧基线都下移了 3–8 点。
