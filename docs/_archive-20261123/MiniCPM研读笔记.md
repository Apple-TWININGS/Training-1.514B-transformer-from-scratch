# MiniCPM 系列研读笔记：有什么值得我们学

> 2026-11-05。对象：MiniCPM（arXiv 2404.06395）、MiniCPM4（arXiv 2506.07900）。
> 只记录**可落地到我们这套 1.5B / 45B token 项目**的结论，不做综述。
> 配置原始文件见 `docs/reference/minicpm/config_*.json`。

## 一、先看架构：我们和 MiniCPM-1B 参数量几乎一样，形状完全不同

| 模型 | 总参数 | d | **L** | heads | **kv** | **FFN 倍数** | 词表 | 上下文 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **我们（现行）** | 1.514B | 2304 | **28** | 16 | 4 | **2.22×** | 65,536 | 4,096 |
| **MiniCPM-1B** | 1.473B | 1536 | **52** | 24 | 8 | 2.50× | 73,440 | 4,096 |
| MiniCPM-2B | 3.01B | 2304 | 40 | 36 | **36（全 MHA）** | 2.50× | 122,753 | 4,096 |
| MiniCPM3-4B | 5.05B | 2560 | **62** | 40 | 40 | 2.50× | 73,448 | **32,768** |
| MiniCPM4-0.5B | 0.51B | 1024 | 24 | 16 | **2（8:1）** | **4.00×** | 73,448 | **32,768** |
| MiniCPM4-8B | 8.19B | 4096 | 32 | 32 | **2（16:1）** | **4.00×** | 73,448 | 32,768 |

（参数量按 Llama 公式用各自 `config.json` 现算，脚本 `dl_minicpm.py`）

### 1.1 他们偏「深窄」，我们偏「浅宽」

同一参数量下 **L=52 vs 我们的 28**，差近一倍。

**为什么深窄更划算**：固定参数量时，
- attention 参数 ∝ $d^2 L$，MLP 参数 ∝ $d \cdot I \cdot L$
- 推理 FLOPs 里 attention 部分 ∝ $d \cdot L$（每 token），MLP 部分 ∝ $d \cdot I \cdot L$
- 加深（L↑、d↓）时，序列相关的计算（attention）占比下降，同参数下推理更省

**但要付的代价**：深网络的梯度传播更难、并行度更低（层间串行）、
激活内存随 L 线性涨。

**对我们的判断**：如果重来一次，$d{=}1792, L{=}40$ 左右可能比现在的 $d{=}2304, L{=}28$ 更优。
但现在改架构意味着 45B 训练要重新走一遍冒烟 + 一致性测试，
**不值得为边际收益推翻已锁定的配置**。记录在此供下一版参考。

> **2026-11-05 补充：深窄方案已正式否决**，三条实测依据：
> ① 同名参数量下参数会变成 **1.531B**（不是 1.514B）；
> ② 激活显存 **73.5 GB**（我们 67.7 GB/卡已接近 80 GB 上限）；
> ③ 我们自己的 bench（299 题主尺 + `bench_logic` 16 题）**测不出 1–3% 的差异**，
>    而这正是深窄理论上的收益量级。
> 因此 `d=2304 / L=28 / h=16 / kv=4 / hidden=5120 / max_seq=4096` **锁死**；
> 1.22B（1,220,666,368）与 1.363B（1,363,237,888）只作为架构对比表的候选行。

### 1.2 MiniCPM4 的两个端侧取舍，与我们场景不同

| 选择 | MiniCPM4 | 我们不适用 |
|---|---|---|
| FFN 倍数 2.5× → **4.0×** | MLP 承载更多参数，推理时算子更规整 | 训练时激活显存涨，我们 67.7GB 已经很紧 |
| GQA 压到 **kv=2**（8:1 / 16:1）| KV cache 缩到 1/8，端侧吃香 | 我们的 KV cache 本来就不是瓶颈（8K 上下文才 0.53 GB）|

**MiniCPM4 是给手机端设计的**，我们目标是笔记本 + 内网服务，
KV cache 从 0.53 GB 压到 0.13 GB 对我们没意义，而 FFN 4× 会让我们 OOM。

**结论：这两个取舍不学。**

### 1.3 词表：他们 73,448，我们 65,536

差 12%。他们 4 代全部用 73,448（MiniCPM-2B 用 122,753 是个例外）。
更大词表 = 更短序列 = 更省 attention，但 embedding 参数更大。

我们 65,536 的 embedding 是 $65536 \times 2304 = 151$M，
若提到 73,448 会变成 169M（+18M）。**收益不明确，不动。**

---

## 二、最值得学的一条：WSD 让「试数据配比」变便宜

MiniCPM 论文摘要里这句话是关键：

> For data scaling, we introduce a Warmup-Stable-Decay (WSD) learning rate scheduler,
> **conducive to continuous training and domain adaptation** … With WSD LRS, we are now
> able to efficiently study data-model scaling law **without extensive retraining**
> experiments on both axes.

### 2.1 原理

WSD 把一个训练分成三段：

```
warmup (2k 步) → stable (恒 LR，占 75%) → decay (LR 线性降到 0，占 7%)
```

**关键性质：stable 阶段的任意 checkpoint 都是一个合格的「分支点」。**

因为 stable 阶段 LR 恒定，模型在参数空间里「漂移但不收敛」——
你可以从任何一个 stable checkpoint 出发，接一段**很短的 decay**，
就得到一个「如果继续训到终点」的合格模型。

### 2.2 对我们的价值：配比实验成本从 100% 降到 7%

我们现在做「改动配比 → 看效果」必须**从头训**（一次 ¥3,857 / 14.6 天）。
用 WSD 的正确做法：

```
第 1 次：训 stable 到 93% 预算（约 13.6 天 / ¥3,588）
         → 存一个 stable checkpoint S

之后每次实验：
  从 S 分叉 → 各训 2.1B token 的 decay 段（约 1 天 / ¥250）
  → 得到「不同配比下最终会收敛到哪」的对比

测 N 个配比的总成本 = 13.6 天 + N × 1 天
                 = 而不是 N × 14.6 天
```

**N=5 个配比：¥3,588 + 5×¥250 = ¥4,838，而不是 ¥19,285。省 75%。**

### 2.3 我们的现状

`config-1_5b.yaml` 已经有 WSD（`stages: 0.75,0.93`），但**我们没用它的分支能力**——
每次实验还是从头训。这是白白浪费。

**建议**：30B 主训练分两段跑，
- 先跑到 93%（存 `ckpt_stable.pt`）
- 然后在 stable 上做配比扫描
- 最后用选定配比跑 decay

⚠️ 前提：`_train_1b_v2.py` 要支持「从指定 checkpoint 续训并切换配比」。
现在的 `--resume` 逻辑需要确认能否改 `mix`。

---

## 三、Model wind tunnel：我们已经在做，但不够系统

MiniCPM 的另一个方法论是 **model wind tunnel（小模型试验场）**：
用小模型（0.1B–1B）跑大量超参组合，把最优配置外推到大模型。

> we employ extensive model wind tunnel experiments for stable and optimal scaling

我们的 500M arms 就是同思路，但**缺两件事**：

| 缺什么 | 他们的做法 | 我们的现状 |
|---|---|---|
| **超参扫描的系统性** | 网格化跑 lr / batch / warmup 的交互 | 东一枪西一枪（arm6/7/8/11 各不同 lr）|
| **外推的可信度检验** | 在小模型上验证「排序是否保持」 | 没做过「500M 上的最优 lr 在 1.5B 上还最优吗」的检验 |

**建议**：下一轮 arm 实验明确设计成「lr × warmup 的小网格」，
并在 1.5B 冒烟时验证排序是否保持。这是花钱买「外推可信度」，
比零散试 lr 更有价值。

---

## 四、MiniCPM4 的四个工程点（按对我们相关性排序）

| 点 | 内容 | 对我们 |
|---|---|---|
| **InfLLM v2** | 可训练的**稀疏注意力**，同时加速 prefill 和 decode | 🟡 **中等相关**——我们 8K 扩展阶段会遇到 attention 成为瓶颈（seq 8192 时 attention 占 ~45%），但仍不值得为此改架构 |
| **UltraClean** | 预训练数据过滤 + 生成策略 | 🟢 **高相关**——我们四层去重 + 六维打分思路一致，可对照其判据 |
| **ModelTunnel v2** | 两阶段预训练策略搜索 | 🟡 与 model wind tunnel 同一家族 |
| **BitCPM** | 三值量化 LLM（data-efficient）| 🟢 **高相关**——我们要求「量化只做演示」，若能做到 1.58-bit 那演示会更从容 |
| **chunk-wise rollout** | 负载均衡的 RL 采样 | 🔴 无关（我们还没上 RL）|

### 4.1 必须正视的一个数字：**8T token**

MiniCPM4 摘要明确写：

> These datasets enable satisfactory model performance to be achieved using
> **just 8 trillion training tokens**.

「just 8T」——他们的语境里 8T 已经算省了。而我们 30B 是它的 **1/266**。

这和我在 PAPER 局限性里写的一致：**30B token 拿不到涌现推理能力**。
MiniCPM4 用 8T 换来的端侧推理能力，不是 30B 能复现的。

**这个数字应该写进我们对外的预期管理里。**

---

## 五、可落地的三条建议（按性价比排序）

### 建议 1（立刻做）：把 WSD 的分支能力用起来

- 成本：改训练器支持「从 stable ckpt 续训 + 换 mix」，约半天工作量
- 收益：配比实验从「每次 ¥3,857」降到「每次 ¥250」，**省 75%**
- 风险：低（WSD 本身已在用，只是增加断点续训的灵活性）

### 建议 2（下一轮）：把 arm 实验做成超参网格，并检验外推

- 成本：一轮 500M 实验约 ¥250–500
- 收益：让「小模型试出的结论能否外推到大模型」有数据支撑，
  否则所有 arm 实验的结论都只是「在 500M 上成立」
- 风险：低

### 建议 3（记录，暂不改）：深窄架构是更优解

- 同参数下 $L{=}40\text{–}52$、$d{=}1536\text{–}1792$ 可能优于我们的 $L{=}28, d{=}2304$
- 但推翻已锁定架构的代价（重跑测试、重做冒烟、重估显存）**大于边际收益**
- **留给下一版 2B 或 3B 时用**

---

## 六、明确不学的

| 不学 | 理由 |
|---|---|
| FFN 4× 膨胀 | 激活显存吃紧（我们 67.7 GB / 80 GB）|
| GQA 压到 kv=2 | KV cache 不是我们瓶颈 |
| 122,753 词表 | embedding 参数涨 87%，收益不明 |
| InfLLM v2 稀疏注意力 | 需要改架构 + 重训，8K 阶段收益不抵成本 |
| batch 内 chunk-wise RL | 我们还没到 RL 阶段 |

---

## 附：原始数据位置

```
docs/reference/minicpm/
  config_MiniCPM-1B-sft.json      1536/52/24kv8/3860
  config_MiniCPM-2B-sft.json      2304/40/36kv36/5760
  config_MiniCPM3-4B.json         2560/62/40kv40/6400/32K ctx
  config_MiniCPM4-0.5B.json       1024/24/16kv2/4096/32K ctx
  config_MiniCPM4-8B.json         4096/32/32kv2/16384/32K ctx
  minicpm-2404.06395.abstract.txt
  minicpm4-2506.07900.abstract.txt
```
