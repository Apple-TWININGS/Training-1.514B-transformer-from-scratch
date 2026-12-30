# 为什么 V42-GSM 没有做出正结果：与公开 1.5B GSM8K 配方对照（2026-12-30）

Status: 复盘/研究笔记。结论不是“GRPO 一定无效”，而是：**我们的基座、GSM 数据配比和训练预算与公开正结果不在一个量级；V42 的当前证据不足以支持继续沿同一配方加码。** 本报告不改写 V42 结果，也不把 60 步 pilot 当作对 GRPO 的终审。

## 1. 一句话结论

公开的 1.5B GSM8K 正结果，几乎都是在一个**本来就会做 GSM8K**的强预训练基座上，先做大规模 GSM 风格 SFT，再用长程 RL 拔高。我们是从零训练、只有 45.8B token 的 raw base，GSM8K-100 只有 **14/100**；V42 SFT 后 **16/100**，训练集上 pass@1 也只有 **16.3%**。**这不是“再多训几轮 GRPO”能补上的差距**；下一步应先补基座数学能力和 GSM 分布的数据，而不是继续调 V42 的 RL 超参。

## 2. 我们的 V42-GSM 到底是多少

所有 GSM 数字都标明 max-new 口径；100 题和 full 1,319 不可混用。

| Arm | GSM8K-100 | GSM8K full 1,319 | 说明 |
|---|---:|---:|---|
| raw base（V42 队列，320-cap） | **14/100** | 未跑 | 起点 |
| SFT-10.2（320-cap） | **11/100** | 未跑 | 历史 200-cap 也是 11/100 |
| SFT-Soup（320-cap） | **22/100** | 225/1319（200-cap） | 当前综合最强单模型 |
| V42 SFT（320-cap） | **16/100** | **239/1319 = 18.12%** | 同 cap 下比 raw base +2，但低于 SFT-Soup 6 题 |
| V42 SFT（200-cap 复评） | **17/100** | 未跑 | 对 SFT-Soup 的 22 仍低 |
| V42 GRPO 60 步（320-cap） | **15/100** | 不跑 full | 610 346 vs SFT 345，基本持平 |

注意：报告早期写过“V42 full 239 > SFT-Soup 225”，但两者 **320-cap vs 200-cap** 不同；在**同题、同 320-cap 的 GSM8K-100** 上，SFT-Soup 22 > V42 16。因此 full 的 +14 不能单独当作 V42 超过 SFT-Soup 的证据。要严格比较，必须补 SFT-Soup full@320（尚未跑）。

## 3. 我们自己的诊断证据

### 3.1 不是“把训练集背下来了”，而是连训练集都没学会

V42 训练后在 512 个 **GSM8K-EN train** prompt 上采样 G=8（temp 0.9, top-p 0.95, max-new 320）：

- all_correct **4**、all_wrong **253**、mixed **255**（any@8 = **50.6%**）
- 512 题的平均 pass@1 只有 **16.28%**；mixed 子集 pass@1 为 **31.1%**。
- 训练数据已经了约 **2.93 epoch**（4,000 步 × 4,097 位置 / 5.59M mix token），但仍然有 49.4% 的训练题 8 次采样全错。

这说明**不是“过拟合训练集导致测试低”**；更像是 1.5B-from-scratch 的数学基座容量/训练量不足，SFT 的 token loss 可以下降，但“完整地解对一道题”仍然学不会。继续在这一状态下加 RL，正样本组很少，reward 信号有限。

### 3.2 V42 的数据压在竞赛数学上，GSM 英语题占比太低

V42 GSM mix：32,292 行 / 5.59M token（domain 18,659 / 4.02M，replay 13,633 / 1.56M）；答案 token 共 3.90M。

| 来源 | 行 | 答案 token | 答案 token 份额 |
|---|---:|---:|---:|
| UltraData Math think | 9,686 | 2.06M | **52.7%** |
| GSM8K EN train | 7,473 | 0.56M | **14.4%** |
| GSM8K CN train | 1,500 | 0.12M | 3.2% |
| replay（13,633 行） | 13,633 | 1.16M | 29.7% |

`ultradata_math_think` 的内容是 MATH/竞赛风格的英文题（概率、几何、代数、组合、长推导、`\boxed{}`），例如圆的几何概率、7×7 网格染色、函数方程，不是 GSM8K 的多步小学应用题。它在 V42 里占答案 token 的 52.7%，而真正的 GSM8K EN 只有 14.4%。这会导致模型学到“竞赛数学推理风格”而非“GSM 应用题解题格式和模式”，也解释为什么 610 reasoning 没有提升（V42 SFT reasoning 28 = base 28）。

此外，V42 的损失是 token-level SFT；Math think 的答案很长，占用大量 token，但每题的“解题能力”信号不一定强。GSM8K EN 仅 0.56M 答案 token，7,473 题在 2.93 epoch 中每题的曝光仍有限。

### 3.3 格式不是主因

V42 SFT GSM8K-100 的 84 道错题里，66 道包含 `####`；full 的 1,080 道错题里，820 道包含 `####`；只有 12/132 道错题的 gold 数字出现在输出任意位置。所以错误主要是算错/推理错，不是“答案算对但抽取不到”。我们已经把 prompt 统一成 `问：...\n答：`，训练/评测一致；格式不是决定性的原因。

## 4. 公开的正结果是什么条件

### 4.1 基座已经不是“从零 45.8B token”的模型

| 公开项目 | 起点 | 起点 GSM8K | 方法 | 结果 |
|---|---|---:|---|---:|
| [NotHotTryHard/math-post-training](https://github.com/NotHotTryHard/math-post-training) | **Qwen2.5-1.5B Base** | **64.14** | 296K OpenMathInstruct-2 SFT（1 epoch，LoRA r32，约 7.5h A100）→ DAPO（KL=1e-3，约 6.9h） | SFT **75.66** → DAPO **79.38** greedy / 85.29 SC@8 |
| [DrEternity/gsm8k-post-training](https://github.com/DrEternity/gsm8k-post-training) | **Qwen2.5-1.5B Base** | **65.3**（zero-shot）/ 70.6（CoT） | 67K OpenMathInstruct-2 augmented_gsm8k SFT（188 min）→ 2,779 题过滤后 GRPO/DAPO（12.5h，group 16，5 epochs） | SFT **71.3** → GRPO **78.2** greedy / **80.0** SC@8 |

关键读法：

- **SFT 数据量**：67K–296K 道高质量 GSM 风格 CoT；我们只有 18,659 行 domain（其中 GSM EN 7,473 行）。
- **SFT 时间**：约 188 分钟–7.5 小时；我们 V42 SFT 约 1 小时。
- **RL**：DrEternity 用 5 epochs × 2,779 题、group 16、约 12.5 小时；我们只跑了 **60 步、4 prompts/step、group 8、255 个 mixed prompt**，约 14 分钟。**完全不是一个规模的实验**。
- **DrEternity 自己写得很直白**：在 65% 的强基座上，67K SFT 只从 70.6→71.3（+0.7）；主要提升来自 12.5h 的 GRPO。也就是说，**强基座 + 大规模 SFT + 长程 RL** 是配套的，不能拆开看。

### 4.2 弱模型的自举/RL 不一定冷启动成功

[AdaSTaR (NeurIPS 2025)](https://arxiv.org/html/2505.16322v2) 的附录明确观察到：**Llama 3.2 3B 在 GSM8K 上无法通过 STaR 自举提升**，因此主实验改用 Qwen 2.5 3B；作者还指出 cold-start STaR 并不总能工作，更好的预训练/指令基座（或先做 SFT）是前提。我们的 raw base 只有 14% GSM8K，SFT 后 16%，比这里失败的 3B 自举条件更弱；用 60 步 GRPO 期待出现“RL 解锁推理”并不现实。

### 4.3 数据配比/质量本身就是学术问题

- **MetaMath（ICLR 2024）**：用 question bootstrapping + answer augmentation 构造约 395K 的 MetaMathQA，在 1–10B 模型上 GSM8K/MATH 达到当时 SOTA。它靠的是**大规模、与 GSM/MATH 同分布的数据增广**，不是只把原始 7.5K GSM8K 多训几遍。
- **Math-Shepherd（ACL 2024）**：过程奖励模型（PRM）给每一步打分；需要额外自动构造过程监督和 RL。我们目前只有结果奖励，没有 PRM。
- **OpenMathInstruct-2** 的 `augmented_gsm8k` 子集本身就是 GSM8K 的扩增/CoT 化数据；DrEternity 和 NotHotTryHard 都直接用这个子集，而不是原始 GSM8K train。
- **“Limits of Difficulty Scaling”** 等工作指出难样本对 SLM 的收益可能递减，需要按模型能力和难度筛选数据；我们的 Math think 里有相当多高于 GSM 难度的竞赛题，比例又占到 52.7% 答案 token，方向可能反了。
- **“What Standard Evaluation Misses in Small-Model RLVR”**（30 次 Countdown 训练）显示：小模型 RLVR 的方差很大，部分 GSM8K“提升”主要来自格式；因此更要把评测做扎实（我们的格式误差已排除，但这也意味着剩下的提升更难）。

## 5. 为什么我们做不到他们那样：五个层次

1. **基座数学能力**：45.8B token 的 from-scratch 1.5B 与 Qwen2.5-1.5B（万亿 token 级预训练、GSM8K 64%）不在同一水平。数学推理能力主要来自预训练和基座规模，SFT 更多是激活和格式化；弱基座很难通过几小时 SFT 补齐。
2. **GSM 数据分布**：V42 只有 14.4% 的答案 token 是 GSM8K EN，52.7% 是竞赛 Math think；缺少 GSM8K 风格的数据增广（MetaMath/OpenMathInstruct-2 量级），也缺少按难度筛选。正确的数据配方应反过来：**GSM8K 扩增为主、竞赛数学为辅**。
3. **训练预算**：V42 SFT 4,000 步 / 5.59M token mix / 约 1 小时；公开配方 67K–296K 题、1.9–7.5 小时 SFT，再加 6.9–12.5 小时 RL。我们的 SFT 只看到 16.4M token positions，远低于把一个 1.5B 模型的 GSM 能力从 14% 拉到 70% 所需的量。
4. **RL 规模与信号**：我们只做了 60 步、255 个 mixed prompt、group 8；强基座配方是 group 16、2,779 题、5 epochs、12.5 小时。更重要的是，V42 训练集 pass@1 只有 16.3%，组内正样本少、方差大；在这种状态下把 RL 加长，收益和稳定性都没有保证。
5. **评测口径**：100 题子集噪声大；V42 full 239 与 SFT-Soup full 225 的 cap 不同（320 vs 200），不能直接比较。**同 320-cap 的 100 题上 SFT-Soup 22 > V42 16**；因此 V42 目前不能称为 GSM 正结果。下一步应统一 full 1,319 @320（并把 SFT-Soup @320 补齐）后再谈排名。

## 6. 如果继续：应该改什么，而不是继续改什么

### 6.1 不要先做的

- 不要在 V42 当前 SFT 上继续加 GRPO 步数/换 DAPO clip，期待从 16% 跳到 30%+；训练集 pass@1 16.3% 说明问题在基座/数据，不在 clip。
- 不要继续用 Math think 52.7% 的配方再加步数；分布不对，更多步只会更强化竞赛数学风格。
- 不要把 60 步 GRPO 的负结果写成“GRPO 对小模型无效”；它只说明这个状态/规模下的 60 步 pilot 没有收益。

### 6.2 三个可执行方向（按价值/成本）

1. **V42b：GSM 对齐的数据重建（最便宜，优先）**
   - 用 OpenMathInstruct-2 的 `augmented_gsm8k`（或 MetaMathQA）替换/大幅增加 Math think；目标 50K–100K+ GSM 风格 CoT，答案 token 的 GSM 份额 >50%；Math think 降到 <10%（或只保留短、易、GSM 附近的题）。
   - 数据量至少比现在大 4–10 倍；先做 1 epoch，监控训练集 pass@1（应明显高于 16%，否则是欠拟合而不是过拟合）。
   - 评测：GSM8K full 1,319 @320 + GSM8K-100 @320；同时训练集 512 题 pass@1/any@8，判断是 capacity 还是 data 问题。
2. **V42c：数学 CPT（更根本，成本高）**
   - 在 raw base 上继续预训练数学/英文语料（而不是直接 SFT），再走 V42b；我们的 45.8B token base 是最大瓶颈。
   - 对照实验：在 Qwen2.5-1.5B Base 上跑同样的 V42 mix，如果它不降太多/能提升，说明数据没致命问题，主要是基座；这会是最干净的归因实验，但会引入外部基座，需单独标注。
3. **V42d：更长程 RL（只在 V42b SFT 有正信号后）**
   - 先做 G=8 采样，保留 0<pass<G 的可学习题；若要模仿强基座配方，至少 group 16、1k+ prompts、数百到数千步，并比较 DAPO/Dr.GRPO；评测 SC@8/16。
   - 但以当前 16% pass@1，优先补 SFT/基座，RL 不是第一杠杆。

### 6.3 评测协议建议

- 主报 **GSM8K full 1,319 @320**；100 题只作快速监控。
- 所有比较模型用同一 max-new；SFT-Soup @320 full 尚未跑，需要补。
- 报训练集 pass@1/any@8（独立于测试集），以区分“没学”与“过拟合”。
- 610-v3en 只作通用监控，不作为 GSM 成败门槛。

## 7. 和当前主线的结论

- V42-GSM 目前是**负结果**，但原因不是“GRPO 这个算法不行”，而是 **from-scratch 1.5B（45.8B 预训练 token）的数学基座 + 14.4% GSM 答案 token 的 SFT mix + 1 小时预算**，无法复制强基座 1.5B 的 70–80% 结果。
- 这不否定 V42 的唯一正信号：raw base → V42 SFT 的 610-v3en 从 334 到 **345**（主要是 english/creative/safety），以及 GSM100 14→16；但它不是 GSM 专家。
- 如果继续，**先做 V42b 数据重建 + 训练集 pass@1 诊断；考虑数学 CPT；最后才是长程 GRPO。**
- 参考链接：[NotHotTryHard/math-post-training](https://github.com/NotHotTryHard/math-post-training)、[DrEternity/gsm8k-post-training](https://github.com/DrEternity/gsm8k-post-training)、[AdaSTaR](https://arxiv.org/html/2505.16322v2)、[MetaMath](https://proceedings.iclr.cc/paper_files/paper/2024/file/c400474e8a36d0812fdee52739288b12-Paper-Conference.pdf)、[Math-Shepherd](https://aclanthology.org/2024.acl-long.510.pdf)、[OpenMathInstruct-2](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2)。
