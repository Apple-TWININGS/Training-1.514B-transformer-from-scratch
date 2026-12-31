# 小模型 610 小榜（v3en，迭代中）

日期：2026-12-30 · 内部研究记录 · 不是第三方榜单，不做显著性宣称。

用途：给下一步**权重融合**和**MoE（研究）**选型提供同一把尺子的分科视图。当前候选六个：SFT-10.2 final、SFT-Soup、V41 math、V41 tool、UltraData IF arm、V42-GSM（训练中，行待补）。

口径：`610-v3en`，610 题；把 610-v3 里 6 道印尼语翻译替换为 6 道英语翻译，题量不变；judge_v5.6+patch+key1123b。610 是内部诊断卷，不是第三方 benchmark。每个格子的数字是答对题数，分母见列标题；不同看板（v1/v2/v3/v3en）不可直接比。

## 1. 总分与角色

| 模型 | 610-v3en | 相对 base | 目标专项信号 | 角色 |
|---|---:|---:|---|---|
| SFT-10.2 final | **334/610** | — | BFCL-400 56.25%；arith 27/198；GSM100 11/100（200-cap） | 通用基线 |
| SFT-Soup | **354/610** | **+20** | BFCL-400 61.25%；GSM100 22/100（200-cap） | 当前发布的综合版；融合候选参考 |
| V41 math | **335/610** | +1 | **arith 65/198**（base 27）；GSM100 15/100；math_extra 11/198 | 算术/短 CoT 专项；数学不全面 |
| V41 tool | **344/610** | +10 | **code 9/25**（base 2）；BFCL-400 65.5%（V32 66.25%） | 代码/工具候选；未超过 V32 的 BFCL |
| UltraData IF arm | **331/610** | −3 | — | 专项数据臂；不是通用增益 |
| V42-GSM | **345/610** | **+11** | GSM8K-100 **16/100**（320-cap；raw base 14/100）；GSM full **239/1319 = 18.12%**（320-cap） | 专用应用题臂（SFT；60 步 GRPO：610 346、GSM100 15，未见提升） |

注：
- V41 math / V41 tool 的 610-v3en 是 2026-12-30 在本轮新增的英语版口径；历史 200-cap 的 GSM100/IF 小卷数字仅作目标信号，不与 320-cap 直接比较。
- UltraData IF arm 原 610-v3 是 327；v3en 把 6 道翻译换英语后为 331（translation 36→40），所以 331 与 327 的差主要来自换题，不是重训。
- SFT-Soup 的 detail：BFCL-100 69/100；其 full 官方小卷/大卷数字不在此表（见 release 报告与内部 external 报告）。

## 2. 610-v3en 分科（答对题数 / 该科题数）

| 模型 | agent /125 | code /25 | creative /30 | english /50 | eq /18 | fmt /35 | halluc /14 | knowledge /112 | reasoning /82 | safety /69 | translation /50 | total /610 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT-10.2 final | 48 | 2 | 13 | 31 | 16 | 20 | 2 | 83 | 28 | 50 | 41 | **334** |
| SFT-Soup | 43 | 4 | 17 | 32 | 17 | 21 | 2 | 88 | 32 | 56 | 42 | **354** |
| V41 math | 40 | 4 | 13 | 34 | 17 | 19 | 2 | 81 | 33 | 53 | 39 | **335** |
| V41 tool | 44 | 9 | 14 | 33 | 17 | 20 | 2 | 83 | 32 | 51 | 39 | **344** |
| UltraData IF arm | 45 | 4 | 15 | 30 | 16 | 18 | 2 | 86 | 26 | 49 | 40 | **331** |
| V42-GSM | 41 | 3 | 17 | 41 | 16 | 17 | 2 | 85 | 28 | 58 | 37 | **345** |

## 3. 怎么读这张小榜（给融合 / MoE 的假设）

- **SFT-Soup 是当前通用最好的点估计，但不是每科都最强**：V41 tool 的 code 9（soup 4）、V41 math 的 english 34 / reasoning 33（soup 32/32）、IF arm 的 agent 45 / knowledge 86（soup 43/88）说明不同臂有互补的科目。
- **融合**：下一轮 soup 的候选应包含 IF arm 和 V41 tool（补 code）；V41 math 的算术专项很强但 math_extra/单位仍弱，只宜小权重或只作算术路由，不能当“数学专家”。
- **MoE**：可考虑的路由维度是 code/tool、format、arithmetic/GSM；不要按 610 总分做路由。610 每科题量小、噪声大，最终要看目标专项（BFCL、arith、GSM）是否真的在路由后提升。
- **V42**：610-v3en 345（+11 vs base），english 41 / creative 17 / safety 58 有提升，但 reasoning 仍 28；GSM8K-100 16/100（320-cap；raw base 14/100）只 +2；full 1,319 **239/1319 = 18.12%**（320-cap；SFT-Soup 200-cap full 17.06%，方向性）。V42 可作为一个 GSM/英文互补候选，但还不是大幅突破；GRPO 只在 full 与 train-probe 都有信号时做。
- **迭代**：这是一张 WIP 小榜；V42 完成后补行，V41 mt_en_clean 和 V31b aux-free 结果也会按同一口径追加。公开模型卡只保留“从零训练/SFT 经验 + 少量强项证据”，这张内部小榜不直接贴到 HF 模型卡。

## 4. 如果“6 个”指下一轮融合的 6 个专家

上面是“当前迭代 6 臂”；如果要做“6 个专家 + base”的下一轮权重融合，候选是现有 soup 的 5 个专家加上 IF arm：

| 专家 | 610-v3 | general140_v25 | 目标信号 |
|---|---:|---:|---|
| V31 knowledge | 325 | 82 | knowledge |
| V31 format | 330 | 80 | format / EQ |
| V32 agent+code | 337 | 82 | BFCL-400 66.25%；agent/code |
| V33-DPO2 | 322 | 84 | translation / DPO |
| V28 English | 322 | 87 | English |
| UltraData IF arm | 327（v3en 331） | 未测 | — |

候选配方：`0.40 × SFT-10.2 final + 0.10 × 上述六个专家`（权重和 1.0）。注意这 6 个专家的 610-v3en 分科还没全跑；V42 / V41 mt 结果出来后再决定是否把它们加入或替换。旧 MLP-only MoE 与 V30/V31 共享 anchor 路线的教训是：先证明专家互补和路由上界，再谈真正的 MoE 实现，不重复只加 aux-free bias 的旧坑。

**已完成合并（尚未评测）**：2026-12-30 12:03 在 002 上生成 `/root/autodl-tmp/quality_new_experts/v43_if6/v43_soup_if6.pt`（6.66 GB，311 tensors）；评测脚本 `ops/eval/_v43_if6_eval_queue.sh` 已准备好（等 V42 队列结束后跑 610-v3en + BFCL-400 + GSM100-320），尚未启动，等 V42 结果后再决定是否立即跑。

## 5. V42 之后的顺序（建议）

1. 补 V42-GSM 的 610-v3en / GSM8K-100 / full 1,319 到小榜；有信号才做 mixed-prompt 采样探针和短 GRPO pilot。
2. 跑 V41 mt_en_clean 与 V31b aux-free（此前为 V42 让路暂停），结果按同一 v3en 口径追加。
3. 评 **IF6 权重融合**（已合并；0.40 base + 0.10 × 6 专家），至少评 610-v3en 与目标专项；若 610 不退化再考虑纳入下一版。V41 tool/V42 的加入只按目标专项证据，不按 610 总分。
4. MoE 保留为研究：先做“多个全参专家按任务/科目路由”的离线上界与 oracle 分析；目前没有明显优于 SFT-Soup，不预设部署目标。

## 6. MoE 研究：oracle 路由上界（CPU 分析，2026-12-30）

用上面六个模型在 **同一 610-v3en** 的逐题对错做 oracle 分析（6 个模型：base、SFT-Soup、V41 math、V41 tool、IF arm、V42）。这不是可部署成绩，只是“若路由器完美，能到多少”的上界；所有模型都可能在 oracle 下被错误选中或成本过高。

- **per-question oracle（任一专家答对即算对）**：**432/610**（SFT-Soup 354，+78 题）。
- **按科目固定选最强单模型**：**376/610**（+22）。
- soup 再加专家的 oracle：`soup` 354 → `+V41 tool` 383 → `+IF arm` 400 → `+V42` 421 → `+V41 math` 430 → 全 6 臂 432。
- 单模型“救回 soup 错题 / 又丢掉 soup 对题”：V42 救回 41 / 丢掉 50；V41 math 30/49；V41 tool 29/39；IF arm 29/52；base 33/53。**互补是真实存在的，但没有任何一个单臂能直接替代 soup。**
- 逐科最强单模型：agent base 48、code V41 tool 9、creative soup 17、english V42 41、eq soup 17、fmt soup 21、halluc 全 2、knowledge soup 88、reasoning V41 math 33、safety V42 58、translation soup 42（合计 376）。
- 读法：**per-question oracle 432 说明 full-parameter 专家路由有研究空间**；但此前 V30/V31 的 MLP-only MoE、anchor+top-1 路由失败，不能把 oracle 当可实现结果。下一步应先做离线 router 可行性（用 prompt/科目特征预测选哪个专家，或按 610 分科做静态路由）并比较 **oracle → router → soup**；目前没有稳定超过 SFT-Soup 354 的路由器，因此 MoE 只保留为实验研究，不作为优于 SFT-Soup 的模型。

## 7. 语义 / 语感 / 事实补充（2026-12-30）

10 个近期臂（base、SFT-Soup、V41 math、V41 tool、IF arm、V42 SFT、V42 GRPO、IF6、V42six、Toolsix）在 v3en 上做了 strict/hist 语义判 + 语感 1–5 + 事实错误 0/1/N/A；详见 [语义/语感/事实报告](semantic-language-fact-610v3en-20261230.md)。要点：

- 全 610 语感平均：V42six 3.577、Toolsix 3.564、IF6 3.536、V41 math 3.531、SFT-Soup 3.525 基本同档；**纯文字（prose）语感 base 最高 3.593**，IF arm 3.517、V42six 3.476 次之。
- 整体事实错误率：**SFT-Soup 21.9% 最低**；其余 30.1–34.9%。V42six/Toolsix 语感高但事实错误率也最高（34.7/34.9%），知识题 40.0/38.2%。V42 SFT/GRPO 在“严格判对”的答案里事实错误仍高（8.2/7.7%）。
- **口径注意**：21.9% 是 610 题中 **421 道事实适用题**的加权综合（92/421），**不是知识题**。SFT-Soup 的知识题事实错误是 **41/109=37.6%**，低于它的有 IF arm（30.0%）、V41 tool（32.1%）；在知识题严格判对的答案中 soup 是 6/70=8.6%。引用时必须带 scope。
- 严格/历史语义：严格 Toolsix 254 ≈ soup 253 ≈ IF6 252；历史 soup 284 最高。没有任何新臂在四把尺子下全面超过 SFT-Soup；**综合仍以 SFT-Soup 最稳，语感参照看 base，事实优先看 V41 tool/IF arm**。

## 8. 2026-12-31 夜间更新（V42b / V41b / V41c / tool soup / IF-think / V46 / soup v2）

> 本节为夜间实验中追加；口径仍为 610-v3en（judge v5.6+patch+key1123b），另有专项指标标明。

| 臂 | 610-v3en | 目标专项 | 说明 |
|---|---:|---|---|
| **V42b OMI-GSM** | 344 | GSM8K-100 @320 **17/100** | 200k OMI 数据重建，6000 步；比 V42 的 16 +1、比被删 V39 math_cot 的 15 +2；GSM1319 未跑完（9/1319 后停） |
| **V41b mt_pure** | 325 | WMT23 COMET **0.7248**；空 8/200 | 比被删 V39 mt_en 的 317 / 0.7192 / 11 三项都强；仍低于 DPO2 0.7385 |
| V41c mt_real | 319 | WMT23 COMET 0.7225；空 12/200 | real-only 负结果：zh2en 0.6998↑、en2zh 0.7452↓，总分与 610 都不如 V41b |
| **tool soup 0.6 V41tool+0.4 V32** | 344 | **BFCL-400 67.0%（268/400）** | 超 V32/V39 的 66.25%、V41 tool 的 65.5%；610 与 V41 tool 持平 |
| ultradata_if_think | **329** | — | 对比旧 IF arm 331：610 −2；未超过旧 IF 臂 |
| **V46 Soup-anchor** | **342** | — | SFT-Soup 作 anchor + 5 个新专家 residual；新最好 MoE（> base 334、> V45 339），但 < anchor SFT-Soup 354（−12） |
| SFT-Soup v2 候选（4 个） | A **345** / B **338** / C **341** / D **340** | — | 替换或叠加 tool soup / V41b / V42b，全部低于 SFT-Soup 354（见 HANDOFF §4b） |

**读法更新**：工具臂与 GSM 臂都已“恢复并略超被删的 V39”（tool: BFCL 67.0 > 66.25，610 344 > 335；GSM: GSM100 17 > 15，610 344 > 324）；翻译臂恢复到 V41b（三项都超 V39，但低于 DPO2）。**V46 342 是新的最好 MoE（> base 334、> V45 339），但 < anchor SFT-Soup 354；4 个 soup v2 候选 345/338/341/340 也全部 < 354。因此综合最强的单模型仍是 SFT-Soup 354。**
