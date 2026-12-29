# V37：专家组合路线——权重合并（soup / TIES）与全参专家切换上界（2026-12-29）

日期：2026-12-29（内部实验；V37 是零训练的组合实验）

## 0. 结论先行

1. **新版 1.5B 全参专家的权重合并有效**（与 2026-11 的 250M/336M 旧实验结论相反）。`soup_all` = 0.40×base + 0.12×（V31 知识 / V31 格式 / V32 Agent+代码 / V33-DPO2 翻译 / V34 英语补丁）：**610-v2 337**（v5 规则；base 319、此前单臂最高 V29-MLP 329、V32 319）；**hybrid 历史 357（最高）**、独立历史 254（V32/ties5 262 最高）、**独立严格语义 230**（base 208、V32 243 最高）。`soup_core` = 0.50×base + 1/6×（V31 知识 / V31 格式 / V32 Agent+代码）：**326**（规则 v5）/ 325（v6）/ 346（hybrid）/ 250（独立历史）/ **226**（独立严格）。`ties5`（TIES v2，trim 0.2）：**321**（v5）/ 323（v6）/ 345（hybrid）/ 262（独立历史）/ **227**（独立严格）——**规则/hybrid 下低于 soup_all，与“余弦全正、TIES 无符号冲突可治”的预期一致**。→ **soup_all 是规则与 hybrid 历史的新最高；独立严格下第二（230，仅次于 V32 的 243）；独立历史下第三（254，V32/ties5 262）**。
2. **delta 余弦全正（0.533–0.976），没有符号冲突**：翻译/英语 0.976（几乎同方向）、格式/英语 0.856、知识/格式 0.672、agent 与知识 0.533；delta 范数：翻译 11.9、英语 12.1、格式 9.3、知识 7.4、agent 6.4。→ 合并安全，但 TIES 本来主要靠符号冲突获利（旧 250M/336M 已证）；TIES 结果见 §2。
3. **全参专家切换（oracle 上界）仍显著高于任何单模型**：用每维真实标签选最佳臂，规则 v5 上界 **367**（37 臂）/ 6 个全参专家 **358**；独立严格语义上界 **280**（37 臂）/ 6 个全参专家 **267**。对比：soup_all 337/230、V32 243 独立严格、base 319/208。→ **切换路线有 +24（独立严格）/ +39（规则）的 oracle 空间**，但需要路由器/任务识别；权重合并是“单模型即可拿到的部分”。
4. **路线建议（回答“LoRA-attention 专家还是全参专家切换、权重合并如何”）**：
   - **单模型部署优先级：权重合并（soup）**——零训练、已有 337 规则 / 357 hybrid / 230 独立严格；下一步做权重搜索（加 V32/V28/V29-MLP 或调 0.12→0.15，或 task arithmetic/TIES），目标≥ V32 的 243 独立严格。
   - **多模型/路由可行时：全参专家切换**——oracle 358（v5）/267（独立严格），比 soup 高；先做基于题目/任务分类的路由器（或规则路由），但 610 的 dim 标签在真实场景不一定可得。
   - **LoRA-attention 专家不是首选**：单 LoRA-attention 旧证据为负（V23c 610-v2 313 < base 319、HardBench 26/90、六套小卷 43/144 < 46；V26 from-base MLP+LoRA 296）；且权重合并已经见效，无需先训 adapter 路由。
5. **重要修正（四把尺子）**：610-v2 相对 v1 换了 140 道题（旧 domain 知识题 base **84/140（60.0%）**、general140 **69/140（49.3%）**，正好解释 base 334→319）；general140 = 推理 65（算术应用 20、逻辑推理 20、代码阅读 15、应用题 10）+ 常识 25 + 格式 20 + 安全 15 + 英语 8 + 翻译 7。规则 v5/v6 下 V31–V36 单臂没有超过 base，但 **V37 soup_all 337/333 已超过**；hybrid 历史（旧榜可比）soup_all 357 > base 341、V32 340≈base；独立历史 rubric 全题重判 base 233、V32/ties5 262、soup_all 254；独立严格 0/1 全题重判 base 208、V32 243、soup_all 230。→ **“谁最好”随口径变：规则/hybrid 是 soup_all，独立严格与独立历史是 V32（或 ties5）；V32 的 +35 只在独立严格口径成立；soup_all 在所有口径都 ≥ base。** 以后规则 + hybrid（旧榜可比）+ 独立语义 + 专项四套并列；详见 [四把尺子](ruler-decomposition-20261229.md)。

## 1. 候选与做法

- 所有臂从同一 raw 233k base、同一架构、同一 V27-2x 配方全参 SFT（6.05GB fp32 ckpt）；`meta.arch_cfg` 相同。
- `ops/eval/_soup_merge.py`：按权重平均绝对权重（只平均浮点张量；meta 取第一个 ckpt）。
- `ops/eval/_ties_merge_v2.py`：任务向量 Δ=θ−base，trim 20% + 符号选举 + 加权平均，θ=base+Δ_merged（注意 v2 修正了 v1 对绝对权重 trim 的 bug）。
- `ops/eval/_delta_cosine.py`：逐张量累积任务向量点积/范数，311 个张量、5 个专家。

| 候选 | 构成 | 权重 | 方法 |
|---|---|---|---|
| **soup_all** | base + V31 知识 + V31 格式 + V32 Agent+代码 + V33-DPO2 + V34 英语补丁 | 0.40 / 0.12 / 0.12 / 0.12 / 0.12 / 0.12 | 绝对权重 soup |
| **soup_core** | base + V31 知识 + V31 格式 + V32 Agent+代码 | 0.50 / 1/6 / 1/6 / 1/6 | 绝对权重 soup |
| **ties5** | 5 个任务向量（知识/格式/Agent 代码/翻译/英语补丁） | 各 0.2、trim 0.2 | TIES v2 |

## 2. 结果

| 模型 | 规则 v5 | 规则 v6 | 独立严格（0/1） | probes_v26 | 科目卷 | 备注 |
|---|---:|---:|---:|---:|---:|---|
| base SFT-10.2 | 319 | 314 | 208 | 219 | 25 | 基线 |
| V29-MLP（旧诊断最高） | 329 | 326 | 230 | 231 | — | 非全参单臂 |
| V32 Agent+Code（独立严格单臂最高） | 319 | 317 | **243** | 220 | — | 独立严格第一 |
| **V37 soup_all** | **337** | **333** | **230** | **226** | **23** | 规则/hybrid 最高；独立严格第二 |
| **V37 soup_core** | **326** | **325** | **226** | **225** | **24** | 规则 +7 vs base；独立严格 +18 |
| **V37 ties5**（TIES v2，trim 0.2） | 321 | 323 | 227 | 215 | 21 | 规则/hybrid 低于 soup；TIES 无符号冲突 |

- **另两把尺子（同批答卷；详见 [四把尺子](ruler-decomposition-20261229.md)）**：hybrid 历史（旧榜协议：规则 pass 保留 + 只重判规则 fail）base **341**、soup_all **357**、V29-MLP **352**、soup_core **346**、ties5 **345**、V32 **340**；独立历史 rubric 全题重判 base **233**、V32/ties5 **262**、soup_all **254**、soup_core **250**。
- **soup_all 610 分维（v5）**：agent 42、code 5、creative 17、english 26、eq **18**、fmt 21、halluc 2、knowledge **88**、reasoning **40**、safety 49、translation 29。对比 base：agent −6、code +3、creative +4、english +2、eq +2、fmt +1、knowledge +5、reasoning +3、translation +1、safety +3；**不是靠单维，而是多项 +1~+5**。
- **soup_all probes 226/600**（base 219、V29-MLP 231）：arith 6、logic 31、english 40、codetool 41、story 51、safety 57。科目卷 23/76（reasoning 8、english 15）。
- **soup_core 610 分维（v5）**：agent 44、code 6、creative 14、english 26、eq 17、fmt 18、halluc 2、knowledge 88、reasoning 39、safety 44、translation 28；probes **225/600**（arith 5、logic 30、english 40、codetool 40、story 52、safety 58）、suite **24/76**（reasoning 9、english 15）。
- **ties5 610 分维（v5）**：agent 38、code 6、creative 15、english 27、eq 15、fmt 17、halluc 2、knowledge **90**、reasoning 35、safety 51、translation 25；probes **215/600**（arith 3、logic 30、english 42、codetool 40、story 37、safety 63）、suite **21/76**（reasoning 8、english 13）。→ knowledge 90 是 TIES 的亮点，但总分/语义都低于 soup。
- **独立严格语义分维**（soup_all：agent 38、code 6、creative 4、english 19、eq 15、fmt 10、halluc 0、knowledge 69、reasoning 13、safety 35、translation 21；base：32/1/2/19/14/9/0/71/13/30/17；V32：40/8/2/22/17/10/0/73/17/36/18）→ **soup_all 提升 agent/code/creative/eq/fmt/translation/safety，knowledge/reasoning 未提升**；soup_core 语义 226（base+18）。

## 3. 任务向量余弦（合并安全性）

| | 知识 | 格式 | Agent 代码 | 翻译 | 英语补丁 |
|---|---:|---:|---:|---:|---:|
| 知识 | 1.000 | 0.672 | 0.533 | 0.756 | 0.769 |
| 格式 | | 1.000 | 0.691 | 0.843 | 0.856 |
| Agent 代码 | | | 1.000 | 0.691 | 0.699 |
| 翻译 | | | | 1.000 | **0.976** |
| 英语补丁 | | | | | 1.000 |

- 全部正余弦、无符号冲突 → 合并不会互相抵消，soup 可行；TIES 的收益只来自符号冲突，这里天然缺席（与旧 250M/336M 0.62–0.93 的结论一致）。实测 TIES5：规则 321 vs soup_all 337 / soup_core 326（v6 323 vs 333/325）；hybrid 345 vs 357/346；独立严格 227 vs 230/226；但独立历史 262 vs 254/250，TIES 在该口径反而最高。总体规则/hybrid/独立严格下 soup 更好，**TIES 不作为主路线**。
- 翻译/英语补丁 0.976 几乎是同一方向（两者都基于英语/翻译数据），所以同时入选有冗余；下一个 soup 可以二选一或降权。
- Agent 代码与其他 0.53–0.70，是最独立的方向；包含 V32 的 soup 更可能有互补性。

## 4. 全参专家切换的 oracle 上界

| 候选专家集合 | 规则 v5 上界 | 独立严格上界 |
|---|---:|---:|
| 全部臂（37 规则 / 37 独立严格） | 367 | 280 |
| base + V31 知识 + V31 格式 + V32 Agent+代码 + V33-DPO2 + V34 英语补丁（6 个全参） | **358** | **267** |
| base + V31 知识 + V31 格式 + V32 Agent+代码（4 个全参） | 350 | 253 |
| base + V31 知识 + V31 格式（3 个全参） | 344 | — |
| base + V32 + soup_all | — | 248 |

- 语义 picks（6 专家）：agent/code/eq/knowledge→V32；creative/english→V31 知识；fmt→V31 格式；reasoning/safety→V34；translation→V33-DPO2；halluc 全是 0。
- **oracle 是“已知真实维度标签”的上界，不是可实现分数**；真实路由器要从 prompt 推断任务，且可能误判。但 358/267 说明**专家切换仍有显著空间**，比继续单模型堆数据更值得试路由器。

## 5. 决策与下一步

1. **单模型优先 soup**：soup_all 337/333/357/254/230（规则/hybrid 最高；独立严格第二）、soup_core 326/325/346/250/226、TIES 321/323/345/262/227；成本只是读 6 个 ckpt 做加权平均（约 2 分钟）。TIES 不优于 soup → 不做 TIES 主路线。下一步：① 把 V32 权重从 0.12 提到 0.15–0.20、英语补丁与翻译二选一（余弦 0.976 冗余）；② 加入 V28/V29-MLP（语义 230）做 base 替代；③ task arithmetic λ 扫描（0.3/0.5）与 TIES trim 扫描；④ 用规则 + hybrid + 独立语义 + 专项四套尺子选型。
2. **切换**：先做“任务/维度分类器 → 选专家”的轻量路由器（oracle 358/267 是上限）；若路由器能达到 oracle 的 70-80%，切换会比 soup 更强。
3. **LoRA-attention 专家**：暂缓；旧单臂证据负（V23c/V26），且 soup 已验证无需训练即可组合；只有需要“共享 backbone + 多 adapter”部署时才值得再试。
4. **四把尺子不可少**：规则 610、hybrid 历史（旧榜可比）、独立历史 rubric、独立严格 0/1 在小模型上差 70–110 分且排序不同（base 规则 319 / hybrid 341 / 独立历史 233 / 独立严格 208；V32 319/340/262/243；soup_all 337/357/254/230）；最终选型必须四套并列，并加专项（WMT23/COMET、工具执行、HardBench、math_extra）。
5. **对数学/逻辑**：V35/V36 仍不改结论（math_extra 18/198；logic 300 2.0%），但独立严格语义下 V35 223（+15）、V36 205（−3）——V35 的“总分语义更高”不能掩盖其数学专项失败。

## 6. 文件

- 合并/评测：`/root/autodl-tmp/quality_new_experts/v37_merge/{v37_soup_all,v37_soup_core,v37_ties5}.pt`（及 .step? 无）；`/root/autodl-tmp/eval/board/v37_*_610v2*`、`probes_v26/v37_*.json`、`/root/autodl-tmp/eval/v37_*_suite.json`。
- 脚本：`ops/sft/_pipeline_v37_merge.sh`、`ops/eval/_soup_merge.py`、`ops/eval/_ties_merge_v2.py`、`ops/eval/_delta_cosine.py`；日志 `/root/_dl/v37_merge.log`、`v37_*_merge.log`、`v37_delta_cosine.log`。
- 旧负结果：[合并实验.md](合并实验.md)（250M/336M）；本次 delta 余弦 `.cache/new_expert_work/v33/v37_delta_cosine.json`。
- 语义判：`ops/eval/_judge610_batch_v2.py`、[semantic judge](semantic-judge-20261229.md)、`docs/bench/semantic-judge-20261229.json`。

（2026-12-29；内部实验；V37 已完成；四口径分数见 [四把尺子](ruler-decomposition-20261229.md)。）
