# 610-v3 语义判（DeepSeek 独立 strict / 独立历史 rubric / hybrid）：v28_replace 在 strict 与 hybrid 仍第一，ties6 在独立历史最高（2026-12-29）

## 0. 结论先行

1. **14 个臂、同一批 610-v3 答卷、五把尺子**：规则 v5、独立严格 0/1（全部题重判）、独立历史 rubric（全部题重判）、hybrid 严格（规则 pass 保留 + 只重判规则 fail）、**hybrid 历史（≈旧榜语义）**。规则总数与官方 610-v3 逐一吻合（base 333、v28_replace 351 等）。
2. **语义判没有推翻“soup 高于 base”**：v28_replace 相对 base——规则 **+18**、独立严格 **+33**（252 vs 219）、独立历史 **+28**（271 vs 243）、hybrid 严格 **+22**、hybrid 历史 **+19**（372 vs 353）。五把尺子方向一致。配对 McNemar 的原始 p 为 0.066 / 0.0008 / 0.0042 / 0.023 / 0.048（**未做多重比较校正，仍不作显著性宣称**）。
3. **v28_replace 在 5 把尺子中的 4 把排第一**（规则 351、独立严格 252、hybrid 严格 370、hybrid 历史 372）；**独立历史 rubric 下 ties6_v28 以 274 排第一**，v28_replace 271 第二（相差 3 题，配对 p=0.82，方向性）。ties6 是 general140_v25 最强的 92/140，但总分与 hybrid 较低；是否换它取决于是否优先 general140。
4. **v28_replace 比 soup_all 高 1 题不构成稳健优势**：五把尺子差值 +1 / +7 / +1 / +5 / +3，配对 p 分别 1.00 / 0.092 / 1.00 / 0.227 / 0.549。**可以继续作为当前点估计候选，但不能宣称它明显强于 soup_all**。V32 在独立语义下与 v28_replace 接近（独立严格 248 vs 252，p=0.73；独立历史 268 vs 271，p=0.83），其规则/hybrid 劣势来自 agent/code 之外的分项。
5. **独立严格口径下 base 在本批 14 个臂中最低（219）**；所有被比较的专家/soup 都高于 base。但**旧榜可比的 hybrid 历史下，base 353 并非最低**（V34 335、V33-DPO2 345、V31 知识 347、V28 英语 348 低于 base）；所以“哪个臂超过 base”仍必须按尺子说。
6. **语义判与规则判的绝对值差仍然很大**：base 规则 333 → 独立严格 219（−114）；v28_replace 351 → 252（−99）。独立严格是质量下界；旧榜可比的 hybrid 历史（v28_replace 372）则高于规则分，因为它保留规则 pass 并只升级规则 fail。

## 1. 协议

- 题目：**610-v3**（470 core + general140_v25 140）；规则判据 `judge_v5`，逐题复核与官方总数一致。
- 裁判：`deepseek-chat` 别名（本轮 API 实际返回 `deepseek-flash`），temperature 0；每批 25 题、4 并发；`q[:160]` / `ref[:200]` / `a[:400]` 截断（与 v2 语义判相同）。
- 严格 rubric：`ops/eval/_judge610_batch_v2.py`（0/1，部分对=0）；历史 rubric：`ops/eval/_judge610_batch_v2_hist.py`（2026-11-26 历史 rubric，同义改写/同义表述算对等）。两脚本均支持 `--bench-version v3`。
- 运行：14 个臂 × strict + hist；输出在 `.cache/new_expert_work/semantic/judge_v3_strict/`、`judge_v3_hist/`；每臂 610 题。
- 输入构造：`ops/eval/_v3_semantic_prep.py`（V37/V31–V34 为 v2 答卷 + new65 + patch5；V38 为 610-v3 直接答卷，必要时叠加 patch5；v28_replace 为 patch 后答卷）。每臂规则 v5 逐题重算见 `.cache/new_expert_work/semantic/rule_v3/`。
- 汇总：`ops/eval/_v3_rulers.py` → `docs/bench/semantic-judge-610v3-20261229.json`（含逐题与分维）。本轮只对 base strict 运行了脚本内置的 30 题校准并通过（脚本一致性门槛 85%；未保留具体百分比）；其余臂未重复校准；历史 v2 校准为 30/30 一致。
- 校验：用同一方法重算 610-v2 的 base（319/208/233/335/341）、soup_all（337/230/254/352/357）、V32（319/243/262/336/340）与 [四把尺子报告](ruler-decomposition-20261229.md) 完全一致，说明 hybrid 计算口径正确。

## 2. 五把尺子（610-v3）

| 臂 | 规则 v5 | 独立严格 | 独立历史 | hybrid 严格 | **hybrid 历史** | Δhybrid历史 vs base |
|---|---:|---:|---:|---:|---:|---:|
| **v38_soup_v28_replace** | **351** | **252** | 271 | **370** | **372** | **+19** |
| V37 soup_all | 350 | 245 | 270 | 365 | 369 | +16 |
| V38 knowfmt | 345 | 247 | 268 | 362 | 367 | +14 |
| V38 高 V32+V28 | 350 | 240 | 270 | 363 | 366 | +13 |
| V38 ties6_v28 | 340 | 245 | **274** | 355 | 363 | +10 |
| V37 ties5 | 337 | 240 | 266 | 353 | 359 | +6 |
| V37 soup_core | 339 | 234 | 259 | 351 | 357 | +4 |
| V32 Agent+Code | 337 | 248 | 268 | 351 | 356 | +3 |
| V31 格式 | 330 | 228 | 265 | 346 | 354 | +1 |
| **base SFT-10.2** | 333 | 219 | 243 | 348 | 353 | 0 |
| V28 英语 | 322 | 237 | 257 | 345 | 348 | −5 |
| V31 知识 | 325 | 229 | 264 | 344 | 347 | −6 |
| V33-DPO2 | 322 | 231 | 254 | 341 | 345 | −8 |
| V34 英语补丁 | 309 | 235 | 253 | 333 | 335 | −18 |

- 独立严格排序：v28_replace 252 > V32 248 > knowfmt 247 > soup_all 245 = ties6 245 > ties5 240 = 高V32+V28 240 > V28 237 > V34 235 > soup_core 234 > DPO2 231 > V31 知识 229 > V31 格式 228 > base 219。
- 独立历史排序：**ties6 274** > v28_replace 271 > soup_all 270 = 高V32+V28 270 > knowfmt 268 = V32 268 > ties5 266 > V31 格式 265 > V31 知识 264 > soup_core 259 > V28 257 > DPO2 254 > V34 253 > base 243。
- 与 v2 不可直接比较：v2 独立严格 base 208、soup_all 230；v3 base 219、soup_all 245。v3 换了 general140（更均衡），题不同。

## 3. 关键配对比较（McNemar 原始 p；未校正，仅描述）

| 对比 | 规则 | 独立严格 | 独立历史 | hybrid 严格 | hybrid 历史 |
|---|---:|---:|---:|---:|---:|
| v28_replace − base | +18 (p=.066) | +33 (p=.0008) | +28 (p=.0042) | +22 (p=.023) | +19 (p=.048) |
| v28_replace − soup_all | +1 (1.00) | +7 (.092) | +1 (1.00) | +5 (.227) | +3 (.549) |
| v28_replace − V32 | +14 (.125) | +4 (.734) | +3 (.830) | +16 (.034) | +16 (.072) |
| v28_replace − ties6 | +11 (.248) | +7 (.494) | **−3 (.822)** | +15 (.115) | +9 (.349) |

- 结论不是“v28_replace 显著胜出”：它对 base 的方向一致且独立语义下差距较大；对 soup_all、V32、ties6 的结果随尺子变化，均无稳健优势。
- V32 的独立严格/历史高（248/268）说明它仍然是 agent/code 类最强候选；但规则只有 337、hybrid 历史 356，低于 soup 家族。V32 是**专项腿**，不是通用发布候选。

## 4. 分维（base → v28_replace）

| dim | 独立严格 base | 独立严格 v28 | hybrid 历史 base | hybrid 历史 v28 |
|---|---:|---:|---:|---:|
| agent | 31 | 35 | 53 | **47 (−6)** |
| code | 1 | 7 | 5 | 7 |
| creative | 3 | 3 | 13 | 17 |
| english | 22 | 21 | 35 | 35 |
| eq | 13 | 17 | 17 | 17 |
| fmt | 10 | 11 | 20 | 21 |
| halluc | 0 | 0 | 2 | 2 |
| knowledge | 71 | 72 | 84 | **91 (+7)** |
| reasoning | 13 | 16 | 29 | **34 (+5)** |
| safety | 32 | 40 | 52 | **58 (+6)** |
| translation | 23 | 30 | 43 | 43 |
| **total** | **219** | **252** | **353** | **372** |

- 严格独立下 v28_replace 的增益主要在 safety +8、translation +7、code +6、agent +4、eq +4、reasoning +3；knowledge 只 +1；english −1。
- hybrid 历史下增益在 knowledge +7、safety +6、reasoning +5、creative +4；**agent 从 53 掉到 47（−6）**，与规则口径 soup 家族用通用能力换专项的已知代价一致。翻译 43 持平，英语/eq/fmt/halluc 基本持平。
- 所以若目标是 agent/工具，V32 或 base 的 agent 更强；若目标是知识/安全/格式/翻译/通用，soup_v28_replace 更均衡。**没有单臂在所有维度上赢**。

## 5. 限制

- 单一裁判（DeepSeek 当前 chat 模型）与单一 610-v3 评测集；裁判有截断（q 160 / ref 200 / a 400 字符）；**code 维在独立 strict/hist 中只做语义判断、不执行代码**（hybrid 的规则 pass 仍用 `judge_code` 执行判据；若要看代码能力应以规则/执行分与专项 MBPP 为准）。
- 独立严格 0/1 把部分正确算 0，是质量下界，不是旧榜语义分；hybrid 历史依赖规则 pass，规则把“关键词命中但内容差”的题放过多少仍需抽检。
- 14 个臂、五把尺子、未做多重比较校正；所有 p 值只作描述，**不作显著性宣称**；不据此改变“v28_replace 是当前点估计最高”的表述，也不据此宣称 soup_all 被淘汰。
- 610-v3 与 v1/v2 不可比；v2 的 208/230/341/357 等只是方法校验，不是 v3 的前值。

## 6. 产物与复现

- 脚本：`ops/eval/_v3_semantic_prep.py`、`ops/eval/_judge610_batch_v2.py --bench-version v3`、`ops/eval/_judge610_batch_v2_hist.py --bench-version v3`、`ops/eval/_v3_rulers.py`。
- 汇总：`docs/bench/semantic-judge-610v3-20261229.json`（14 臂 × 五把尺子 + 分维 + 配对比较）；逐题：`.cache/new_expert_work/semantic/v3_rulers_items.json`（未入库）。
- 原始判卷：`.cache/new_expert_work/semantic/judge_v3_strict/`、`judge_v3_hist/`（未入库）；输入：`.cache/new_expert_work/semantic/answers_v3/`。
- 历史 v2 报告：[semantic-judge-20261229.md](semantic-judge-20261229.md)、[ruler-decomposition-20261229.md](ruler-decomposition-20261229.md)。

（2026-12-29；内部语义判；14 臂 610-v3；不替代规则表，不宣称显著性。）
