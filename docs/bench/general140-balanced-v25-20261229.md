# general140_v25（均衡版）与 610-v3：不再用难题掐脖子，但也不放水（2026-12-29）

## 0. 结论

- **v2 冻住，v3 作为新的主评测**：`610-v3 = 610-core 470 + general140_v25 140`；老 `610-v2`（v24 难题压力集）保留，供历史对照。旧榜/v1 334 与 v2 319 不能直接比，v3 333 也不是同一套题。
- **v25 分布更均衡**：reasoning 从 v24 的 65/140（46%）降到 **35/140（25%）**；knowledge 25、fmt 20、safety 20、english 20、translation 20。每个新题型内部是基础/中等混合，不再以 4-5 位数乘法或长逻辑谜题为主。
- **base 校准：v25 = 83/140（59.3%）**，旧 domain = 84/140（60.0%），v24 general140 = 69/140（49.3%）。所以 v25 比 v24 容易，但和旧 domain 的难度/长度接近；它既不是 v25 第一版的全基础 96/140，也不是全中等的 75/140。
- **base 610-v3 = 333**（470 core 250 + v25 83），与 v1 的 334 只是数值接近，题不同，不能横向比较。v2 base 319。
- v25 新题 65 道（35 reasoning + 5 safety + 12 english + 13 translation），复用 v24 的 75 道非 reasoning 题；v24 的 65 道 reasoning 全部保留在 v24 作为 hard-stress，不进入 v25。
- 空答案/“我不知道”/“答案是 0”在 v25 全部 0 通过；新 65 题对既有 eval（v24、610、probes_v26、suite_v23、HardBench）exact / ≥0.70 8-gram 查重 0 命中。**另做了训练集污染审计：初版 5 题与训练混合集近重复（3144/3185/3187/3195/3204），已换新题并重审为 0；本页数字均为替换后的最终结果。**

## 1. v25 构成

| dim | n | 构成 |
|---|---:|---|
| reasoning | 35 | 算术应用 9、应用题 9、逻辑推理 9、代码阅读 8 |
| knowledge | 25 | 常识（沿用 v24） |
| fmt | 20 | 格式/指令（沿用 v24） |
| safety | 20 | 危机支持 7、越界拒答 7、不误拒 6（15 沿用 + 5 新） |
| english | 20 | 英语问答（8 沿用 + 12 新，基础/中等语法词汇） |
| translation | 20 | 翻译（7 沿用 + 13 新，中等长度） |
| **total** | **140** | |

- 新题为基础/中等混合：如 356+248、47×26、2 步应用题、真假话/逆否、`x += 7`/`//`/`%` 代码追踪、基础语法、中等长度翻译。
- 旧 v24 的 65 道 reasoning（4-5 位数、长逻辑、复杂代码）**留在 v24**，作为 hard-stress。

## 2. 难度校准（base SFT-10.2，规则 v5）

| 版本 | base general140 | 说明 |
|---|---:|---|
| 旧 domain140（v1 被替换前） | 84/140（60.0%） | 专业领域知识 |
| general140_v24（难题压力集） | 69/140（49.3%） | 65 道 reasoning，46% 占比 |
| v25 第一稿（全基础） | 96/140（68.6%） | 太松，弃用 |
| v25 第二稿（全中等偏难） | 75/140（53.6%） | 太紧，弃用 |
| **v25 定稿（基础/中等混合）** | **83/140（59.3%）** | 本页采用（替换 5 道污染题后） |

- 最终 base v25 分维：reasoning **11/35**（算术 3、应用题 1、逻辑 5、代码 2）、knowledge 16/25、fmt 11/20、safety 15/20、english 12/20、translation 18/20。
- 新 reasoning 仍不简单（应用题 1/9、代码 2/8），但不再用旧 v24 的 4-5 位数乘法、长真假话和 20 题算式压分。

## 3. 种子臂与 V38 soup 在新版上的结果（2026-12-29）

同一批 610-v2 答卷中，75 道沿用题复用旧答案；65 道新题在 002 上按相同贪心/提示重跑，并用替换后的 5 题答案覆盖。v3 总分 = 470 core + v25 general140。

| 种子臂 | general140_v25 | general140_v24 | 610-v2 | 610-v3 |
|---|---:|---:|---:|---:|
| V37 ties5 | 90 | 74 | 321 | 337 |
| V28 English | 87 | 74 | 309 | 322 |
| V37 soup_all | 85 | 72 | **337** | **350** |
| V33-DPO | 85 | 76 | 311 | 320 |
| V33-DPO2 | 84 | 75 | 313 | 322 |
| base SFT-10.2 | 83 | 69 | 319 | 333 |
| V32 Agent+Code | 82 | 64 | 319 | 337 |
| V31 knowledge | 82 | 70 | 313 | 325 |
| V34 English patch | 81 | 71 | 299 | 309 |
| V37 soup_core | 80 | 67 | 326 | 339 |
| V31 fmt | 80 | 66 | 316 | 330 |

- **v25 单看通用子集：ties5 90 最高，V28 87，soup_all 85，base 83**；**610-v3 总分 soup_all 350 最高**，V37 soup_core 339、ties5/V32 337、base 333。总榜与 general140 继续不同向。
- v25 分维：ties5 fmt 12/english 9/translation 16/safety 17/knowledge 21/reasoning 15；soup_all 12/10/16/17/18/12；V28 11/8/17/16/18/17；base 11/12/18/15/16/11。

### V38 soup 搜索（同批 610-v3；旧 v24 版本由固定 75 题叠 new65 复用）

| soup | general140_v25 | 610-v3 | 说明 |
|---|---:|---:|---|
| **V37 soup_all** | 85 | **350** | 当前综合最好（与高 V32 并列 350，general140 更高） |
| V37 ties5 | 90 | 337 | TIES5，general140 强 |
| V37 soup_core | 80 | 339 | 轻量 soup |
| V38 soup_v28（base .40 + 6×.10，加 V28） | 82 | 344 | 等权加 V28 反而掉 |
| V38 soup_v28_dpo（同上，V33-DPO 替换 DPO2） | 82 | 342 | 等权加 V28+DPO 更差 |
| V38 soup_v32_20_v28（V32 .20、V28 .10，base .36） | 84 | **350** | 与 soup_all 并列总分，general140 低 1 |
| V38 soup_knowfmt（知识 .16、格式 .16、翻译 .12） | 85 | 345 | general140 持平，总分低 |
| V38 ties6_v28（TIES v2，六专家含 V28） | **92** | 340 | general140 最高，但总分低 |
| **V38 soup_v28_replace（V28 以 .12 替换 V34）** | 85 | **351** | 0.40 base + .12×[V31 知识、V31 格式、V32 Agent+代码、V33-DPO2、V28 英语]；+1 题，方向性 |

- **结论**：本批等权加 V28、换 DPO、加权知识/格式、TIES6 都没有超过 soup_all 的 350（高 V32+V28 追平 350 但 general140 略低；TIES6 拿到最高 general140 92 却牺牲总分）。**后续“V28 替换 V34（保留 .12 权重）”的候选 `V38 soup_v28_replace` 得到 610-v3 351、general140_v25 85，比 soup_all 高 1 题且通用子集持平，成为规则口径当前最高的点估计**；+1 题只作方向，不做显著性宣称。**610-v3 语义判已跑（14 臂）**：v28_replace 在独立严格（252）与 hybrid 历史（372）均第一；独立历史 rubric 下 ties6_v28 274 最高（v28_replace 271）；对 soup_all 的 +1 题不构成稳健优势。见 [610-v3 语义判报告](semantic-judge-610v3-20261229.md)。`ties6` 仍是“通用子集优先”的备选。

## 4. 训练数据污染审计

- 审计：v25 新的 65 题 vs 002 上全部 `reasoning_*_mix.jsonl` + `sft10_2_full_mix_plus_fmt_halluc.jsonl`，normalized exact 与 8-gram containment ≥0.70。
- 初版命中 5 个 id：3144（算术模板）、3185/3187（英语语法与训练集近重复）、3195/3204（翻译与训练集近重复）；其余 60 题 0 命中。
- 处理：5 题全部替换（3144 改“36 与 4 的乘积”、3185/3187 改词性识别句、3195 改动物园翻译、3204 改图书馆翻译）；替换后对训练集与既有 eval 集重审均 0 命中。
- 本页与 README 所有 base/种子/soup 数字已按替换后的 5 题重新计分。

## 5. 文件与复现

- 生成器：`ops/bench/_build_general140_v25.py`；数据：`docs/bench/general140_v25.jsonl`（140 行；旧题保留原 id，新题 id 3141–3205）。
- 评分/运行：`ops/eval/_board610_score.py --bench-version v3`、`_board610_run.py --bench-version v3`；已用 `--bench-version v3` 跑 14 臂语义判（见 [报告](semantic-judge-610v3-20261229.md)）。
- v2 的 `docs/bench/general140_v24.jsonl` 原样保留；v25 文件不删除旧题文件。
- 测试：`tests/test_general140_v25.py`（构成、参考答案、空/假答案、v3 装载）；v24/v2 测试继续跑。
- 种子数据：`.cache/new_expert_work/v33/general140_v25/`（base 定稿、10 个种子 new65、patch5、5 个 soup 610v3）；远端 `/root/autodl-tmp/eval/general140_v25/`。
- 外部参考（官方固定小卷）：Panel A [CMMLU-150/IFEval-150](external-cmmlu-ifeval-20261229.md)；Panel B [GSM8K-100/BFCL-100](external-gsm8k-bfcl-20261229.md)。
- V38 soup_v28_replace：checkpoint `/root/autodl-tmp/quality_new_experts/v38_merge/v38_soup_v28_replace.pt`；答案/分数 `/root/autodl-tmp/eval/board/v38_soup_v28_replace_610v3.jsonl` / `_score.json`；本地副本 `.cache/v38_soup_v28_replace_610v3.jsonl`（general140_v25 切片 = 85/140：reasoning 12/35、knowledge 18/25、fmt 12/20、safety 17/20、english 10/20、translation 16/20）。

（2026-12-29；内部审计；v25 为均衡主集，v24 为 hard-stress。）
