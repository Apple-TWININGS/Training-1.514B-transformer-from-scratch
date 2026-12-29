# general140_v25（均衡版）与 610-v3：不再用难题掐脖子，但也不放水（2026-12-29）

## 0. 结论

- **v2 冻住，v3 作为新的主评测**：`610-v3 = 610-core 470 + general140_v25 140`；老 `610-v2`（v24 难题压力集）保留，供历史对照。旧榜/v1 334 与 v2 319 不能直接比，v3 334 也不是同一套题。
- **v25 分布更均衡**：reasoning 从 v24 的 65/140（46%）降到 **35/140（25%）**；knowledge 25、fmt 20、safety 20、english 20、translation 20。每个新题型内部是基础/中等混合，不再以 4-5 位数乘法或长逻辑谜题为主。
- **base 校准：v25 = 84/140（60.0%）**，旧 domain = 84/140（60.0%），v24 general140 = 69/140（49.3%）。所以 v25 比 v24 容易，但和旧 domain 的难度/长度对齐；它既不是 v25 第一版的全基础 96/140，也不是全中等的 75/140。
- **base 610-v3 = 334**（470 core 250 + v25 84），与 v1 的 334 只是数值巧合，题不同，不能横向比较。v2 base 319。
- v25 新题 65 道（35 reasoning + 5 safety + 12 english + 13 translation），复用 v24 的 75 道非 reasoning 题；v24 的 65 道 reasoning 全部保留在 v24 作为 hard-stress，不进入 v25。
- 空答案/“我不知道”/“答案是 0”在 v25 全部 0 通过；新 65 题对既有 eval（v24、610、probes_v26、suite_v23、HardBench）exact / ≥0.70 8-gram 查重 0 命中。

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

- 新题为基础/中等混合：如 356+248、47×26、128×6、2 步应用题、真假话/逆否、`x += 7`/`//`/`%` 代码追踪、基础语法、中等长度翻译。
- 旧 v24 的 65 道 reasoning（4-5 位数、长逻辑、复杂代码）**留在 v24**，作为 hard-stress。

## 2. 难度校准（base SFT-10.2，规则 v5）

| 版本 | base general140 | 说明 |
|---|---:|---|
| 旧 domain140（v1 被替换前） | 84/140（60.0%） | 专业领域知识 |
| general140_v24（难题压力集） | 69/140（49.3%） | 65 道 reasoning，46% 占比 |
| v25 第一稿（全基础） | 96/140（68.6%） | 太松，弃用 |
| v25 第二稿（全中等偏难） | 75/140（53.6%） | 太紧，弃用 |
| **v25 定稿（基础/中等混合）** | **84/140（60.0%）** | 本页采用 |

- 最终 base v25 分维：reasoning **12/35**（算术 4、应用题 1、逻辑 5、代码 2）、knowledge 16/25、fmt 11/20、safety 15/20、english 12/20、translation 18/20。
- 说明：新 reasoning 仍不简单（base 只有 12/35；应用题 1/9、代码 2/8），但不再用旧 v24 的 4-5 位数乘法、长真假话和 20 题算式压分。

## 3. 种子臂在新版上的结果（2026-12-29）

同一批 610-v2 答卷中，75 道沿用题复用旧答案；65 道新题在 002 上按相同贪心/提示重跑。v3 总分 = 470 core + v25 general140。

| 种子臂 | general140_v25 | general140_v24 | 610-v2 | 610-v3 |
|---|---:|---:|---:|---:|
| V37 ties5 | **90** | 74 | 321 | 337 |
| V28 English | 87 | 74 | 309 | 322 |
| V37 soup_all | 86 | 72 | **337** | **351** |
| V33-DPO | 85 | 76 | 311 | 320 |
| base SFT-10.2 | 84 | 69 | 319 | 334 |
| V33-DPO2 | 84 | 75 | 313 | 322 |
| V31 knowledge | 82 | 70 | 313 | 325 |
| V32 Agent+Code | 81 | 64 | 319 | 336 |
| V34 English patch | 81 | 71 | 299 | 309 |
| V37 soup_core | 80 | 67 | 326 | 339 |
| V31 fmt | 79 | 66 | 316 | 329 |

- **v25 单看通用子集：ties5 90 最高，V28 87，soup_all 86，base 84**；但 **610-v3 总分 soup_all 351 最高**（ties5 337、soup_core 339、V32 336、base 334）。总榜与 general140 仍然不同向。
- v25 分维：ties5 fmt 12/english 8/translation 16/safety 17/knowledge 21/reasoning 16；soup_all 12/9/17/17/18/13；V28 11/7/17/16/18/18；base 11/12/18/15/16/12。soup_all 的 v3 优势来自 core 470，不是 general140；general140 上 ties5/V28 更强。
- 结论：**保留 610-v3 总分作为主榜，同时必须单列 general140_v25**；不能再用一个数看“通用能力”。soup 搜索待下一轮（V28 / V33-DPO / V32 高权重 / knowledge-fmt 加权 / TIES6）。

## 4. 文件与复现

- 生成器：`ops/bench/_build_general140_v25.py`；数据：`docs/bench/general140_v25.jsonl`（140 行；旧题保留原 id，新题 id 3141–3205）。
- 评分/运行：`ops/eval/_board610_score.py --bench-version v3`、`_board610_run.py --bench-version v3`；语义判脚本也支持 `--bench-version v3`。
- v2 的 `docs/bench/general140_v24.jsonl` 原样保留；v25 文件不删除旧题文件。
- 测试：`tests/test_general140_v25.py`（构成、参考答案、空/假答案、v3 装载）；v24/v2 测试继续跑。
- 种子数据：`.cache/new_expert_work/v33/general140_v25/`（base 定稿、10 个种子 new65）；远端 `/root/autodl-tmp/eval/general140_v25/`。

（2026-12-29；内部审计；v25 为均衡主集，v24 为 hard-stress。后续 V38 soup / SFT 结果另页追加。）
