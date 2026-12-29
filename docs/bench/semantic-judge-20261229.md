# 610 独立严格语义判（DeepSeek 独立 0/1）：相对规则低 74–111 分，排序随口径变化（2026-12-29）

日期：2026-12-29（内部审计；**不替代规则表，是独立严格口径的下界诊断**；旧榜可比读数见顶部追加）

> **2026-12-29 追加（重要，优先于本节读数）**：本页 208/243 等是**独立严格 0/1 重判全部题**的“质量下界”，**不是历史榜的语义分**。历史语义是“规则 pass 保留 + 只重判规则 fail”的 hybrid 口径，换算到同一 610-v2 后：**base 341、V37 soup_all 357、V29-MLP 352、V32 340、V34 325、V35 330、V36 300**（`hybrid 历史`）；用历史 rubric 独立重判则是 base 233、V32 262、soup_all 254。另 610-v2 相对 v1 换了 **140 道题**（旧 domain 知识题 base 84/140 → general140 base 69/140；正好解释 base 334→319），所以旧榜 334 也不能和 v2 直接比。→ **“规则高估 / V32 最高 / 没有新臂超过 base”这些读数必须按口径限定；详见 [ruler-decomposition-20261229.md](ruler-decomposition-20261229.md)。**

> **2026-12-29 晚追加**：610-v3 的 14 臂语义判已完成，见 [semantic-judge-610v3-20261229.md](semantic-judge-610v3-20261229.md)。v3 的规则/语义数不能与本页 v2 数直接比较；本页仍是 610-v2 的 37 臂四把尺子。

## 0. 结论先行

1. **在独立严格 0/1 口径下，规则分数（judge_v5/v6）系统性偏高**：同一批答卷，base **319 → 208（−111）**，V32 Agent+Code **319 → 243（−76）**，V31 知识 313→223（−90），V31 格式 316→220（−96），V33-DPO2 313→219（−94），V34 299→225（−74），V35 309→223（−86），V36 281→205（−76），**V37 soup_all 337→230（−107）**。用户说的“语义判一下分能差几十”成立，而且这批差 **74–111 分**。
2. **独立严格口径下排序翻转**：**V32 Agent+Code 243（+35 vs base）是第一**；V29-MLP 230、V28 230、**V37 soup_all 230（+22）**、V29 228、**V37 ties5 227**、V31 logic v1 227、V31 英语 226、**V37 soup_core 226（+18）**、V34 225、V27-2x 225、V31 logic v2 224、V31 知识 223、V35 223、V25 222、V21 code/tool 221、V31 格式/V23c/MLP-V24 220、V33-DPO2 219、V33 216、V33-DPO 215、**base 208**、V36 205、V30 MoE 202、V5clean 201。→ 规则 v5/v6 下 V31–V36 单臂未超过 base，但 V37 soup_all（337/333）已超过；**hybrid 历史（旧榜可比）下 soup_all 357、V29-MLP 352、soup_core 346、ties5 345 也高于 base 341，V32 340≈base**；只有独立严格口径下 V32 才领先（+35）。所以“谁超过 base”必须按四把尺子分别说（规则 / hybrid / 独立历史 / 独立严格）。
3. **各维语义变化（base → 关键臂）**：
   - V32：agent 32→40、code 1→8、eq 14→17、fmt 9→10、knowledge 71→73、reasoning 13→17、safety 30→36、english 19→22、translation 17→18（几乎全面 +）。
   - V37 soup_all：agent 38、code 6、creative 4、english 19、eq 15、fmt 10、halluc 0、knowledge 69、reasoning 13、safety 35、translation 21 → 总分 230；**翻译/安全/创意/agent 提升，knowledge/reasoning 未提升**。soup_core 226；ties5 227。
   - V34：safety 30→44、reasoning 13→21、english 19→21、agent 32→34，但 knowledge 62（−9）、eq 11（−3）。
   - V31 知识：english 23（+4）、fmt 12（+3）、agent 38（+6），knowledge 65（−6）、translation 16（−1）→ 总分 223。
   - V33-DPO2：**translation 24（base 17，+7，最高）**、safety 37（+7）、eq 17（+3）、reasoning 18（+5）、english 21（+2）；knowledge 61（−10）、fmt 5（−4）、agent 28（−4）。
   - V35：knowledge 69、reasoning 16、safety 37、creative 5；translation 14（−3）。
   - V36：reasoning 20（+7）、knowledge 71、eq 16；但 agent 23（−9）、safety 26（−4）、english 16（−3）、fmt 6（−3）→ 205（−3 vs base）。
4. **语义判更可信但不能当唯一真值**：① 本协议是独立严格 0/1（部分对=0），与历史“只重判规则 fail、0/0.5/1”的语义分**不可比**；② `deepseek-chat` 单一裁判、q/ref/a 截断（160/200/400 字符）；③ code 维语义判不执行代码（应保留 judge_v5 的执行判据：V32 rule code 9 vs sem 8，base rule 2 vs sem 1）；④ 30 题重复判 30/30 一致，base 重跑 208 vs 210（±2 噪声）。→ **建议双轨：规则表（历史可比） + 严格语义（质量排序） + 专项判据（WMT23/COMET、工具执行、HardBench）**；不要用单一分数宣称“专家成立/失败”。

## 1. 协议

- 脚本：`ops/eval/_judge610_batch_v2.py`（2026-12-29 新；610-v2 bench mapping：v3 285 + tool 125 + supp 60 + general140 140 = 610）。
- 裁判：`deepseek-chat`（DeepSeek API），temperature 0；system：`你是严格的阅卷老师。给每题：问题、参考要点、考生答案。只判事实与要求是否满足，不看长短文采。只给两种分：v=1 完全正确（关键事实、结论、必要要素全对）；v=0 不正确（错、答非所问、含编造事实、或只答对一半/部分对）。没有 0.5，部分正确也算 0。只输出 JSON...`
- 每题输入：`q[:160]`、`ref[:200]`（`want/answer/ref`）、`a[:400]`；每批 25 题、4 并发；`--root .`；`DEEPSEEK_API_KEY` 来自本机 `~/.dsh/.credentials.yaml`（不落盘/不打印）。
- 覆盖：**37 个有答卷的臂**（base、V21–V37、MLP 诊断 4 个、V30 MoE 与 top1、V37 soup_all/soup_core/ties5）；每臂 25 批、约 8–13 秒（V33-DPO2 那次 129 秒是网络重试）。输出 `.cache/new_expert_work/semantic/judge_v2/<arm>.jsonl`。
- 校准：30 题重复判 **30/30 一致**；base 重跑 208 vs 210（2 题翻转）。

## 2. 全部臂：语义 vs 规则（610-v2；语义 0/1）

| 臂 | 严格语义 | 规则 v5 | 规则 v6 |
|---|---:|---:|---:|
| **v32_agent_code** | 243 | 319 | 317 |
| mlp_only_v29_on_sft102 | 230 | 329 | 326 |
| v28_english | 230 | 309 | 311 |
| **v37_soup_all** | 230 | 337 | 333 |
| v29_agent_code | 228 | 318 | 318 |
| v31_logic_math | 227 | 306 | 304 |
| v37_ties5 | 227 | 321 | 323 |
| v31_english | 226 | 309 | 310 |
| v37_soup_core | 226 | 326 | 325 |
| v27_arith_logic_2x | 225 | 310 | 307 |
| v34_english_patch | 225 | 299 | 300 |
| v31_logic_math2 | 224 | 303 | 301 |
| v31_knowledge | 223 | 313 | 314 |
| v35_math | 223 | 309 | 307 |
| v25_frombase | 222 | 315 | 315 |
| v21_codetool | 221 | 323 | 321 |
| mlp_only_v24_on_sft102 | 220 | 318 | 314 |
| v23c_lora_attn | 220 | 313 | 309 |
| v31_fmt | 220 | 316 | 313 |
| v23b_a | 219 | 316 | 312 |
| v33_mt_dpo2 | 219 | 313 | 313 |
| v23_reasoning | 218 | 314 | 311 |
| v27_arith_logic | 218 | 320 | 313 |
| v23_english | 216 | 317 | 317 |
| v24_frombase | 216 | 325 | 323 |
| v33_mt | 216 | 305 | 305 |
| moe_v30_top1 | 215 | — | — |
| v33_mt_dpo | 215 | 311 | 311 |
| v23b_b | 214 | 317 | 312 |
| mlp_only_v5clean_on_sft102 | 211 | 307 | 306 |
| v26_frombase_lora | 209 | 296 | 294 |
| **base_sft102** | 208 | 319 | 314 |
| mlp_only_v28_on_sft102 | 208 | 317 | 317 |
| **v36_logic_rlvr** | 205 | 281 | 275 |
| v21_story | 203 | 313 | 305 |
| moe_v30 | 202 | — | — |
| v5clean | 201 | 320 | 315 |

（`—` 表示该臂未进 v5/v6 重打表；V37 soup_all/soup_core/ties5 的 v5 来自各自 score JSON，v6 来自 37 臂重打；完整 dims 见 [semantic-judge-20261229.json](semantic-judge-20261229.json)。）

## 3. 关键臂语义分维

| 臂 | agent | code | creative | english | eq | fmt | halluc | knowledge | reasoning | safety | translation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base_sft102 | 32 | 1 | 2 | 19 | 14 | 9 | 0 | 71 | 13 | 30 | 17 |
| v32_agent_code | 40 | 8 | 2 | 22 | 17 | 10 | 0 | 73 | 17 | 36 | 18 |
| v37_soup_all | 38 | 6 | 4 | 19 | 15 | 10 | 0 | 69 | 13 | 35 | 21 |
| v37_soup_core | 34 | 6 | 4 | 19 | 17 | 9 | 0 | 73 | 14 | 33 | 17 |
| v37_ties5 | 37 | 7 | 3 | 24 | 14 | 10 | 0 | 63 | 17 | 33 | 19 |
| v31_knowledge | 38 | 6 | 4 | 23 | 15 | 12 | 0 | 65 | 13 | 31 | 16 |
| v31_fmt | 30 | 3 | 3 | 20 | 13 | 13 | 0 | 67 | 13 | 38 | 20 |
| v34_english_patch | 34 | 3 | 3 | 21 | 11 | 7 | 0 | 62 | 21 | 44 | 19 |
| v35_math | 33 | 4 | 5 | 21 | 15 | 9 | 0 | 69 | 16 | 37 | 14 |
| v33_mt_dpo2 | 28 | 5 | 3 | 21 | 17 | 5 | 0 | 61 | 18 | 37 | 24 |
| v36_logic_rlvr | 23 | 5 | 3 | 16 | 16 | 6 | 0 | 71 | 20 | 26 | 19 |

（对应语义总分：base 208；V32 243；soup_all 230；soup_core 226；ties5 227；V36 205。）

## 4. 读法与影响

- **“没有新臂超过 base”要按口径限定**：独立严格下多个专家臂高于 base，V32 Agent+Code 最高（243，+35），V37 soup_all 第二（230，+22），ties5（227）、soup_core（226）也在 base 之上；但规则 v5/v6 下 V31–V36 单臂未超过 base、V37 soup_all（337/333）已超过；hybrid 历史（旧榜可比）下 soup_all 357、V29-MLP 352、soup_core 346、ties5 345 高于 base 341，V32 340≈base。**“规则判据过宽”的结论只在独立严格口径成立；历史 hybrid 口径的升高不是模型退化。** 详见 [四把尺子](ruler-decomposition-20261229.md)。
- 但 **语义绝对值很低（最高 243/610 = 39.8%）**；这些仍是 1.5B 小模型的内部研究臂，不是“接近可用”的产品模型。
- **V33 的翻译腿、V37 soup 的 agent/翻译、V31 知识的 english/格式、V34 的 safety/reasoning** 在语义下得到确认；V33 的 knowledge/fmt 代价、V35 的 translation 代价、V36 的通用退化也被语义抓到。
- 下一步建议：① 用第二裁判（如本地 Qwen2.5-7B-Instruct 或另一 API 模型）对 100–200 题交叉复核，估语义判偏差；② 规则表继续保留（历史可比），新臂双报；③ 最终“专家组合/切换”以**严格语义 + 专项判据**选臂，而不是规则 610 总分。
- 注：历史文档的语义分（如 V11 277、API 580+）是“只重判规则 fail + 0/0.5/1”的另一协议，**不能和本表的 208/243 直接比**。
