# 610 判据审计：translation 关键词 bug 与 tool 参数解析（judge v6，2026-12-29）

日期：2026-12-29（内部审计；**不改变 v5 历史口径**）

## 0. 结论先行

1. **translation 维（37 题）的规则判分确实有确凿 bug，已修**（新 `dist/judge_v6/`，v5 保留）：
   - **多词关键词永远匹配不上**：`clean()` 去掉空白，而 `_kw_hit` 直接拿含空格的 `w` 去 `flat` 里找——`next week` / `p.m` 这类词永远不命中。2174 `We will launch next week.`（正确）因此在所有模型上都判错；`p.m` 缺失还让 2180 的 V31/DPO 正确译文判错。
   - **“短答案宽容”误伤翻译**：`_gi>0 且正文 ≤20 字 → 漏词也算对` 原本给知识题短答用；翻译题上也生效 → 2188（错译“三份报告均获通过”）、2185（SFT 的“评估风险的工作仍在继续”）、2190（“全员必训”）等都因关键词组没过被宽容直接判过。**v6 对 translation 禁用该宽容。**
   - **别名/子序列太宽**：长关键词走“字符按顺序出现即可”的子序列匹配；v6 对 translation 禁用别名与子序列，只认子串 / 数字等价。
   - **检查词表缺口**（已在 v6 的 `TRANSLATION_PATCHES` 按题修）：2180 缺 `today` 与 `p.m`（且要把 `tomorrow` 判错）；2184 缺“法律”（`法务` 太窄）；2185 缺“评估风险 / 继续 / 推进 / 仍在”；2181 缺“实质性 / 实质”；2190 缺“必训 / 必修 / 义务”；2179 缺“deliver / shipment”；2172 加 `not: not available / unavailable / cannot access…`（“数据不出内网”被译成“数据在内网不可用”仍过关键词，是错译）。
   - 影响（同一批答卷，v5→v6）：**base translation 28→21、V31 29→27、V33 28→27、DPO 29→28、DPO2 30→29、V34 23→21**（v6 把不少“关键词碰巧命中”的错译判错，也修回了 2174/2180 等正译）。**v6 下 translation 排序：DPO2 29 > DPO 28 > V31/V33 27 > V34 21 = base 21**，与 WMT23 干净留出集方向一致（base 0.558 < V31 0.686 < V33 0.716 < DPO 0.734）。
2. **tool 维（125 题）的解析主体没错，但参数比较有 bug，已修**：
   - `_args_ok` 原来按子串比：`date="11 月 20 日"` 匹配不上 accept `"11月20" / "11-20"` → **1009、1022、1030 等日期日程题所有模型都被误杀**；v6 去空白/标点后再比。**base agent 48→51、V31 38→41、V33 32→35、DPO 32→35、DPO2 32→35、V34 32→35**（+3，全部来自 date 参数修复）。
   - 原来数字也按子串：`250` 会命中 `2500`；v6 对“值是数字”的参数做精确数值比较；对文本型值（如 `event_id="EV-2026-7788"` 里找 `7788`）仍保留子串语义。
   - 其余 tool 失败**不是判据 bug**：`json` 类多为调错工具（如 1003 用 get_weather 查诺奖、1016 用 translate 做摘要）；`json_seq` 类多为漏第二步/顺序错——base 仅 4/30、V31 0/30、V33 0/30，说明**多步规划是真短板**，不是判分误杀。
   - 仍存在的规则判分极限：`all+not` 的简单 QA 只查关键词（例如 1061 只要含 `100` 且不出现工具名）；数值边界已改严（`100` 不再命中 `1000`）。这类只能靠抽检/语义裁判补。
3. **建议口径**：历史对比继续用 **v5**（README/board 现有数字）；**v6 作为修正后的规则尺**用于之后的新臂，并给出 v5/v6 双列；**translation 维主指标改成 COMET-22（reference = want）+ WMT23 留出集**，610 规则 translation 只作粗监控。tool 维采用 v6（参数修复），其余维不变。
4. 全量重打（37 个有答卷的臂，同一批答案，v5→v6）：见 §3。总体排名稳定（V29-MLP 329→326 仍最高、V24 325→323、V21 codetool 323→321、base 319→314、V31 知识 313→314、V33-DPO2 313→313、V33 SFT 305→305、V34 299→300、V35 309→307、V36 281→275、V37 soup_all 337→333、soup_core 326→325、ties5 321→323。）。

## 1. translation：v6 逐题变化（v5→v6，只列变化的题）

| qid | 题 | v5→v6（base / V31 / V33 / DPO / DPO2 / V34） |
|---:|---|---|
| 2172 | 把「数据不出内网」翻成英文 | 28→21 的主要原因之一：五个臂的 `not available` 错译由“过”改“不过”；V34 因答案不同未变 |
| 2174 | 把「我们下周上线」翻成英文 | 所有臂 0→1（`next week` 空格 bug 修复） |
| 2180 | 把「今天的会议改到下午三点」翻成英文 | V31 / DPO / DPO2 0→1（`p.m` + `today` 检查修复）；base 仍因 `tomorrow` 不过 |
| 2181 | The audit found no material issues | V34 0→1（补“实质性/实质”） |
| 2183 | The contract expires at the end of this year | base 1→0、V34 1→0（“本年”不是“今年/年底”，v6 不再宽容） |
| 2184 | We need legal approval before signing | base / V31 / V34 1→0（补“法律”后仍缺“批准/审批”——这些译文没译出 approval，确实该挂） |
| 2185 | The risk assessment is still in progress | V33 0→1（补“评估风险/继续”） |
| 2188 | Three findings were reported to the board | 全部臂 1→0（原来靠短答案宽容把“三份报告均获通过”放过；现在必须出现“发现/问题”） |
| 2191 / 2193 | 印尼语 | base 1→0（长解释/税务文本不再被宽容放过） |
| 3095 | The library is closed on Mondays | 全部臂 1→0（base/V31/V33 把 Mondays 译成“周日”，是错译；v6 不再宽容） |
| 3099 | Remember to turn off the lights before you leave | base 1→0（base 的错译原被宽容放过） |

> 说明：v6 仍有规则极限——2191–2195/2198 的 6 道印尼语不可能靠关键词判定“是不是地道的印尼语”；2192 等“含 data/internal 关键词但语义错”的答案仍可能被 v6 放过。**所以 translation 需要 COMET-22**（见 §2）。

## 2. translation：COMET-22 语义裁判（610 的 37 题，ref = want）

`ops/eval/_score_translation_comet.py`（comet venv，`Unbabel/wmt22-comet-da`；src=源句 body，mt=模型答案，ref=`want`）。单位：句级 COMET 均值；`ok@0.80` 为 COMET≥0.80 的题数。

| 模型 | 37 题 COMET 均值 | 非印尼语 31 题均值 | 非印尼 ok@0.80 | zh→en / en→zh 均值 |
|---|---:|---:|---:|---:|
| base | 0.7362 | 0.7808 | 19/31 | 0.7914 / 0.7694 |
| v28 | 0.7320 | 0.7900 | 19/31 | 0.7895 / 0.7906 |
| v31 | 0.8490 | 0.9142 | 28/31 | 0.9042 / 0.9248 |
| v33 | 0.8618 | 0.9146 | 28/31 | 0.9097 / 0.9198 |
| dpo | 0.8627 | 0.9163 | 29/31 | 0.9140 / 0.9187 |
| dpo2 | 0.8714 | 0.9197 | 29/31 | 0.9154 / 0.9243 |
| v34 | 0.8020 | 0.8690 | 25/31 | 0.8744 / 0.8632 |

- **规则 v6 与 COMET 同向**：base/V28 明显低（19/31 过 0.80），V31/V33 到 28/31，DPO/DPO2 到 29/31；**DPO2 最高（0.8714 / 非印尼 0.9197）**。
- 与 WMT23 留出集（§见 v33-v34 报告）一致：V31→V33→DPO 的 COMET 递增（0.686→0.716→0.734），610 的关键词判分完全低估了这条曲线。
- 例：`2187 supplier failed to deliver on time` base COMET 0.338→V33 0.962；`3098 这台机器每小时…` 0.552→0.979；V33 相对 base 有 14 题 COMET 变化 >0.1（10 升 4 降），最大下降是 2193（印尼语）与 2191（印尼语），非印尼语基本全升。

## 3. 全量重打：v5 → v6（37 臂，610-v2，同一批答卷）

`ops/eval/_rescore_board.py --judge-dir dist/judge_v6`；输出 `rescore_v5.jsonl` / `rescore_v6.jsonl`（002 `/root/autodl-tmp/eval/`，本地 `.cache/new_expert_work/v33/`）。

| 臂 | v5 | v6 | Δ | 变化维度（v5→v6） |
|---|---:|---:|---:|---|
| v37_soup_all | 337 | 333 | -4 | agent 42→44；english 26→27；knowledge 88→86；translation 29→24 |
| mlp_only_v29_on_sft102 | 329 | 326 | -3 | agent 50→52；fmt 19→18；translation 26→22 |
| v37_soup_core | 326 | 325 | -1 | agent 44→46；english 26→27；translation 28→24 |
| v24_frombase | 325 | 323 | -2 | agent 44→46；english 26→27；knowledge 89→88；translation 29→25 |
| v21_codetool | 323 | 321 | -2 | agent 45→46；fmt 15→14；translation 26→24 |
| v37_ties5 | 321 | 323 | +2 | agent 38→41；english 27→28；knowledge 90→88 |
| v27_arith_logic | 320 | 313 | -7 | agent 37→38；english 25→26；fmt 17→16；knowledge 84→83；translation 29→22 |
| v5clean | 320 | 315 | -5 | agent 41→42；fmt 19→18；translation 26→21 |
| base_sft102 | 319 | 314 | -5 | agent 48→51；fmt 20→19；translation 28→21 |
| v32_agent_code | 319 | 317 | -2 | agent 45→46；knowledge 82→81；translation 24→22 |
| mlp_only_v24_on_sft102 | 318 | 314 | -4 | agent 46→48；english 24→25；fmt 19→18；knowledge 81→80；translation 29→24 |
| v29_agent_code | 318 | 318 | +0 | agent 43→45；english 24→25；translation 25→22 |
| mlp_only_v28_on_sft102 | 317 | 317 | +0 | agent 41→44；english 25→26；fmt 16→15；knowledge 82→81；translation 26→24 |
| v23_english | 317 | 317 | +0 | agent 45→48；english 22→21；fmt 20→19；translation 24→23 |
| v23b_b | 317 | 312 | -5 | agent 48→50；fmt 19→18；translation 27→21 |
| v23b_a | 316 | 312 | -4 | agent 46→48；fmt 19→18；translation 26→21 |
| v31_fmt | 316 | 313 | -3 | agent 34→35；english 26→27；fmt 22→21；knowledge 87→86；translation 27→24 |
| v25_frombase | 315 | 315 | +0 | agent 43→45；english 28→29；knowledge 84→83；translation 26→24 |
| v23_reasoning | 314 | 311 | -3 | agent 47→50；translation 26→20 |
| v21_story | 313 | 305 | -8 | english 24→23；fmt 16→15；translation 27→21 |
| v23c_lora_attn | 313 | 309 | -4 | agent 51→52；english 22→23；fmt 18→16；translation 24→20 |
| v31_knowledge | 313 | 314 | +1 | agent 39→42；english 28→29；knowledge 91→90；translation 26→24 |
| v33_mt_dpo2 | 313 | 313 | +0 | agent 32→35；english 22→23；knowledge 86→83；translation 30→29 |
| moe_v30_top1:board610 | 313 | 311 | -2 | agent 43→45；fmt 17→16；translation 26→23 |
| v33_mt_dpo | 311 | 311 | +0 | agent 32→35；english 22→23；knowledge 86→83；translation 29→28 |
| v27_arith_logic_2x | 310 | 307 | -3 | agent 38→40；knowledge 80→79；translation 25→21 |
| v28_english | 309 | 311 | +2 | agent 33→36；english 26→27；knowledge 86→85；translation 27→26 |
| v31_english | 309 | 310 | +1 | agent 38→41；translation 29→27 |
| v35_math | 309 | 307 | -2 | agent 37→40；english 25→26；fmt 17→16；knowledge 81→79；translation 25→22 |
| moe_v30:board610 | 308 | 307 | -1 | agent 44→46；english 24→25；fmt 17→16；translation 25→22 |
| mlp_only_v5clean_on_sft102 | 307 | 306 | -1 | agent 43→45；english 22→23；fmt 19→18；translation 21→18 |
| v31_logic_math | 306 | 304 | -2 | agent 41→43；english 24→25；knowledge 82→81；translation 28→24 |
| v33_mt | 305 | 305 | +0 | agent 32→35；english 22→23；knowledge 84→81；translation 28→27 |
| v31_logic_math2 | 303 | 301 | -2 | agent 36→39；knowledge 79→78；translation 26→22 |
| v34_english_patch | 299 | 300 | +1 | agent 32→35；english 26→27；knowledge 81→80；translation 23→21 |
| v26_frombase_lora | 296 | 294 | -2 | english 19→18；translation 20→19 |
| v36_logic_rlvr | 281 | 275 | -6 | translation 27→21 |

**读法**：
- **agent 全线 +1~+3**（仅日期参数修复那 3 题能解释的最大值；部分臂 +2/+1 是因为本来已过、或答案不同）。
- **translation 全线下降**（base −7、V31 −2、V33 −1、DPO −1、DPO2 −1、V34 −2），因为 v5 的宽容/子序列放过了一批错译；V31 的 2172/2184/2188/3095 与 V33 的 2172/2188/3095 现在都被判错。
- 少数臂知识/英语 ±1~−3：如 V33 知识 84→81（v3-12 二进制 3 错答、v3-226 `365.25`、v3-235 `0101` 原靠数字子串命中，v6 数值边界不再放过）；V33/DPO/DPO2/V34 英语 22→23、26→27（2146 HTTP 404 答对却因关键词被“缺一组”误杀——数值边界同时修回了英语短答）。
- **排名未翻车**：V29-MLP 326 仍最高；V24 323、V21 codetool 321、base 314、V31 知识 314、V33-DPO2 313、V31 fmt 313、V33 305、V34 300、V35 307、V36 275、V37 soup_all **333**、soup_core 325、ties5 323；**V37 权重合并超过 base（v6 base 314）**，规则 v6 下 soup_all 333 为新最高（但严格语义下 V32 243 最高，见 [semantic judge](semantic-judge-20261229.md)）。
- **V33-DPO2 在 v6 下总 313（translation 29，最高；agent 35、english 23）**；V33 SFT 305（translation 27）。

## 4. tool 维 v6 细节

- 修复：`_args_ok` 字符串去空白比较（`11 月 20 日` ↔ `11月20`/`11-20`）；数字型参数精确数值比较（`250` vs `2500`）；文本型参数保留子串语义（`event_id` `EV-2026-7788` 里找 `7788`）。
- 实测修复（base / V31 / V33 均 +3）：**1009、1022、1030**（create_event 的 date 带空格）；1011/1035（cancel_event，`event_id=EV-2026-7788` 里匹配 `7788`）保持通过。
- 未修/不是 bug：json 47 题、json_seq 30 题、all+not 48 题里的大多数失败仍是真错（工具选错、漏第二步、直接硬答）。多步 `json_seq` 仍极低（base 4/30，其余 0-1/30）——这是模型能力问题，不是判据。
- 剩余局限：`all+not` 的 48 道“无需工具直接答”只查关键词（如 1061 只要含 100 且无工具名；1063 只要含北京），答案胡说八道也可能过；建议后续用“参考答案 + 语义裁判”或更严的 `all` 组（当前未改，避免大幅改题）。

## 5. 文件

- `dist/judge_v6/`（新增；v5 保持不动，历史可复现）：`judge.py`、`_bench_judge_impl.py`（`_kw_hit`、`_args_ok`、`TRANSLATION_PATCHES` 均在此）、`_judge_reasoning_impl.py`。
- `ops/eval/_board610_score.py` 新增 `--judge-dir`（默认 `dist/judge_v5`）；`ops/eval/_rescore_board.py`（全量重打）；`ops/eval/_score_translation_comet.py`（COMET 翻译裁判）。
- 002 产物：`/root/autodl-tmp/eval/rescore_v5.jsonl`、`rescore_v6.jsonl`、`translation_comet.json`；本地副本 `.cache/new_expert_work/v33/`。
- 本仓库产物：[rescore v5](judge-v6-rescore-v5-20261229.jsonl)、[rescore v6](judge-v6-rescore-v6-20261229.jsonl)、[translation COMET](judge-v6-translation-comet-20261229.json)。
- 测试：`tests/test_judge_v6_fixes.py`（**9 passed**：多词关键词、短答案宽容、语义陷阱、日期/数字参数、数字边界、英语短答回归）；另跑 `tests/test_board610_core.py` 等。
- 说明文档：`dist/judge_v6/V6_NOTES.md`（v5→v6 差异与已知局限）。

（2026-12-29；内部审计；不代表重新评估所有历史臂的结论，只说明尺子怎么修、影响多少。）
