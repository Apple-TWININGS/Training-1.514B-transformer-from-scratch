# 610 判据严格化：`judge_v5_strict` + 70 臂大模型 0/1 重判（2026-12-31）

> **TL;DR**
> - 把 `judge_v5` 四处"放水"修掉，做成独立 `dist/judge_v5_strict`（自检：S16 104→**82**、S16+50M CPT 151→**131**，净差 +47→**+49**）。
> - 再用 **DeepSeek API 独立 0/1 语义重判**（`deepseek-chat`，temp 0，610-v1 全 610 题）重判 **70 份 610-v1 答卷**（S16、S16+50M CPT + 68 个 1.5B 臂）：
>   - **500M**：S16 **26/610** → S16+50M CPT **50/610**（+24；4.3% → 8.2%）。方向仍然成立，但"真实"增益只有规则分（+47）的一半；增益集中在 knowledge 7→16、domain 8→18、agent 6→9。
>   - **1.5B**：平均 规则 L0 **251.5** → strict **238.2** → LLM **168.5**（规则平均虚高 ~83 分，语义 0/1 严判下 1.5B 真实≈28%）。
>   - 语义下 1.5B 排名：**v21_codetool 265 第一**、v38_soup 260、moe_v22_init 251、moe_v23_joint 250、moe_v23 247、v23b_reasoning 245… base_sft102 **235（#13）**；**12 个臂 > base**（L0 下是 11 个 >334，strict 11 个 >316）。
>   - 三套判据秩相关：L0~strict **0.993**、L0~LLM **0.946**、strict~LLM **0.946**——排序大体稳，但头名互换（L0/strict 第一是 v38_soup；LLM 第一是 v21_codetool）。

## 1. `dist/judge_v5_strict`

由 `dist/judge_v5` 独立派生；只改判据、不改题库。四处改动（对应 `../board610-20261231/_strict_audit.py` 的 **L4**）：

| # | judge_v5 | judge_v5_strict |
|---|---|---|
| 1 | **短答案宽容**：正文 ≤20 字时第一组关键词命中后，后面几组直接放过 | 删除（EPC "设计、设计、咨询。" 不再判对） |
| 2 | `_kw_hit`：长度 ≥4 的关键词允许**子序列**命中 | 删除（`analyses` 不再命中 `analysis`、`1024` 不再命中乱算、`price` 不再命中代码） |
| 3 | `want` 首小句作为 alias 回退 | 删除 |
| 4 | 推理数值题目标数字取 `want` **第一个** | 取 `want` **最后一个** |

- 自检：`python dist/judge_v5_strict/selftest.py` → `S16=82 dense=131 delta=+49`，并断言 EPC / analysis / 2^10 / 60 页题判错。
- **命名注意**：这里的 "strict" 是**规则判据严格版**；`docs/bench/board610.json` 的 `_strict` 字段是另一回事（大模型语义 0/1 严判 / hybrid 历史），不要混。
- 已知边界：仍是关键词判据，`2^8位` 仍含 `8位`、`15年` 仍含 `5` 这类**词内命中**无法修（那是关键词法的固有局限）；真正的语义判断看 §2 的 LLM 重判。
- 未带 `judge_v6` 的翻译/工具参数修补（v6 是另一条线）。

## 2. 大模型 0/1 重判（610-v1）

- 脚本：`ops/eval/_judge610_v1_llm.py`（从 `_judge610_batch_v2.py` 改：题库固定 **610-v1** = v3 285 去 agent + tool 125 + supp 200；不换 general140）。
- 裁判：`deepseek-chat`（DeepSeek API；响应里 model 显示 `deepseek-flash`），temperature 0，**每次 25 题/请求、4 并发**；每臂 25 次调用、约 6 秒。
- system（0/1 严判，部分对算 0）：
  > 你是严格的阅卷老师。给每题：问题、参考要点、考生答案。只判事实与要求是否满足，不看长短文采。只给两种分：v=1 完全正确（关键事实、结论、必要要素全对）；v=0 不正确（错、答非所问、含编造事实、或只答对一半/部分对）。没有 0.5，部分正确也算 0。只输出 JSON…
- 输入截断：`q[:200]`、`ref[:400]`（`want`）、`a[:800]`。本批答案很短（12 份选定答卷 mean 74 字符、max 788），几乎不截断。
- 校准：S16 前 20 题判两遍 **20/20 一致**；base 前 60 题判两遍 **58/60 = 97%**（`calibration_60.json`）。与 2026-12-29 在 610-v2 上"30 题 30/30、base 重跑 208 vs 210（±2）"同量级。
- 答卷：002 `/root/autodl-tmp/eval/board/*610*.jsonl` 共 147 份 → 筛出 **68 份 610-v1 兼容**（610 个 key 与 v1 题库完全一致；其余 v2/v3/v3en 题库不同，不计）+ S16 / S16+50M CPT = **70 臂**。
- 输出：`results_all70.json`（每臂 L0 / strict / LLM 总分与 12 维；`dims_l0` / `dims_strict` / `dims_llm`）；选定 12 臂逐题 LLM 判定在 `llm_verdicts/`，原始答卷在 `answers/`；全 70 臂表在 `tables.md`。
- **与旧"语义 304"的区别**：`semantic-judge-20261229.md` 里"语义 304"是 **hybrid 历史**（规则 pass 保留 + 只重判规则 fail）；独立严格 0/1 在 **610-v2** 上给 base **208**（V32 243、V37 soup_all 230…）。本次是 **610-v1** 独立严格 0/1，base **235**；610-v1 规则 base 334 vs v2 319，题库差 140 道，所以 235 与 208 一致，**不可横向对比**。

## 3. 选定 12 臂（三套判据）

| 臂 | 类型 | L0 judge_v5 | strict | LLM 0/1 | 排名 L0 / strict / LLM |
|---|---|---:|---:|---:|---|
| `M500_S16_610v1` | 500M S16（陈深人格） | 104 | 82 | **26** (4.3%) | #68 / #68 / #68 |
| `M500_S16_CPT50M_610v1` | 500M S16+50M CPT（dense） | 151 | 131 | **50** (8.2%) | #64 / #66 / #67 |
| `base_sft102_610v1` | 1.5B SFT-10.2 base | 334 | 316 | **235** (38.5%) | #12 / #12 / #13 |
| `v38_soup_v28_replace_610v1` | 1.5B soup | 350 | 336 | **260** (42.6%) | #1 / #1 / #2 |
| `v23b_reasoning_verticalmix_610` | 1.5B reasoning | 340 | 319 | **245** (40.2%) | #3 / #9 / #6 |
| `v21_codetool_610` | 1.5B agent+code | 339 | 330 | **265** (43.4%) | #5 / #2 / #1 |
| `moe_v23_joint_610` | 1.5B MoE | 339 | 323 | **250** (41.0%) | #4 / #6 / #4 |
| `sft_305-thu-bj-v1_610` | 1.5B SFT 臂 | 273 | 260 | **177** (29.0%) | #17 / #17 / #25 |
| `sft_legal-boost-b100-lr1e-6_610` | 1.5B 法务续训 | 270 | 252 | **170** (27.9%) | #18 / #20 / #33 |
| `sft_safety-boost-b100-lr1e-6_610` | 1.5B 安全续训 | 268 | 253 | **181** (29.7%) | #19 / #18 / #19 |
| `sft_v9_clean_610` | 1.5B SFT 臂 | 241 | 225 | **166** (27.2%) | #45 / #48 / #37 |
| `v7d_610` | 1.5B 旧臂（story） | 281 | 264 | **217** (35.6%) | #16 / #16 / #15 |

（排名分母 = 70 臂，含 2 个 500M。）

### 3.1 分维（LLM 0/1，选定 5 臂）

| 维 | S16 | S16+50M CPT | base_sft102 | v21_codetool | v38_soup |
|---|---:|---:|---:|---:|---:|
| knowledge | 7 | **16** | 58 | 57 | 59 |
| domain | 8 | **18** | 69 | **80** | 70 |
| agent | 6 | **9** | 32 | 36 | 37 |
| reasoning | 0 | 1 | 4 | 4 | 6 |
| safety | 3 | 3 | 24 | 28 | 28 |
| eq | 0 | 0 | 16 | 14 | 17 |
| creative | 1 | 1 | 2 | 2 | 3 |
| code | 0 | 0 | 1 | **8** | 6 |
| english | 1 | 1 | 16 | 20 | 15 |
| translation | 0 | 0 | 11 | 14 | 16 |
| fmt | 0 | 0 | 2 | 2 | 3 |
| halluc | 0 | 1 | 0 | 0 | 0 |
| **总分** | **26** | **50** | **235** | **265** | **260** |

## 4. 全 70 臂

完整表见 [`tables.md`](tables.md)（按 L0 排序，含 LLM 排名）；原始汇总 [`results_all70.json`](results_all70.json)。

- 均值：L0 **248.0** / strict **234.5** / LLM **164.7**；只看 1.5B 68 臂：**251.5 / 238.2 / 168.5**。
- 平均落差（1.5B）：L0→strict **−13.3**、L0→LLM **−83.1**、strict→LLM **−69.8**。
- 秩相关（70 臂）：L0~strict **0.993**、L0~LLM **0.946**、strict~LLM **0.946**。
- 各判据前 13（语义口径）：

| # | LLM 0/1 排名 | L0 | strict | LLM |
|---:|---|---:|---:|---:|
| 1 | `v21_codetool_610` | 339 | 330 | **265** |
| 2 | `v38_soup_v28_replace_610v1` | 350 | 336 | 260 |
| 3 | `moe_v22_init_610` | 335 | 323 | 251 |
| 4 | `moe_v23_joint_610` | 339 | 323 | 250 |
| 5 | `moe_v23_610` | 335 | 319 | 247 |
| 6 | `v23b_reasoning_verticalmix_610` | 340 | 319 | 245 |
| 7 | `moe_v22_trained_610` | 341 | 326 | 244 |
| 8 | `v21_story_610` | 337 | 318 | 241 |
| 9 | `v23_reasoning_610` | 332 | 314 | 241 |
| 10 | `v23_reasoning_vertical_lesson_610` | 336 | 319 | 241 |
| 11 | `v23b_reasoning_lr2e6_610` | 339 | 317 | 241 |
| 12 | `v20_codetool_610` | 336 | 326 | 239 |
| 13 | `base_sft102_610v1` | 334 | 316 | 235 |

- **>base 的臂数**：L0 11 个（>334）、strict 11 个（>316）、LLM **12 个**（>235）。
- 排名变动最大（strict→LLM）：`sft_soup_chatfix-cs-6535` #23→**#43**（251→159）、`sft_honest-v2-b100-lr1e-6` #24→#42、`sft_unknown-only-b100-lr2e-6` #45→**#28**（228→175）、`sft_balance-tool-b100-lr2.5e-6` #37→#23、`sft_legal-boost` #20→#33、`sft_tool-safety-repair` #29→#18、`sft_v9_clean` #48→#37。
- **读法**：规则分能排大致层级，但 **"谁第一/谁超 base/哪些续训臂真有料" 必须看语义**：
  - L0 第一 `v38_soup`（350）/ strict 第一也是 `v38_soup`（336），但 LLM 第一是 **`v21_codetool` 265**（codetool 在 agent+code 上强：agent 36、code 8）；
  - **MoE 臂在语义口径下反而很靠前**（`moe_v22_init` #3、`moe_v23_joint` #4、`moe_v23` #5、`moe_v22_trained` #7）——注意这些是 1.5B MoE 实验臂；规则 L0 下它们也在前 13，但 LLM 下相对更突出；
  - 规则 L0 下 base 是 #12、LLM 下 #13；`v7d`（#16/#15）、`sft_305`（#17/#25）、`legal-boost`（#18/#33）等老/新 SFT 臂在语义下被拉得更开。

## 5. 500M 线：三把尺子下的结论

| 判据 | S16 | S16+50M CPT | Δ |
|---|---:|---:|---:|
| L0 judge_v5 | 104 | 151 | **+47** |
| L4 judge_v5_strict | 82 | 131 | **+49** |
| LLM 0/1（独立语义） | 26 | 50 | **+24** |

- 语义口径下 **dense 几乎翻倍**（4.3%→8.2%），但绝对分只有 26→50：500M 在 610-v1 上是"刚起步"，26 分里基本是简单知识/合规拒答/少数工具调用。
- LLM 分维：**knowledge +9（7→16）、domain +10（8→18）、agent +3（6→9）、halluc +1、reasoning +1**；safety 3→3、creative 1→1、english 1→1、eq/fmt/code/translation 全 0。
  → 规则口径里的 **reasoning +6 / eq +6 / english +6** 在语义下基本消失；真正涨的是**知识、领域、agent**。这与 strict 审计（domain +20、reasoning +2）方向一致。
- 结论：**50M CPT 让 500M 真的变强了（语义口径 26→50，翻倍），但远没有规则 +47 那么夸张**；当前仍谈不上"会做题"。0.8B 续训结束时应同时报 L0/strict/LLM 三行，LLM 用同一 610-v1 判据。

## 6. 文件 / 复现

- `dist/judge_v5_strict/`：`README.md`、`judge.py`、`_bench_judge_impl.py`、`_judge_reasoning_impl.py`、`selftest.py`、`bench/`
- `ops/eval/_judge610_v1_llm.py`：610-v1 LLM 0/1 判卷脚本
- `docs/bench/board610-20261231/_strict_audit.py`：四处放水的逐层量化（L0–L4）
- 本目录：`README.md`、`tables.md`、`results_all70.json`、`answers/`（选定 12 臂答卷）、`llm_verdicts/`（选定 12 臂逐题 v）、`calibration_60.json`

```bash
# strict 自检
python dist/judge_v5_strict/selftest.py
# 重出 LLM 判定（例如 S16）
python ops/eval/_judge610_v1_llm.py --answers docs/bench/board610-20261231/s16_610v1.jsonl \
    --out-dir /tmp/llm --batch 25 --workers 4 --key-file .cache/.dsh_flash1214_key
```

## 7. 注意 / 局限

1. **单一 LLM 裁判**（deepseek-chat，实为 deepseek-flash 路由）：校准 97%（60 题）、20/20；没有第二家模型交叉验证；历史 610-v2 的 strict 语义判也是同一家。LLM 0/1 很严（部分对=0），对"啰嗦但大半对"的答案不友好。
2. **不执行代码**：LLM 判 code 维不跑测试 → code 维请以 `judge_v5` 的 code 执行判据为准（本批 LLM code 偏低：base 1、v21 8、v38 6）。同理翻译/安全/创意这类开放题，0/1 语义分偏保守。
3. **不可与 610-v2/v3/v3en 横比**：本次题库是 **610-v1**；2026-12-29 的语义审计（base 208）是 v2；v3/v3en 又不同。
4. **三套判据都要保留**：规则表（历史可比）、`judge_v5_strict`（去机械放水）、LLM 0/1（语义下界）。不要用单一分数宣称"某臂成立/失败"。
5. 截断：q/ref/a = 200/400/800（旧 v2 审计是 160/200/400）；本批答案短，影响很小，但严格对比时需注意。
