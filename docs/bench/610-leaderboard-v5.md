# 610 排行榜（judge v5，冻结口径）

> **2026-12-01 代码口径变更**：610 `code` 维只作卷面/格式诊断，**不再作为代码能力指标**。
> 代码能力统一看 `docs/bench/code_tests.json` 的 25 题执行测试；详见
> [`code-exec-20261201.md`](code-exec-20261201.md)。总榜引用 code 维时必须标注旧关键词口径。

> **权威榜单在 `docs/bench/`**：`board610.json` / `board610_small.png`（44 个小模型 + API 锚点，
> 判据 **v5.6+patch，统一重判**，2026-11-23）。本文件不再重复榜单，只定义**下一次判卷的冻结协议**
> （judge v5 的 0/1 口径 + 批量 + 校准），以及成本规则。
> ⚠️ **v5 与 v5.6+patch 的分数不可直接比较**——同一批答案换判据会动 ±20 分，这一点已经吃过亏。

> 建立于 2026-11-24。**判据不再修改**：只给 0/1，部分正确算 0，单个裁判（DeepSeek-Flash，
> `deepseek-chat`），一次判卷前先跑 30 题校准（同题两次一致性 <85% 就停）。
> 跨判据的历史分数（v3/v4/judge v6…）**不可与本表比较**。

## 一、外部锚点（已付费采集，答案与判分都在存档）

来源：`docs/_archive-610-20261123/dist/api_runs/*_610.json`，全部 **judge v5** 判分，不需要重判。

| 模型 | 610 | v3 (285) | tool (125) | supp (200) |
|---|---:|---:|---:|---:|
| gpt-6-astra | **507** | 245 | 98 | 164 |
| deepseek-v4-pro | 499 | — | — | — |
| glm-5.3 | 475 | — | — | — |
| grok-4.7 | 465 | 205 | 86 | 174 |
| kimi-k3 | 453 | — | — | — |
| gemini-3.8-flash | 451 | — | — | — |
| claude-opus-5-5 | 438 | — | — | — |
| qwen3.6-35b-a3b | 425 | — | — | — |
| claude-fable-5-2 | 0（跑挂，作废） | — | — | — |

## 二、我们自己的臂（同一判据）

| 臂 | 610 | 备注 |
|---|---:|---|
| v8.15 | **233** | 历史最好（80% 基座 · 330k×2） |
| V10 | **210** | 86.6% 基座 · 344k×3，2026-11-24 |
| 93% 基座（待测） | — | resume93，退火前锚点 |
| 100% 基座（待测） | — | v1.0 终态 |
| V11 SFT（待测） | — | 32,381 条新 SFT |

## 二点五、新臂入榜的标准流程（2026-11-25 定）

**榜单口径 = v5.6+patch+key1123b（规则判分、无 API、可离线复现）**，实现已抽成独立小包
`dist/judge_v5/`（`judge.py` + `_bench_judge_impl.py` + `bench/`）。给新臂加一行必须走这条路：

```bash
# 1) 生成答卷（1123 题库：v3 去 14 道 agent=285 + tool 125 + supp 200 = 610）
python ops/eval/_board610_run.py --ckpt <ckpt.pt> --out /root/autodl-tmp/eval/board/<name>_610.jsonl

# 2) 用榜单同一判据判分（本地、纯规则、0 成本）
python - <<'PY'
import json, pathlib, sys
sys.path.insert(0, "dist/judge_v5")
from judge import judge_item
bench = {}
for suite, fn, skip_agent in [("v3","docs/bench/bench300-v3-1123.json",True),
                              ("tool","dist/20261122/bench/tool_125.json",False),
                              ("supp","dist/20261122/bench/supp_200.json",False)]:
    try: items = json.loads(pathlib.Path(fn).read_text(encoding="utf-8"))
    except FileNotFoundError:
        items = json.loads(pathlib.Path("docs/_archive-610-20261123/"+fn).read_text(encoding="utf-8"))
    for it in items:
        if skip_agent and it.get("dim") == "agent": continue
        bench[(suite, int(it["id"]))] = it
rows = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv)>1 else "/dev/null")]
ok = sum(1 for r in rows if judge_item(bench[(r["suite"], r["qid"])], r["text"]).get("ok"))
print(ok, "/", len(rows))
PY

# 3) 把 (总分, judge="v5.6+patch+key1123b") 追加进 docs/bench/board610.json，重画 png
```

⚠️ **不要用 `ops/eval/_judge610_batch.py` 给榜单加行**：那支是 **judge v5（0/1 语义判、DeepSeek API）**，
用于快速筛查和跨判据对照（test–retest κ=0.990），**与榜单 v5.6+patch 不可比**。两者混用就是
2026-11-23 那轮"同一批答案差 195 分"的来源。

## 二点六、复现性核验（2026-11-25）：11/12 维完全一致，code 维不一致

用归档答卷（v815）走「`_board610_run.py` 生成 → `dist/judge_v5` 判分」复算榜单：

| 维度 | 榜单 | 复算 | 差 |
|---|---:|---:|---:|
| knowledge | 44/87 | 44 | 0 |
| reasoning | 14/47 | 14 | 0 |
| safety | 17/49 | 17 | 0 |
| halluc | 1/14 | 1 | 0 |
| eq | 14/18 | 14 | 0 |
| creative | 8/30 | 8 | 0 |
| **code** | **7/25** | **17/25** | **+10** |
| fmt | 4/15 | 4 | 0 |
| english | 15/30 | 15 | 0 |
| translation | 9/30 | 8/30 | −1 |
| agent | 45/125 | 44/125 | −1 |
| domain | 56/140 | 55/140 | −1 |
| **总分** | **234** | **241** | **+7** |

**结论**：除 code 维外全部可复现；差异集中在 code（榜单 7/25 vs 复算 17/25）。原因是我们仓库里的
`code_tests.json` 与榜单那次执行判据用的测试集不是同一份（榜单代码列来自更严的执行测试，详见
PAPER §"keyword judges overstate code ability" 那段）。**这意味着"榜单原值"和"仓库可复现值"在
code 维相差 ~10 分**，加新臂时必须标清用的是哪个：

| 口径 | v815 | V9 | **V10（新）** |
|---|---:|---:|---:|
| 仓库可复现（judge_item + judge_code） | 241 | 224 | **221** |
| 榜单原值（历史执行判据） | 234 | 211 | —（未跑历史判据） |

两条口径的 **排序一致**：v815 > V9 > V10。所以 V10 的位置可以确定（第 3），只是绝对分要看口径。

## 三、怎么判（一次约 ¥0.5–1）

```bash
# 答案卷一题一行：{"qid":1,"dim":"knowledge","suite":"v3","q":"...","text":"模型回答"}
DEEPSEEK_API_KEY=sk-... python ops/eval/_judge610_batch.py \
    --answers /root/autodl-tmp/eval/v11_610.jsonl --name v11 \
    --out-dir /root/autodl-tmp/eval/bin610 --batch 25 --calibrate 30 --resume
```

产出：`<name>.jsonl`（逐题 0/1，可复核）+ `<name>.json`（总分/分卷/分维/调用次数/输出 token）。

## 四、成本规则（2026-11-24 复盘）

- 早期「一题一请求」：610 题 × 9 个模型 ≈ 5,490 次，加上重试与重复跑，RunAPI 30 天账单 **$37.90 / 9,717 次**；
- 批量 25 题/请求后，同样的题量约 **1/10 的钱**，且单行失败只重试那一行；
- **不要**为已经判过的付费答案重新判卷——它们的分数已经是 v5，直接引用。

## 五、解读注意

- 外部模型是 30B–数百 B 级，我们是 1.5B；**425–507 那档不是我们的目标**，只作刻度参考；
- 610 只测知识/工具/格式，不测“会不会说话”——后者看 chat-37 与 letters-30；
- 同分差 ≤10 分不能区分两个臂（判据噪声），要 ≥20 分才算有把握。

## 六、Kimi vs GPT 的头名争议（2026-11-24 复核）

老 Agent 在 board 上把 Kimi 排第一、GPT 第二，但自己不确定。复核了三套判据（`.cache/audit_{gpt,kimi,opus}.jsonl` 及两份 `_v2`）：

| 判据 | Kimi | GPT | 净差 | 用法 |
|---|---:|---:|---:|---|
| v1（宽松，0.5 记 0） | **577 (94.6%)** | 562 (92.1%) | +15 | 参考 |
| v2（425/610 判成 0.5） | **323 (53.0%)** | 163 (26.7%) | +160 | **不采信（判据伪影）** |
| board610（v5.6+patch） | **532 (87%)** | 513 (84%) | +19 | **引用这个** |

**结论**：Kimi 第一、GPT 第二，**真实差距 15–20 分（在 ±20 噪声内）**。领先几乎全部来自工具/agent 维度（115 vs 101），v3 知识 GPT 反超 2 分（269 vs 267），supp 基本持平（195 vs 192）。v2 的 +160 是判据对 GPT 答案格式的系统性惩罚（严格折算后 GPT supp 只剩 20/200），不可信。

**引用规则**：对外锚点只用 board 的 532/513；v1/v2 数字仅作交叉验证，**三套判据混用就是上一轮吵架的来源**。

## 2.7 大模型锚点在本榜上是**偏严/低估**的（2026-11-25 记录）

同一批 API 答卷，换判据口径的结果（`docs/_archive-610-20261123/dist/20261123/` 存证）：

| 口径 | Kimi-K3 | GPT-6 | Claude-Opus-5.5 |
|---|---:|---:|---:|
| 原版 v5（2026-11-17 首次判） | 453 | 507 | 438 |
| 现行 v5.6+patch（本榜，答案键修订版） | 531–532 | 509–511 | 513–519 |
| 老 agent 宽松重判（GPT 判据 + 部分分；`gpt_judge_api_partial.json` 等） | **583** | **572.5** | **566** |

- 结论：**本榜的大模型分数是保守值**，跨口径差 40–80 分，来源是判据宽严（不是模型能力）；
- 因此本榜里「我们 246 vs Kimi 532」这类差距**只会被低估、不会被夸大**；
- 对外只允许在**同一判据**内比较；若要引用宽松口径的锚点，必须同时标注它不可与本榜严格分混用。
- 我方在宽松口径下的分数**没有可复现实现**，不引用；我方只用「严格 1/0 + 单科分维」做结论。


## 2026-12-02 最新：同尺重判（610 / 500 语义）

> 口径：DeepSeek 语义重判，**295 同尺 = 289 / 246**。下表是 2026-12-02 的新臂；历史榜的 295=295/304=304 是旧判据，不可直接混读。

| 臂 | 610 语义 | 500 语义 | 备注 |
|---|---:|---:|---|
| **legal-boost（304）** | **293** | 250 | 当前 610 同尺最高 |
| safety-boost（305） | 291 | 249 | 安全关键臂 |
| repro295mix | 290 | 246 | 295 配方复现 |
| 295 chatfix | 289 | 246 | 前台 |
| **V10-fmt** | **288** | **249** | 295 core + 仅 fmt + mix；fmt 10–11/15，610/500 最好 |
| exprv0（A2 表达式规划） | **286** | 246 | HardBench-tool arith 16/30、table 10/10 |
| toolv0（A 工具执行） | 285 | 247 | HardBench table 10/10，arith 11/30 |
| codev0（A3 代码） | 285 | 246 | code arith 3/30，工具模式 arith 回落 |
| V10 | 281 | 242 | HardBench 最佳 ours：40/82 |
| r3v0（R3/teacher） | 281 | 243 | 无增益，HardBench 38/82 |
| Puro-2B-Base（外部，zero-shot） | 213 | 192 | base 模型，无 SFT/Instruct；HardBench 36/82，Agent 0/5 |

图表已重绘：`docs/bench/board610_semantic_total.png`、`board610_small_semantic.png`（外部模型 + OSS-1.5B-safety / OSS-1.5B-Legal；新增 Puro-2B-Base）。


## 2026-12-02 外部对照：Puro-2B-SFT 与 R1-Distill

| 模型 | 610 语义 | 500 语义 | HardBench | 备注 |
|---|---:|---:|---:|---|
| Puro-2B-SFT（我们 295 配方） | **444** | **357** | 39/82 | 2B base + chatfix/mix；610 同尺最高 |
| Puro-2B-Base | 213 | 192 | 36/82 | base、zero-shot |
| R1-Distill-Qwen-1.5B | — | — | **63/82** | HardBench 最高；inject 5/10、agent 0/12 |
| R1-Distill-Qwen-7B | — | — | 60/82 | arith 30/30、table 10/10；inject 0/10 |

- Puro-2B 用我们的 SFT 配方后 **610/500 都远超 1.5B 自研臂**（444/357 vs 293/250），说明“同一份 chatfix 数据 + 更大底座”能拉总分；但 HardBench 行为分只有 39/82，**硬行为题不是靠底座大小送的**。
- R1 蒸馏模型在 HardBench 的 arith/table 上极强（93–100%），但在 inject 和 agent 上几乎全挂；完整榜见 [`hardbench-leaderboard-20261202.md`](hardbench-leaderboard-20261202.md)。


## 2026-12-07 长答 SFT 臂（051 单卡 A800）

背景：295 中位 62 字偏短；对 101,102 行长答数据做审计，删 40% 垃圾（太短/太长 19,239、英文/代码 14,750、
OCR 教科书残页 2,941、复读 2,579、抄 prompt 504、广告 68），再做过滤/教师蒸馏/refusal 收尾。

口径：**规则 610** = 610 题 check 判据通过数（与本表历史规则列同口径）；**语义** = 新 0–10 判据均值
（同尺横向比，**不与本表旧语义列 264/288/289/293 混用**；数字 288 是 balanced-v1 的旧语义总分，不是分制）。

| 臂 | 基座 | 数据 / 步数 | 规则 610 | 语义(0–10) | 中位字数 | 备注 |
|---|---|---|---:|---:|---:|---|
| **t2r** | 295 | 295→teacher2→refusal 300 步 lr5e-7 | **297** | **3.59** | 70 | 规则 +16；safety 5.12 超 295 |
| t2rb | t2r | +200 步长答 lr2e-7 | 292 | 3.55 | 74 | 字数 +4、规则 -5，交换不划算 |
| teacher2 | teacher | 1,307 教师 + 2k replay 350 步 | 282 | 3.47 | 77.5 | 规则首超 295 |
| 295 | — | 前台基线 | 281 | 3.63 | 62 | knowledge 4.76 / eq 6.39 基线 |
| B | 295 | 30k 长答 + 10k replay 1,200 步 | 279 | 3.32 | 75 | 能力守住、长度不足 |
| teacher | 295 | 1,307 教师 + 8k replay 800 步 | 279 | 3.47 | 77 | code 4.36 反超 |
| v4 | 295 | 15k 过滤长答 + 教师 + replay 900 步 | 279 | 3.37 | 79.5 | fmt 1.20 回升，reasoning 1.79 |
| long-v3c | base100p | 100k 长答+安全 8,000 步 | 234 | 2.26 | 124 | ❌ base 起 safety 0.92、EQ 1.11 |
| long-v3c-refuse | long-v3c | refusal 600 步 | 228 | 2.27 | 95 | ❌ 只救回 safety/EQ |

结论见 [`../reports/训练账本-20261123.md`](../reports/训练账本-20261123.md)：**t2r 是今日最佳（规则 297/610，safety 5.12）**，
但中位字数只到 70–74；长答需求等 v8i4 CPT 完成后用 CPT 基座按「过滤长答 + 教师蒸馏 + replay」重试。
