# 统一语义尺（2027-01-02）：610-v3en 的“语义”= hybrid 历史（300 多那套）

> 用户决定：**用 300 多那个语义**，即旧榜的 hybrid historical 语义口径；不再同时把“独立严格 0/1”和“独立历史 rubric”都叫“语义”。本文定义唯一语义口径，并把 CPT v3 / raw 臂重新按同一口径算一遍。

## 1. 定义

**统一语义分（hybrid historical，300+ 口径）**：

1. 主规则 `judge_v5.6+patch+key1123b` 判为通过（1）的题 → **保留 1**；
2. 规则判为失败的题 → 用 **历史 2026-11-26 语义 rubric** 重判（`ops/eval/_judge610_batch_v2_hist.py`，0/1，DeepSeek chat，temperature 0，batch 25，q/ref/a 截断 160/200/400）；
3. 总分 = 规则通过题 + 规则失败题中历史 rubric 判对的题。

这就是 610-v1 的 **367（SFT-10.2）/ 380（SFT-Soup）** 与 610-v3 的 **353（base）/ 372（v28_replace）** 所用的协议。它不是“全题重判”的独立历史 rubric，也不是严格 0/1 下界。

**并列报告但不叫“语义”**：

- **独立严格 0/1 下界**：`ops/eval/_judge610_batch_v2.py`，全 610 题独立重判，部分对=0。这是质量下界。
- **独立历史 rubric**：`_judge610_batch_v2_hist.py` 全 610 题独立重判（不保留规则通过）。作为次要稳健性检查。
- **规则 strict（`judge_v5_strict`）**：去掉规则放水的规则稳健性检查。
- **hybrid strict**：不作为主口径；本轮不使用。

注意：hybrid historical 保留了规则通过题，因此会继承规则的 echo 误杀/关键词放水；所以**不能把统一语义分单独当真实正确率**，必须同时看独立严格 0/1 下界与专项指标。统一语义分的优点是：(a) 与旧榜 300+ 语义可直接对齐；(b) 不把“部分对=0”的严格下界误当语义分；(c) 同一批答案 + 同一日期重算，内部可比。

## 2. 为什么必须同批重算（判官漂移）

同一份 SFT-10.2 base 答案在 610-v3 与 610-v3en 的 604 道共同题上**逐字相同**（仅 6 道替换题不同）。旧 610-v3 14 臂语义判（2026-12-29）的 hybrid 历史是 base 353 / v28_replace 372；2027-01-02 同一协议在 v3en 上重算得到 base（raw SFT-10.2）362 / raw SFT-Soup 376。6 道替换题最多贡献 +6；其余差异来自**判官跨日期漂移/批间波动**（同一 base 的独立历史分也从 243 变为 254）。所以：

- 旧 610-v3（2026-12-29）的 353/372 等语义分保留为**历史 run**；
- 新 610-v3en 的语义分全部用 2027-01-02 同一批 API run（本文表）；
- **不同日期、不同 board、不同 judge 的语义分不能直接相减**。

## 3. 610-v3en 统一语义结果（2027-01-02 同批）

规则 = `judge_v5.6+patch+key1123b`；语义 = hybrid historical；独立严格/独立历史为同一批 API run。所有答案均为 610-v3en、610 行。

| 模型 | 规则 | **统一语义（hybrid 历史）** | 独立严格 0/1（下界） | 独立历史 rubric | 备注 |
|---|---:|---:|---:|---:|---|
| raw 233k base | 317 | **347** | 225 | 247 | 未做 SFT 的 raw base |
| CPT v3 base | 315 | **341** | 220 | 244 | 1.0B CPT 后、SFT 前 |
| SFT-10.2 raw | 334 | **362** | 217 | 254 | 已发布基线 |
| SFT-10.2 on CPT v3 | 339 | **363** | 218 | 253 | Treatment 1 final；step5000 规则 340 |
| V21 code/tool on CPT v3 | 331 | **353** | 221 | 257 | CPT 重训 V21 |
| V42b-GSM on CPT v3 | 335 | **358** | **247** | 264 | GSM8K-100 17/100 |
| SFT-Soup on CPT v3 | 331 | **355** | 230 | 261 | 0.40 SFT-10.2 + 0.12×5 组件（CPT 重训版） |
| SFT-Soup raw（已发布） | 354 | **376** | **255** | 281 | 对照：raw base 上的 5 组件合并 |

判读：

- **统一语义下 CPT 臂排序**：SFT-10.2 on CPT **363** > V42b **358** > SFT-Soup **355** > V21 **353** > CPT base **341**。规则排序（339 / 335 / 331 / 331 / 315）与语义排序基本一致，SFT-10.2 on CPT 最高；`V42b-GSM` 是规则/语义都靠前的专项臂；`SFT-Soup on CPT` 语义 355、低于 SFT-10.2 on CPT 8 题。
- **CPT 是否值得**：SFT-10.2 on CPT 363 vs raw SFT-10.2 362（+1）；CPT base 341 vs raw base 347（−6）。语义下 CPT base 略伤、SFT-10.2 重训后回到 raw 水平；规则下 SFT-10.2 on CPT 339 vs raw 334（+5）。两把尺子都说“基本持平/略抬”，不是大幅增益。
- **Soup 在 CPT 上没有迁移**：SFT-Soup on CPT 355 vs raw SFT-Soup 376（**−21**）；规则也是 331 vs 354（−23）。CPT 上重训的 5 个专家 + 合并配方没有复制 raw base 的 soup 收益；这与“CPT 后各专家变弱/配方体重标定”一致，需要看 per-dim。
- **规则 339/331 与语义 363/355 的差距**：统一语义把规则通过题保留，所以高于规则；不能把 363 当“真实正确率”，它只是旧榜可比口径。独立严格 0/1 下界低得多（SFT-10.2 on CPT 218、Soup 230、V42b 247）。
- **严格下界与统一语义分歧**：独立严格 0/1 下 V42b 最高（247），SFT-10.2 on CPT 只有 218；统一语义下 SFT-10.2 最高（363），V42b 358。两把尺子的共同结论是 **V42b 在两种口径都强**；SFT-10.2 的领先只在统一语义/规则口径下成立。严格下界同批同模型不同日期会漂移（本轮 SFT-10.2 on CPT 218 vs 之前 run 226），所以不能单独用它做 1–5 题级结论；统一语义因保留规则通过题，跨日期更稳。
- **V21 code/tool on CPT**：规则 331、统一语义 353，低于 SFT-10.2 on CPT 10 题；但 GSM8K-100 13/100 vs SFT-10.2 10/100。仍是专项臂，不是通用最佳。
- **V42b-GSM**：规则 335、统一语义 358、严格下界 247（8 臂最高），GSM8K-100 17/100；在 CPT 臂里是“通用 + 数学”折中最好的单臂候选之一。

## 4. 与之前数字的差异（必须说明）

- 旧 CPT 报告（`docs/bench/cpt-v3-1p5b-20270101/README.md`）里的 strict/historical 是**独立全题重判**的 strict/historical（例如 SFT-10.2 on CPT 226/253、Soup 232/263）；本轮统一语义改为 hybrid 历史（SFT-10.2 on CPT 363、Soup 355）。**两套不能混用，旧值只作独立重判参考。**
- 旧 610-v3 14 臂语义（2026-12-29）的 hybrid 356 均值等是历史 v3 run；本轮 v3en 重算只覆盖 CPT/raw 8 臂，不能直接与旧 14 臂数值相减。
- 统一语义的绝对分高于独立严格下界（可能高 100+ 题），这是协议差异（保留规则通过、历史 rubric 更宽容），不是模型突然变强。
- 规则 strict 数据见 `610-v3-ruler-audit-20270102.md`：14 臂均值 335→320.9；统一语义仍应同时看严格下界。

## 5. 复现

```bash
# 1) 历史 rubric 全 610 题重判（每臂约 50 秒）
DEEPSEEK_API_KEY=... python ops/eval/_judge610_batch_v2_hist.py \
  --answers /root/autodl-tmp/eval/board/<arm>_610v3en.jsonl --name <arm> \
  --out-dir /root/autodl-tmp/eval/sem_v3en/unified_hist --root . --bench-version v3en \
  --batch 25 --workers 4
# 2) hybrid 聚合：rule pass 保留，rule fail 取 hist verdict
python ops/bench/_hybrid_semantic_eval.py --answers <answers.jsonl> --name <arm> \
  --hist <unified_hist/arm.jsonl> [--strict <unified_strict/arm.jsonl>] --out <out.json>
```

本轮产物：`/root/autodl-tmp/eval/sem_v3en/unified_{hist,strict}/`（002）；本地 `.cache/cptv3_scores_verify/unified_hist/` 与 `*_hybrid.json`。脚本：`ops/bench/_hybrid_semantic_eval.py`。

（2027-01-02；统一语义尺定义与 CPT/raw 结果。后续所有 610-v3en 语义分按本协议报，独立 strict 作下界。）
