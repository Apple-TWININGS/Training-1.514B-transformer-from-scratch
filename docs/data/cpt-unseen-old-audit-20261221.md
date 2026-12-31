# cpt 旧料 unseen-old-material 审计（2026-12-21）

> 执行人：audit-knowledge；机器：002。只读审计：**不训练、不清洗、不改任何 002 原始数据、不 commit**。
> 审计对象：用户指定的 002 旧料候选（new4/mnbvc_clean、new4/zhwiki、new4/annual_report_clean、new4/reasoning_bins、fixed2/new_foreign_math、corpus-v21/dl_code、new4/megamath_bins、corpus-v21/megamath，及可选 dl_math/toolcall/webnovel）；同时重建历史训练消费账本并与实际用过的 profile 做 token 指纹比对。
> 本地脚本/样本：`.cache/cpt-unseen-audit/`；远端只读采样与 hash 索引临时目录：`<CKPT_DIR>/_unseen_audit/`（未动任何源 bin）。

---

## 0. 结论（先看）

**没有找到一个“训练账本无记录 + 指纹抽样 0 重叠”的、量大且干净的知识类旧料。** 六七个主要候选都能在历史 run/manifest 的**实际消费路径**里找到记录；有些还被重打包成别的 profile 多次使用。所谓“旧料＝新料”的印象主要来自：

1. **v21/v22 36B run 的配额是真实消费**：`mnbvc_clean` 4.40B、`wiki/dl_wiki_zh`、`annual_report` 0.50B、`math/megamath` 2.00B、`code/dl_code` 4.64B、`cot_math` 0.30B 等；36B 配方、质量报告、manifest 与实际 `.bin` 都能对上。
2. **v7 → v8i17 主训（45.825B，新增 7.425B）把数学/replay 与百科换成了 fixed2 的来源**：`new_foreign_math`、`replay_math`（**自 v8i4 的 `v8i4_replay_math_clean` 就是 `cot_bins + new4/reasoning_bins` 重打包**，reasoning_bins 占 66.9% token）、`new_math_zh`、`new_reason_zh`、`new_zh_mnbvc` 等；`new4/zhwiki` 就是 `zhwiki_clean` 的同内容原件（抽样全文 hash 599/600 相同），并在 v8i6–v8i17 的百科、code18d、fixed6 `new_wiki_k12` 里被用/被重打包。
3. **fixed2 → fixed6 的最后一次 233k 退火**：misc_math 权重 400.46M（按 token 占比分给 new_foreign_math / replay_math / new_math_zh / new_reason_zh，各约 0.21 遍）、new_zh_mnbvc 190.69M、new_wiki_k12 190.69M、new_encyclopedia 1.144B、replay_code 457.67M 等；manifest、日志、最终权重都对上。
4. 因此：**旧料不够 2.5B，更不够 5B 的“未吃过的干净增量”**；需要下载新料（或接受把已吃过的旧料做有意重复/回放，但那就不是“unseen”）。

**最值得“继续清洗/低暴露利用”的排序（不是“未吃过”证明，见 §3 口径）**：

| 排序 | 候选 | 低暴露/残差规模（raw） | 现实判断 |
|---:|---|---:|---|
| 1 | `corpus-v21/megamath`（`new4/megamath_bins` 同内容） | 36B `math` 配额 2.00B / 池 2.998B ≈ **0.667 遍**；约 1.0B token-window 未读 | 有使用记录、低暴露；但质量最脏（WARC/URL/QA/代码/短页/混合主题），严格清洗后估计 ~0.3–0.5B 可用，不值得当主粮 |
| 2 | `corpus-v21/dl_math`（可选） | 1.000B token，账本仅早期 replay_math 池里 ~1.1% 遍 | **不是数学，是 C++/Haskell 代码**；几乎未见但有标注错误，只适合代码桶（清洗后约 0.6–0.8B） |
| 3 | `new4/mnbvc_clean` 的未匹配残差 | 样本 600 中 32 篇（5.33%）不在 v21_mnbvc_clean ∪ fixed2 subset；外推 ≤~0.285B raw，清洗后 ≤~0.1–0.15B | 残差原文主要是**法院判决/PII、专利、微信公众号 SEO、搬家/赌博广告、FFFD**；很可能是 v21 清洗时故意过滤的脏文档，价值低 |

**明确排除“未吃过”的候选**：`new4/reasoning_bins`（v8i4 replay_math_clean 全文 600/600 命中，historical ~0.65 遍）、`fixed2/new_foreign_math`（同文件被用，~0.95 遍）、`new4/zhwiki`（zhwiki_clean 全文 599/600）、`new4/annual_report_clean`（同 raw 年报的 cleaned 重分段，30/30 的 64-token 前缀在 v21 annual 原文中找到）、`corpus-v21/dl_code`（36B code 直接消耗 4.64B>4.0B 池）、`new4/megamath_bins`（与已用 v21_megamath 全文 590/600、128-prefix 598/600 相同）。

---

## 1. 训练账本重建（本地文档 + 002 manifest/log）

### 1.1 依据的账本/文件（只读）

- 本地：`docs/data/10B-语料计划-20261130.md`（“v21/v22 基本吃光；new4 多数重打包/已用子集”）、`docs/data/anneal-corpus-fix-20261211.md`、`docs/data/anneal-code18d-audit-20261209.md`、`docs/data/code-fix-20261211.md`、`docs/data/code-clean-20261211.md`、`docs/data/text-fix-20261211.md`、`docs/data/MNBVC入库与全桶清洗-20261111.md`、`docs/data/pretrain-mix-ledger-20261210.md`、`docs/data/v8i-series-corpus-log-20261208.md`、`docs/data/v8i3-corpus-ledger-20261205.md`、`docs/train/36B-配方与审计-20261115.md`、`docs/train/002-20261113/quality_report.md`、`docs/HANDOFF-20261214.md`、`docs/sft/SFT账本-20261212.md`、`docs/status/v7-preflight-20261204.md`、`docs/status/v7-launch-20261204.md`。
- 002：`<CKPT_DIR>/corpus-v2-full-v8ianneal-fixed6/manifest.json`（v8ianneal-fixed6-grouped-20261213，14 profiles，`total_train_tokens=27,520,476,185`，`sum sample_weight=6,356,495,232`）；`.../fixed2/manifest.json`（v8ianneal-fixed3-20261211，35 profiles，sumw 6,356,495,232）；`.../code18d/manifest.json`（sumw 11,313,133,557.81）；`corpus-v2-full-v7`、`v8h`、`v8i`、`v8i2`…`v8i17` manifest；`corpus-v21/manifest.json` 与 `_manifest_v1.txt`；`<HOME>/_build_v21.py`；`<HOME>/_build_replay_math_clean.py`；`<HOME>/_v7_full*.log`、`_a3_fixed3.log`、`_a3_fixed5.log`、`_a3_fixed6.log`、`_a3_codetool.log`。
- 002 原始 `.bin` 只读；未运行训练、未写源目录。

### 1.2 Run 时间线（可复核）

| 阶段 | 依据/步数 | 实际 token | 语料视图与关键事实 |
|---|---|---:|---|
| **36B run**（v21+v22，约 11 月） | `docs/train/36B-配方与审计-20261115.md`；质量报告 `corpus-v21/...` | 36.0B 预算 | 23 桶；`mnbvc_clean` 4.40B、`wiki` 1.65B、`annual_report` 0.50B、`math` 2.00B、`code` 4.64B、`cot_math` 0.30B 等；`corpus-v21/dl_wiki_zh` 36 个 symlink **直接指向 new4/zhwiki**；`corpus-v21/megamath` 67 片=2.998B；`corpus-v21/dl_code` 22 片=4.501B；`corpus-v21/mnbvc_clean` 46 片=4.000B |
| **v7 → v8i17 主训**（corpus-v2-full-v7→…→v8i17） | `_v7_full*.log`；169,500→207,260 步；每步 196,608 tok | **7.425B**（新增） | 阶段（从日志+manifest）：v8i3 早期 169.5k–172.51k 0.592B；v8i4 172.51k–191.76k 3.784B；v8i5 0.448B；v8i5b 0.686B；v8i6 0.047B；v8i7 0.047B；v8i8 0.145B；v8i10 0.151B；v8i17 199.51k–207.26k 1.524B。v8i6 manifest 起 `new_encyclopedia` 含 **zhwiki_clean 36 片**（1.725B）；v8i4 起 `replay_math` 换成 `v8i4_replay_math_clean`（831.59M，构建脚本明确读 `cot_bins + new4/reasoning_bins`） |
| **code18d 退火**（`corpus-v2-full-v8ianneal-code18d`） | `_v7_full16_v8ianneal.log` 首段；207,250→211,750；33 profiles | **0.885B** | sum weights 11.313B；`new_encyclopedia` w=2.267B（57 片含 zhwiki 36）；`new_foreign_math` w=317.82M；`replay_math` w=537.01M；`new_math_zh` w=47.5M；`new_reason_zh` w=76.72M；`new_zh_mnbvc` w=449.34M；`replay_code` w=1.1727B（旧 1.2B 池，后来证明语法坏） |
| **v8ianneal-clean**（旧 truncated clean） | 同一日志第二段；211,760→223,130；33 profiles | **2.235B** | **旧 clean 池有头 200M 截断**：`new_encyclopedia` 旧池仅 199M（books 头部，维基尾部不可达）；`new_foreign_math` 旧池 195M、`replay_math` 819M、`new_math_zh` 86M、`new_reason_zh` 62.7M、`new_zh_mnbvc` 1.025B；`anneal-corpus-fix` §3 的 old effective passes：new_foreign_math 0.61、replay_math 0.25、new_math_zh 0.21、new_reason_zh 0.46、new_zh_mnbvc 0.16、replay_code 2.37（小池被多轮采样） |
| **fixed2/fixed3**（`v8ianneal-fixed2`） | `_a3_fixed3.log`；200,750→222,860；35 profiles；sumw 6.356B | **4.347B** | 数学 4 桶权重 **0**；`new_encyclopedia` w=2.415B（8 片 wiki2 1.3948B + 19 片 enc0x 738M + books 64.7M）；`new_zh_mnbvc` w=31.78M；`replay_code` w=508.5M；`new_foreign_code` w=190.7M；`new_foreign_en` w=286.0M |
| **fixed5**（短） | `_a3_fixed5.log` 223,000→223,000 起，仅到 223,270 | 小 | 被 fixed6 取代；不改变结论 |
| **fixed6 最终 233k base**（`v8ianneal-fixed6`） | `_a3_codetool.log` 207,968→233,078；`_a3_fixed6.log` 223,250→225,690 是同阶段中途日志；最终 ckpt step 233,078 | **4.937B**（207,968→233,078） | 14 profiles / 13 个合并组；`total_train_tokens=27,520,476,185`；`sumw=6,356,495,232`；逐 profile：`new_zh` 4.511B/1.735B、`new_encyclopedia` 2.198B/1.144B、`replay_code` 815.5M/457.7M、`new_foreign_code` 704.6M/171.6M、`code_pairs` 206.3M/228.8M、`extra_multilang_code` 610.3M/286.0M、`replay_en` 12.527B/317.8M、`new_foreign_en` 682.3M/254.3M、`new_zh_mnbvc` 940.4M/190.7M、`misc_cn_edu` 209.5M/400.5M、`misc_behavior` 968.4M/413.2M、`misc_math` 1.4827B/400.46M、`misc_domain` 98.1M/165.3M、`new_wiki_k12` 1.5659B/190.7M |
| **cpt_extra/math（2026-12-21，非训练）** | 本次另一任务产物 `cpt_extra/math/` | 240.23M token | 用已清洗的 `reasoning_bins` 124.50M + `new_foreign_math` 115.50M（正文 token）做数学 replay；这是**本审计之后的新用途**，不是历史训练；历史账本已显示这两源被吃过 |

> 说明：v7→v8i17 的 7.425B 是按日志首末 step 差×196,608 得到；与 `HANDOFF` 的 45.825B 总预算、`_a3_codetool.log`“已看 40.89B/45.81B”一致。36B 各桶配额来自 36B 配方文档，实际消耗以配额/池的比值给“遍数”，不把配额当实际采样数。

### 1.3 逐候选的历史消费记录与大致 pass

| 候选（002 路径） | 被哪个 run/profile 用 | 关键权重/池/步 | 大致 exposure（token 或遍） | 账本判断 |
|---|---|---|---|---:|
| `new4/mnbvc_clean`（top-level 46 bin：`mnbvc_a/b4/c_*`，5.3449B token，7.554961M docs；`out/` 22G 是 zst 原文非 token bin） | **36B** `mnbvc_clean`（`corpus-v21/mnbvc_clean`，4.0B 池；其 4.0B 是 candidate 的 clean 子集）；v8i4–v8i17 `new_zh_mnbvc`（1.041B 池，w 1.3B/版）；code18d w=449.3M；fixed2 w=31.8M；fixed6 w=190.7M | 36B quota **4.40–4.50B** / 4.0B ≈ **1.10–1.13 遍**；v8i→fixed6 的 `new_zh_mnbvc` 合计估算 **1.032B token ≈1.0 遍**（另 fixed6 0.148B） | ≥2 层消费；指纹：v21_mnbvc full **561/600=93.5%**，p13 96%；fixed2 subset **115/600=19.2%**；union **568/600=94.7%** | **已用/不是新料**；剩余 32/600=5.33% 未匹配，主要脏（见 §2/§4） |
| `new4/zhwiki`（36 bin `zhwiki_p0_*`，3.516GB，1.7582B token，1.594566M docs） | **36B** `dl_wiki_zh` 36 symlink→candidate，quota 0.50B；v8i6–v8i17 `new_encyclopedia` 含 `zhwiki_clean` 36/57 片（1.725B，权重 1.10→1.735/1.785B）；code18d w=2.267B；fixed6 `new_wiki_k12` 18/23 片来自 zhwiki（753.5M/1.5659B，w=190.7M）；fixed2/fixed6 `new_encyclopedia` 用 wiki2 8 片（1.3948B，w=2.415B/1.144B） | 36B 0.50B/1.758B≈0.284 遍；v8i6–17+code18d 的 zhwiki share 约 **248M token≈0.14 遍**；fixed6 wiki_k12 share 约 **71M token≈0.04 遍**；wiki2 使用约 1.61B token（1.16×1.3948B 池，但 wiki2 与 candidate prefix 62%） | 指纹：`zhwiki_clean` full **599/600=99.83%**；`fixed2_wiki2` full 81/600=13.5%、p13 62%；`fixed6_wiki_k12` full 296/600=49.3%、p13 62.2% | **已用/重打包**；直接/间接消费多轮；残差 ≤1/600，丢弃 |
| `new4/annual_report_clean`（4 bin `ann0_000/001, ann8_000/001`，0.900GB，450.20M token，2.38086M docs） | 36B `annual_report` quota **0.50B**（质量报告源 `corpus-v21/annual_report` 15 片 735.1M，13,362 docs；`new4/annual_report_clean` 是 11/11 重建的 cleaned 4 片版）；未在 fixed2/fixed6 manifest 中找到独立月份/annual profile | 36B quota 0.50B/735.1M raw ≈0.68 遍；若用 cleaned 450M 则≈1.11 遍 | 对 v21 annual 全文/前缀 hash **0/600**（因为 v21 是 55k token/篇整篇，候选是 187 token/段的 re-split）；但**抽样候选 30/30 篇的前 64 token 都能在 v21 annual 原文里按 token 精确找到（`bytes.find`）** | **同 raw 的 cleaned 重分段，不是新料**；未直接见到 `ann0_/ann8_` 被 manifest 引用的单独路径，但内容已消耗；不要当 unseen |
| `new4/reasoning_bins`（12 bin `reason_0001..0012`，1.111GB，555.337M token，342,563 docs） | v7–v8i3 `replay_math` 的 19-shard `replay_math_dedup2` 池（含 reason_0001..0012；1.689B 池，reasoning 占 555.3M/1.689B=32.9%）；v8i4–v8i17 `replay_math` = `v8i4_replay_math_clean`（831.59M，**构建脚本读 cot_bins + new4/reasoning_bins**）；code18d replay_math w=537M；fixed6 `misc_math` 的 replay_math 分量 w=400.46M×56.0% | `v8i4_replay_math_clean` 全量反查：342,556/342,563 篇 reasoning（99.998%）原样存在，占该 clean 池 **66.9% token（554.95M/830.08M）**；v8i4–v8i17+code18d+fixed6 的 replay_math 消费约 **0.64 遍** reasoning 等价，加早期直接池约 0.65 遍 | 指纹：对 `v8i4_replay_math_clean` full **600/600=100%**（p13/p64/p128 也 600） | **已吃（约 0.65 遍）**；不是“未记录”；其中 124.5M clean token 今年 12/21 又被本批 `cpt_extra/math` 取用 |
| `fixed2/new_foreign_math`（5 bin `new_cot_clean__part-000..004`，0.984GB，492.211M token，162,798 docs） | v8i6–v8i17（及 v8i3 起）`new_foreign_math` w=490M/版；code18d w=317.82M；fixed6 `misc_math` 的 new_foreign_math 分量（400.46M×33.2%） | canonical v8i/code18d 估算 366.0M + fixed6 约 103.2M = **469.2M token / 492.2M ≈0.95 遍**；fixed2/fixed3 权重 0 | 指纹：与 fixed2_new_foreign_math 全文 **600/600=100%**（同一文件/同 hash） | **已吃**；不是新料 |
| `corpus-v21/dl_code`（22 bin `dl_code-000..021`，9.003GB，4.5014B token，1,398,090 docs） | **36B** `code` 配额 **4.64B**（源 `corpus-v21/dl_code`，4.5014B 池→约 1.03 遍）；v8i4–v8i17 `replay_code`（旧 1.2B clean，code18d w=1.1727B，v8i17 w=1.0B）；fixed2/fixed6 `replay_code`（815.5M，w=508.5M/457.7M）是由 dl_code 重新 ast 清洗的子集 | 直接池 **≈1.03 遍**；派生 replay_code 消费另计（canonical replay_code 合计约 1.5B token/当前 815M 池高倍） | 指纹：对 `code18d_replay_code` full 0/600、p13 458/600=76.3%、p64 285/600=47.5%、p128 215/600=35.8%；对 `fixed6_replay_code` full 2/600、p13 274/600=45.7%、p64 115/600=19.2%、p128 100/600=16.7%（派生清洗，保留相同前缀） | **已吃**（直接+派生），不是新料 |
| `new4/megamath_bins`（raw 67 bin `mm_*`，6.689GB，3.3447B token，4.594384M docs） | 未直接进 manifest；是 `corpus-v21/megamath` 的 raw 前体；36B `math` 用 v21 过滤版 | 36B `math` 配额 2.00B / v21池 2.998B ≈ **0.667 遍** | 指纹：对 `v21_megamath` full **590/600=98.3%**、p13 600/600、p64 599/600、p128 598/600=99.7%；v21 自身 self-check 600/600 | **同内容已用（低暴露 0.667 遍）**；不是新内容；raw 中重复/噪声更多 |
| `corpus-v21/megamath`（过滤后 67 bin，5.997GB，2.9983B token，4.593663M docs；含 1 篇空文档） | **36B** `math` 配额 **2.00B**（源 `corpus-v21/megamath`）；v8i6–v17 的 math 权重被 new_foreign_math/replay_math 等取代；fixed6 不用 megamath | **0.667 遍**（2.00B/2.998B）；按独立随机窗口近似，未读 token-window 约 1.0B | self-check 600/600=100% | **有记录的低暴露池**；质量经本批 `cpt-extra-math` 审计偏脏；可作低暴露备选，不是 unseen |
| `corpus-v21/dl_math`（可选，4 bin，2.001GB，1.0003B token，267,009 docs；C++/Haskell 代码） | v7–v8i3 早期 `replay_math_dedup2` 含 `dl_math-000..003`（4/19 shards；dl_math 1.0B / 1.689B=59.2%）；v8i4 起被 v8i4_replay_math_clean 替代（构建脚本只读 cot_bins+reasoning_bins，不读 dl_math） | 早期 replay_math 消费约 18.9M token（v8i3 0.592B×3.2%）×59.2%≈**11.2M token=1.1% 遍**；之后无记录 | 指纹：对 code18d replay_code p13 4/600=0.7%，对 fixed6 replay_code p13 4/600；full 均 0 | **低暴露/大体未见，但不是数学知识，是代码**；不要当数学重洗；只可作代码桶候选 |
| `new4/toolcall_bins`、`toolcall_bins2`、`webnovel_bins`、`webnovel_bins2`（可选） | 无 36B/v8i/fixed6 CPT manifest 记录（非知识/行为资产） | toolcall 8.9M + 98.7M token；webnovel 142.8M + 218.5M token | 未纳入本次知识候选指纹主线（非知识） | 非知识；toolcall 属 SFT/行为格式，webnovel 属叙事；不建议计入知识 CPT 预算 |

> `corpus-v22/mnbvc_clean` 全部文件 0 字节（hash 索引 0 docs），不是可用替代；`corpus-v22/annual_report` 15 片有 token 但 **无 EOS**（0 个 EOS），不能按 EOS 文档流直接用；这也解释了 36B 年报实际主要看 `corpus-v21/annual_report` / cleaned 重建。

### 1.4 和 docs 结论的交叉核对

- `docs/data/10B-语料计划-20261130.md` 的“**v21/v22 已基本吃光；new4 多数重打包/已用子集**”与本次指纹一致：`new4/zhwiki`≈`zhwiki_clean`（599/600）；`new4/megamath_bins`≈`corpus-v21/megamath`（590/600）；`new4/mnbvc_clean` 93.5% 匹配已用 `corpus-v21/mnbvc_clean`；`new4/reasoning_bins` 100% 在已用 v8i4 replay_math_clean；`new4/annual_report_clean` 是已用 annual 原文的 cleaned 重分段。
- `docs/data/anneal-corpus-fix-20261211.md` 的“fixed2 建 fixed3 时把 21 个行为/数学/对话桶权重清零”正确；fixed6 又恢复了 `misc_math`（w=400.46M，含 new_foreign_math/replay_math/new_math_zh/new_reason_zh）与 `new_wiki_k12`、`misc_*` 等；所以**不能只看 fixed2 的 0 权重就说数学没吃过**（fixed2 0 权重只覆盖 fixed2 阶段；v8i 主训/ code18d / fixed6 都用了）。
- `docs/data/code-fix-20261211.md`/`code-clean-20261211.md`：fixed2/fixed6 `replay_code` 来自 `corpus-v21/dl_code`（经 ast 过滤），本次 p13 命中 45.7%/76.3% 与“重新清洗子集”一致；同时 36B code 直接用 dl_code 4.64B，故 dl_code 并非未见。
- `docs/status/v7-preflight-20261204.md`/`v7-launch-20261204.md`：v7 `replay_math` = new4 reasoning_bins + cot_math + dl_math（2.387B 池，0.17 目标 epoch）；后来 v8i4（`_build_replay_math_clean.py`）把 cot_bins+reasoning_bins 重打包成 831.59M 的 replay_math_clean，并一直是 v8i4–v8i17/code18d 的 replay_math；**不是“手误未使用”**。
- 与 `docs/data/cpt-extra-math-20261221.md` 的衔接：本批数学 replay 选择的 `reasoning_bins` 124.50M clean + `new_foreign_math` 115.50M clean 是 **历史已消费池的再清洗/再抽样**，不是 unseen；若目标是“未吃过的干净增量”，它们不能算新增旧料（只能算 re-use / 二次清洗）。

---

## 2. 候选盘点 + token 指纹重叠（002，2026-12-21）

### 2.1 方法（可执行脚本见 `.cache/cpt-unseen-audit/`）

- **抽样**：每个候选从全部 EOS 文档中均匀无放回抽 **600 篇随机全文文档**（固定种子 `2026122100 + 候选序号`；先按 shard 权重/文档数合并均匀抽 global doc index；样本覆盖全部 shard，覆盖数见下表）。同时记录长度、CJK 比、U+FFFD/PUA、chat/URL 命中与 head 文本。
- **指纹**：对每篇样本算 `blake2b-128(token bytes)` 的 **全文 hash** 与 **前 13 / 64 / 128 token 前缀 hash**（16 字节）；对每个**实际用过的同内容 profile** 建 **全量**文档 hash 数组（不是抽样）：共 13 个 used 视图/索引，最大 `corpus-v21/mnbvc_clean` 6,883,543 篇 / 3.993B 正文 token（全量 53s），`v21_megamath` 4,593,662 篇 / 2.994B token，`zhwiki_clean` 1,589,323 篇 / 1.724B token，`fixed2_wiki2` 1,187,765 篇 / 1.395B token，`fixed6_wiki_k12` 1,585,223 篇 / 1.608B token（含 manifest 外 1 个目录残留 shard），`fixed2_new_zh_mnbvc` 1,734,567 篇 / 0.939B，`v8i4_replay_math_clean` 1,510,194 篇 / 0.830B，`fixed2_new_foreign_math` 162,798 篇 / 0.492B，`code18d_replay_code` 369,899 篇 / 1.200B，`fixed6_replay_code` 264,160 篇 / 0.815B，`v21_annual_report` 13,362 篇 / 0.735B 等。
- **命中定义**：`full` = 整篇 token 序列 hash 精确相等；`p13/p64/p128` = 样本前 13/64/128 token 的 hash 精确相等。`full` 是“这篇的完整 token 序列已在 used 池里”；对“cleaned 后用于 another pool”的情况同时看 p13/p64/p128（前缀相同更宽松）。hash 全为 16 字节 blake2b（碰撞可忽略）。
- **自检**：`v21_megamath` 样本 vs 自己的全量 hash index = **600/600 full/p13/p64/p128**；`fixed2_new_foreign_math` 样本 vs 自己的 index = **600/600**；说明采样/索引实现正确。
- **置信区间**：600 篇均匀样本对 93–100% 比例 95% Wilson 半宽约 ±1–2pp（例如 561/600=93.5% CI≈91.0–95.3%；599/600 lower≈99.1%；600/600 lower≈99.4%）；对 ≤1% 的比例小样本只能给“≤0.5–1% 量级”的界限。

### 2.2 候选总表

> `可用估计` 指“按本次证据，仍可作为**新** clean 数据的 token 估计”，不含重复/已见；符号 `≈0` = 已吃/重打包，不建议再花清洗预算。数字来自 census + 抽样外推（标明者）；不是运行清洗后的实测（本任务按要求不清洗）。

| 候选（dir） | bins / bytes / token / docs | 样本 n（覆盖 shard） | 样本长度 mean/中位 | 最高命中 used profile（full / p13 / p64 / p128） | 判断 | 可用 clean 估计 |
|---|---:|---:|---:|---|---|---|
| **new4/mnbvc_clean** | 46 / 10.69GB / **5,344,903,740** / 7,554,961 | 600（46/46） | 664 / 352 | `v21_mnbvc_clean` **561/600=93.5%** / 96.0% / 94.0% / 93.8%；`fixed2_new_zh_mnbvc` 115=19.2%（subset）；**union 568=94.7%** | 已用（36B 1.1× + v8i/fixed6 subset ~1×）；剩余 32=5.3% 多为判决/PII/专利/SEO/广告 | **≤0.285B raw，实际 ≤0.10–0.15B clean；价值低** |
| **new4/zhwiki** | 36 / 3.52GB / **1,758,220,929** / 1,594,566 | 600（36/36） | 954 / 443 | `zhwiki_clean` **599/600=99.83%**；`fixed2_wiki2` 81=13.5% / 62.0% / 61.5% / 60.5%；`fixed6_wiki_k12` 296=49.3% / 62.2% / 57.0% / 54.0% | 已用/重打包（zhwiki_clean、wiki2、wiki_k12）；不是原始未用版 | ≈0（残差 1/600 ≈0.2%） |
| **new4/annual_report_clean** | 4 / 0.90GB / **450,203,929** / 2,380,860 | 600（4/4） | 187 / 111.5 | v21 annual full 0/600、p13 0（重分段使整篇/前缀不匹配）；**30/30 候选首 64 token 在 v21 annual 原文精确 substring 命中** | 同 raw 年的 cleaned 重分段；annual 已 36B quota 0.50B 消耗；不是新内容 | ≈0 |
| **new4/reasoning_bins** | 12 / 1.11GB / **555,337,279** / 342,563 | 600（12/12） | 1,689 / 557.5 | `v8i4_replay_math_clean` **600/600=100%**；该 clean 池 **66.9% token 来自 reasoning_bins**；历史约 0.65 遍 | **已吃**（v8i4–17、code18d、fixed6 replay_math）；非 unseen | ≈0（cpt_extra/math 另已用 124.5M clean，也是 re-use） |
| **fixed2/new_foreign_math** | 5 / 0.98GB / **492,211,157** / 162,798 | 600（5/5） | 2,992 / 2,933 | `fixed2_new_foreign_math` 600/600=100%（同一文件）；历史 ~0.95 遍（v8i/code18d/fixed6 misc_math） | **已吃** | ≈0 |
| **corpus-v21/dl_code** | 22 / 9.00GB / **4,501,398,271** / 1,398,090 | 600（22/22） | 3,177 / 1,503.5 | `code18d_replay_code` full 0 / p13 **458=76.3%** / p64 47.5% / p128 35.8%；`fixed6_replay_code` 2=0.3% / **274=45.7%** / 19.2% / 16.7% | 36B `code` 直接 4.64B≈1.03 遍 + replay_code 派生；已吃 | ≈0 |
| **new4/megamath_bins**（raw） | 67 / 6.69GB / **3,344,655,838** / 4,594,384 | 600（67/67） | 732 / 524.5 | `v21_megamath` full **590/600=98.3%** / p13 600=100% / p64 599=99.8% / p128 598=99.7% | 与已用 v21 过滤版同内容；raw 多重复/噪声；36B 0.667 遍 | ≈0（低暴露同内容，约 1B window 未读，需重洗；见 §3） |
| **corpus-v21/megamath**（过滤版） | 67 / 6.00GB / **2,998,322,510** / 4,593,663 | 600（67/67） | 698 / 529 | self 600/600=100%；36B `math` quota 2.00B / 2.998B=**0.667 遍** | 已记录、低暴露；质量脏（WARC/URL/QA/代码混合） | 低暴露可洗估计 **~0.3–0.5B**（高成本；非 unseen） |
| **corpus-v21/dl_math**（可选，实为代码） | 4 / 2.00GB / **1,000,267,185** / 267,009 | 600（4/4） | 3,854 / 1,370 | `code18d_replay_code` full 0 / p13 4/600=0.7% / p64 1/600；`fixed6_replay_code` 0/4/0/0；ledger 仅 v7–v8i3 的 replay_math 池含 4 片 dl_math，~1.1% 遍 | 大部分未见但**是 C++/Haskell 代码，不是数学**；只适合代码桶 | 代码 clean 估计 **~0.6–0.8B**（需 AST/语言过滤；非知识） |

**候选之外的补充**（可选/非知识，仅盘点，不计入知识预算）：

| 目录 | shards / bytes / 约 token | 内容 | 结论 |
|---|---:|---|---|
| `new4/toolcall_bins` | 1 / 17.8MB / 8.90M | `role: tool_response`、function schema、tool trace；JSON/指令格式 | 非知识；不纳入 CPT 知识预算（SFT/行为） |
| `new4/toolcall_bins2` | 2 / 197MB / 98.73M | 同上（更大） | 同上 |
| `new4/webnovel_bins` | 3 / 286MB / 142.8M | 中文网文（魔法/修真/战斗）；有版权/重复风险 | 非知识；叙事类另议，不混知识 |
| `new4/webnovel_bins2` | 5 / 437MB / 218.5M | 中文网文 | 同上 |

### 2.3 残差细节（new4/mnbvc_clean 的 32/600 未匹配）

- 用 v21_mnbvc_clean **∪** fixed2_new_zh_mnbvc 全量 hash 后，600 中 568 命中，32 未命中（5.33%）；residual tokens 合计 49,569（样本外推 ≤~0.285B raw）。
- 32 篇 head 人工抽读：大量是**法院判决/执行裁定（含姓名、出生日期、住址/身份证号等 PII）**、**专利**、**微信公众号 SEO/软文（含跟踪参数）**、**搬家广告/赌博体育广告（“雅博体育app”）、FFFD/乱码**，另少量普通新闻/问答（如“老板：来人啊，给我整一个20万亿参数Transformer…”）；多为 v21/v8i2 MNBVC 清洗时被过滤掉的那类文档。**即使花清洗预算，产出也很低且高风险（PII/法律）**——不建议作为“新料”。

### 2.4 典型证据（hash 命中摘要）

- `new4/zhwiki`：对 `zhwiki_clean` **599/600 full**；对 `fixed2_wiki2` 仅 81 full 但 p13 372/600（=同主题 cleaned 版，前缀保留）；对 `fixed6_wiki_k12` full 296/600（K12 切片进一步清洗/截断，前缀命中 373/600）。→ `new4/zhwiki` 的原件已用于 `zhwiki_clean`，不是未用 raw。
- `new4/megamath_bins`：对 `v21_megamath` full 590/600=98.3%，p13 100%，p128 598/600；`v21_megamath` vs 自身 600/600。→ raw/filtered 同源，只是过滤/去重版本差异。
- `new4/reasoning_bins`：对 v8i4 replay clean full 600/600；`_build_replay_math_clean.py` 明确 `for d in [cot_bins, new4/reasoning_bins]`，并实测 v8i4 clean 中 342,556/342,563 篇 reasoning、554.95M/830.08M token（66.9%）。→ 已吃。
- `corpus-v21/dl_code`：36B `code` 4.64B quota；派生 clean code 的 p13 命中 76.3%（code18d）/45.7%（fixed6），full 命中低（清洗改 token 序列），符合“ast 清洗后保留相同开头/子集”，不是未见。
- `new4/annual_report_clean`：v21 annual 13,362 篇 ×平均 55k token 的整篇流；候选 2.38M 篇×187 token 的 paragraph 段。整篇 hash 不等是重分段必然，但 30/30 候选 64-token 前缀逐字节在 v21 raw 找到。→ 同源已用。

---

## 3. “未吃过”的定义与 Top 3 / 预算建议

### 3.1 严格口径

> “没吃过”只能写：**训练账本无记录 + 指纹抽样 0 重叠**（且最好全量 0 重叠）；不能把“文件没在 manifest 的同名路径”当成没吃过。

按这个严格口径，**知识类旧料里没有 Top candidate 达到“无记录 + 0 重叠”**：

- `reasoning_bins`、`new_foreign_math`、`zhwiki`、`mnbvc_clean`、`dl_code`、`megamath`、`annual_report_clean` 均有账本或高度指纹重叠的证据（`dl_math` 是低暴露但非知识/代码）。
- 唯一“账本无直接记录 + 抽样残差”是 `new4/mnbvc_clean` 的 5.33% 残差；但该残差内容明显是与已清洗目标不符的 PII/法律/垃圾，不足以支撑“还有值得清洗的存量”。

### 3.2 若必须在旧料里继续榨（低暴露排序，不是 unseen 证明）

1. **`corpus-v21/megamath`（+ `new4/megamath_bins` 同内容）**：低暴露量最大。36B `math` quota 2.00B / 2.998B = 0.667 遍；按随机窗口粗算约 1.0B token-window 未读（≈33%）。但本批 `cpt-extra-math` 的抽样审计显示 v21_megamath 质量最差：`warc_any` 60% docs、`url_any` 56%、`qa_en` 39%、`code_any` 5%、<200 token 21%、主题混杂（WARC 页脚、赌场/广告、代码、非数学网页）。若很缺料且愿意付重洗成本，严格清洗（先去 WARC/URL/HTML/代码/广告/短页/QA）后估计 **0.3–0.5B clean token**；可用作低权重补充，不是主粮，更不是 unseen。
2. **`corpus-v21/dl_math`（1.000B token）**：账本只在 v7–v8i3 的 `replay_math_dedup2` 池含 `dl_math-000..003`；按早期 replay_math 消费 ~18.9M×59.2%≈11.2M token ≈**1.1% 遍**，之后 v8i4 clean 不再读它。指纹对后来 clean code 也几乎 0（p13≤0.7%）→ **基本未见**。但内容抽查 600 篇为 **C++/Haskell 源码**（`std::`, `#include`, `boost`, 大文件；平均 3,854 token，max 353k token），**不是数学**；如果要做代码 CPT，可 AST/language 清洗后估计 **0.6–0.8B clean code**；若目标是知识，不能用它（名称有严重误导）。
3. **`new4/mnbvc_clean` 残差**：≤0.285B raw、≤~0.10–0.15B clean（5.33% 抽样；全是法律/PII/专利/SEO/广告/FFFD 等脏内容）——只算“账面未匹配”，实际不值得优先；若清洗，先按 v21/fixed2 的 PII/法律/SEO 规则过闸，预计大部分会再被丢。

### 3.3 2.5B / 5B 预算建议

| 预算 | 旧料可信“未吃过的干净增量” | 旧料最乐观（含低暴露重洗） | 缺口 / 建议 |
|---|---:|---:|---|
| **2.5B** | **≈0**（严格口径没有可计的大块） | ≤~0.5–0.8B（megamath 重洗 0.3–0.5B + MNBVC 残差 ≤0.15B；不含代码 dl_math；极不确定） | 至少缺 **~1.7–2.5B**；必须下载新料。建议新料来源按 10B 计划：ChineseWebText2.0-HQ、OpenCSG chinese-fineweb-edu-v2、CCI4.0（需申请）等；旧料只可做 ≤10–15% 低权重 top-up，且 megamath 要重洗+小样验证 |
| **5B** | **≈0** | ≤~0.5–0.8B（同上，不含代码） | 至少缺 **~4.2–4.5B**；旧料完全不够，必须外取新语料，不要把 v21/v22/new4 重打包当新料（会重复计 token，等于提高已吃池权重） |

- 建议操作：**先冻结新料下载/清洗**（至少 2.5B 的新料池优先；5B 则 ≥4.5B），旧料只保留 `v21/megamath` 作为“低暴露但高噪声”的备选（先 100M pilot 看清楚再决定），`new4/mnbvc_clean` 残差与 `dl_math` 不建议进入知识 CPT；`reasoning_bins`/`new_foreign_math` 已用于历史训练 + 本批 cpt_extra/math，不要再计为 unseen。
- 如果目标是**代码** CPT：`corpus-v21/dl_math` 的 1.0B 代码是本地最接近未见的旧料（~99% 未见），但需语言/AST 过滤、去重复和大文件切分；它不是知识桶，不能填 2.5B/5B 知识预算。
- 如果目标是**叙事**：`webnovel_bins`/`webnovel_bins2` 共 361.3M token，非知识、且未在本轮 CPT manifest 记录；但版权/重复风险另议，不纳入知识预算。

---

## 4. 局限、方法与产物

- 采样是 600 篇/候选的均匀 EOS 文档；小比例残差/命中率的 95% CI 见 §2.1；`new4/mnbvc_clean` 的残差外推 ~0.285B 是 32/600 的点估计，真实可能在 0.1–0.45B；`megamath` 的 1.0B 未读 window 是按 0.667 遍、独立窗口的粗略换算，不能当精确未读 token 数。
- 指纹是 **token 级全文/前缀精确 hash**；能识别“同一 token 流 / 同前缀的 cleaned 派生”，不能识别完全重写/不同 tokenizer 的语义近重复；`annual_report` 的重分段改用 64-token substring 检查（30/30），并可用原始文档/源包进一步确认。
- 已为 used profiles 建全量 hash 索引（不是抽样外推）；对候选只抽 600 篇（没有全量扫候选，除 census 外）。`new4/mnbvc_clean` 用全量 v21 index 对比；`new4/zhwiki` 用全量 zhwiki_clean/wiki2/wiki_k12 index 对比；`reasoning_bins` 用全量 v8i4 index 对比；`dl_code` 用全量 code18d/fixed6 replay_code index 对比；`megamath` 用全量 v21 index 对比。所有 used index 均 100% flow 覆盖（非抽样）。
- 未对全部 SFT JSONL 做 hash 去重（非本任务）；未验证数学答案正确性。本审计不改任何源文件、不训练、不 commit。
- 本地可执行脚本与数据（全部在 `.cache/cpt-unseen-audit/`）：`remote_sample_candidates.py`（census+600 篇抽样+hash）、`remote_build_compare.py`（used 全量 hash 索引+比对）、`remote_canonical_exposure.py`（run/权重 token 账本估算）、`remote_v7_v8_ledger.py`、`remote_annual_check.py`、`remote_mnbvc_residual.py`、`remote_reason_share.py`；输出 `candidate_census.json`、`hash_compare.json`、`canonical_exposure.log`、`canonical_exposure.json`、各 `samples_*.jsonl` 与原始 log。远端只读产物 `<CKPT_DIR>/_unseen_audit/`（候选 samples、hash index 日志、compare JSON）；没有写入 `<CKPT_DIR>/new4`、`corpus-v21`、`corpus-v22`、`corpus-v2-full-*` 或任何 bin。

*报告完成：2026-12-21（Asia/Bangkok）。*

> 注（2026-12-31）：文中引用的 `docs/status/*`（v7-preflight/v7-launch 等旧状态快照）与 `docs/HANDOFF-20261214.md` 已随过期文档清理从仓库删除（不保留归档）。
