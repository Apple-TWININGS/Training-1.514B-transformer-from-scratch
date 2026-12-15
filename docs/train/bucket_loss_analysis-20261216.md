# 002 fixed6 退火期「分桶 loss 反弹」复核 + 语料抽检（2026-12-16，只读）

- 目标：002（`autodl-container-304c4b8481-b1c13239`）/ `/root/autodl-tmp/ckpt_a3/log.jsonl` / `corpus-v2-full-v8ianneal-fixed6`。
- 快照：本地 `log.jsonl`（06:49 下载，step 228,530）+ 07:0x 新鲜复核（step 228,690，4,617 行 / 2,069 点，无新重复；结论不变）。
- 只读：未在 002 写/删/改/重启/杀进程；未跑 GPU 推理；未动训练；仅 `ssh/scp` 读文件、只读 memmap 抽检；输出只落本地 `.cache/`。
- 口径：lead 的窗口 = **early [208,010,212,990] / mid [218,010,222,990] / late [223,500,228,530]**（mid 用 218–223k，late 含 228,500–228,530 的 4 个点；按此复现 lead 数字至 ±0.001）。

## 0. 结论速览

1. **数字复现通过，但「真反弹桶」按统计口径 = 0 个。** 14 桶 late−mid 有 9 个为正（最大 misc_math +0.162、new_zh_mnbvc +0.147、code_pairs +0.129），但 bootstrap 95% CI 全部跨 0，置换检验 + BH-FDR 后无一显著（为正的 9 桶 q ≥ 0.72）；且所有观测 |Δ| 都小于该桶的最小可检出差（MDE 0.11–0.47）。全期斜率只有 code_pairs 为正（+0.084/10k，p=0.26，q=0.45），也不显著；全期下降显著的只有 new_zh / new_encyclopedia / misc_domain（均为负）。early→late 仅 code_pairs 为正（+0.099，CI 含 0）。
2. **关键口径问题：`log.jsonl` 的 `bucket` 不是「该桶的 loss」。** 训练每步做 `accum=8` 次 micro-batch，每次 `feed.get()` 独立选一个桶的 12,288-token 窗口；记录下来的 `loss` 是 rank0 这 **8 个桶的均值**，而 `bucket` 只是**最后一次** `feed.get()` 的桶（源码 `_train_1b_v2_smoke.py` L439–447、L489–522；`_v2_sampler.py` L89–122；`_block_sampler.py` Prefetcher L131–162）。因此按 `bucket` 分组的均值是「8 桶混合 loss 的标签条件均值」，真实桶效应被稀释约 **1/8**；用它判断单桶 loss 的趋势不可靠。
3. **整体未反弹，反而在退火中缓慢下降。** 整体 step loss 均值 early 2.1791 → mid 2.0779 → late 2.0796；2,000 步块均值 2.1956 → 2.1623 → 2.1438 → 2.1093 → 2.1014 → 2.0634 → 2.0865 → 2.0825 → 2.0839 → 2.0718（尾 53 点 2.0714）；lr 约 1.0e-4 → 1.95e-5。mid→late 的 +0.0017 是噪声/平台，不是上升趋势。
4. **语料静态、随机窗口采样，结构上无法产生「近期数据难度上升」。** `V2_CORP` 实读 = fixed6；manifest md5 与本地 03:00 副本一致；231/231 shard 存在、`size==2×tokens`、总 token 27,520,476,185、权重和 6,356,495,232 全对账；旧/新 manifest 的 14 桶权重与 shard 集合完全相同（仅 `total_train_tokens` 被修正）。`V2_RANDOM_OFFSET` 默认 1：每个 12,288-token 块独立按权重选桶、按 shard 大小选 shard、在 shard 内随机偏移；不存在顺序游标漂移，也没有运行中新增子源/改配比。桶计数与 manifest 权重一致（全期 χ²=6.76, df=13, p=0.914；early/mid/late p=0.60/0.84/0.65）。
5. **语料抽检未见全局损坏，但有静态的低质子源。** 13 桶共 470 篇 EOS 切分文档（上升桶 40 篇/桶，对照 30 篇/桶；覆盖 190/231 个 shard，上升候选桶全片覆盖；全部 231 个 shard 已 stat 对账），无空文档、无连续 EOS、无控制字符问题；Python 可解析率高（code_pairs 35/39、new_foreign_code 34/40、replay_code 23/27；extra_multilang 为 C++/Go/Java/Rust）。低质集中在 `new_zh_mnbvc`（SEO/软文/机翻/重复、分片 020 局部字形替换乱码）与 `misc_cn_edu`（new_subject part-000 47% token 为英文 STEM 教材 OCR、`&#xff0c;` 等 HTML 实体残留、软文）；`new_wiki_k12` 有 022 分片 wiki 表格残渣（前次审计已记录）。这些是**一直存在**的静态问题，不能解释本次 mid→late 变化。

## 1. 趋势与统计复核

### 1.1 日志清理

- 4,601 行 → 按 step 保留最后一次 → 当前 run **2,053 点，208,010–228,530，14 桶，+10 无跳号**。208,010–208,100 每步有最多 6 行（同一 run 的多次重启重放）；旧 run 的同 step 行共存；`keep last` 后即得最终 run（块 idx 2548–4600）。
- 07:0x 快照：4,617 行 → 2,069 点，末步 228,690；228,530 之后无重复；末 8 点 loss 1.89–2.61，lr 1.88e-5。

### 1.2 主结果（lead 窗口；置换 20,000 次，bootstrap 10,000 次，14 桶 BH-FDR）

| 桶 | n E/M/L | 均值 E → M → L | L−M [95% CI] | 置换 p | q(FDR) | 全期斜率/10k (p) | 判定 |
|---|---:|---|---:|---:|---:|---:|---|
| misc_math | 38/30/26 | 2.025 → 1.841 → 2.003 | **+0.162** [−0.029,+0.351] | .104 | .725 | −0.037 (.527) | 噪声/U 形（late≈early） |
| new_zh_mnbvc | 15/14/15 | 2.365 → 2.208 → 2.354 | **+0.147** [−0.082,+0.380] | .233 | .733 | −0.009 (.898) | 噪声/U 形（late≈early） |
| code_pairs | 12/22/21 | 1.940 → 1.910 → 2.039 | **+0.129** [−0.090,+0.350] | .262 | .733 | **+0.084** (.255) | 弱正、唯一正斜率，但不显著 |
| replay_en | 24/32/25 | 2.172 → 2.084 → 2.172 | +0.088 [−0.081,+0.254] | .323 | .753 | −0.069 (.235) | 平稳/噪声（late=early） |
| misc_cn_edu | 42/26/36 | 2.245 → 2.073 → 2.149 | +0.075 [−0.092,+0.247] | .382 | .763 | −0.066 (.175) | 噪声/偏下行 |
| new_foreign_code | 10/15/19 | 2.052 → 1.930 → 1.991 | +0.060 [−0.170,+0.300] | .622 | .831 | −0.070 (.310) | 噪声（late<early） |
| extra_multilang_code | 24/24/22 | 2.008 → 1.927 → 1.967 | +0.041 [−0.139,+0.222] | .664 | .831 | −0.022 (.697) | 平稳 |
| new_wiki_k12 | 18/11/19 | 2.190 → 2.102 → 2.128 | +0.026 [−0.192,+0.239] | .829 | .871 | −0.019 (.765) | 平稳 |
| new_zh | 132/134/146 | 2.282 → 2.177 → 2.183 | +0.006 [−0.070,+0.085] | .871 | .871 | **−0.070** (.0037, q=.020) | 下降 |
| new_encyclopedia | 80/87/85 | 2.248 → 2.165 → 2.034 | −0.132 [−0.230,−0.033] | .010 | .143 | **−0.107** (.0002, q=.003) | 显著下降 |
| replay_code | 39/35/40 | 2.016 → 1.990 → 1.898 | −0.092 [−0.219,+0.034] | .177 | .733 | −0.063 (.128) | 下降（不显著） |
| misc_behavior | 35/34/25 | 2.019 → 1.956 → 1.889 | −0.068 [−0.252,+0.118] | .468 | .819 | −0.082 (.095) | 下降（不显著） |
| misc_domain | 14/10/11 | 2.264 → 1.878 → 1.817 | −0.061 [−0.363,+0.259] | .712 | .831 | **−0.276** (.004, q=.020) | 下降（n 少） |
| new_foreign_en | 16/26/14 | 2.191 → 2.185 → 2.139 | −0.046 [−0.244,+0.155] | .649 | .831 | −0.057 (.437) | 平稳/略降 |

- early→late 仅 **code_pairs +0.099 [−0.129,+0.316]** 为正；其余全负或 ≈0；new_encyclopedia −0.214 [−0.308,−0.118]（置换 p=.0001，BH 后仍显著），new_zh −0.099（p=.018）、misc_domain −0.447（p=.008）但后者 n 少。
- 逐桶 5k 滑窗（另算）显示多个「上升」桶其实是 **U 形**：misc_math 2.02→1.84（~218–220k 谷）→1.96–2.00；replay_en 2.17→2.05→2.18；misc_cn_edu 2.25→2.02→2.13；new_zh_mnbvc 2.37→2.19→2.34；code_pairs 1.94→1.81→2.15→2.04。mid 窗口正好落在一个局部低点，late 只是回到 early 水平。
- 稀疏性：每个 5k 窗口各桶 n 为 10–146（new_zh 132–146；new_wiki_k12 11–19；new_foreign_code 10–19）。观测 |Δ| 最大 0.162，而 late−mid 的 80% power MDE 为 0.11（new_zh）–0.47（misc_domain）；**所有桶的观测 |Δ| 都小于自己的 MDE**。全期 14 桶的 late−mid 置换 p 最小 = .010（new_encyclopedia，方向为负），但 BH q=.143；**上升侧最小 p=.104（misc_math），q=.725**。

### 1.3 为什么不能把「bucket 均值」当作桶 loss（最重要）

- `_train_1b_v2_smoke.py`：`for _mi in range(a.accum): _raw, (_prof,_bk)=feed.get(); ... tot_t += loss`；日志 `loss = tot/a.accum`，`bucket = _bk`（最后一次 `feed.get()` 的桶）。`Prefetcher.get()` 一次只返回一个 `sampler.next_tokens(need)` 窗口（`need = micro*seq = 12,288`）。`V2Sampler.next_tokens` 一次只选**一个** profile 的一个连续窗口。
- 所以每步 loss = 8 个独立抽样桶窗口的均值；`bucket` 只是其中 1 个（概率上 8 次抽样中最后抽到的桶）。标签条件均值 `E[loss|bucket=b] = (1/8)·L_b + (7/8)·E[其他桶]`；真实桶 loss 的变化在标签均值里被衰减约 8 倍，且大部分方差来自另外 7 个桶。
- 数据侧也印证：one-way ANOVA（按 bucket）η²=**0.092**（F=15.9, p=4.8e-35）；前后半段 14 桶均值相关 r=0.848、奇偶步 r=0.857 —— 标签能稳定反映相对难度排序，但这是被稀释 1/8 后的排序；5k 窗口单桶标签均值 SE≈0.07（n≈26），步级 loss 的 sd=0.354。
- 结论：**log 只能可靠判断整体 loss 趋势；任何「某桶 loss 近期上升」的说法，需要 per-bucket eval（或至少记录 8 个 accum 各自的桶/loss）才能成立。** 既有 03:00 审计的 per-bucket PPL（单桶首分片 3×256 token、噪声很大）在 227k 时无一桶较 21:00 上升 >10%（最大 k12 +0.48%），也未见上升侧证据。

### 1.4 lr / gnorm / 其他异常

- lr：208,010–209,769 恒 1e-4；209,770 起按 `1e-4·max(0.05, 1−(step−209770)/(233078−209770))` 线性退火，228,530 时 1.951e-5；窗口平均 lr 约 early 9.55e-5 / mid 5.18e-5 / late 3.04e-5。lr 下降三倍而整体 loss 仅 early→mid 降 0.10、mid→late 持平；若存在真实上升趋势，在退火背景下更反常，数据不支持。
- gnorm：全期 8 个点 >5：209550 6.08、212240 5.20、213220 10.03、214900 16.58、215890 5.32、**217430 882.72**、217820 13.82、218410 5.97（都只知「最后桶」标签；不代表肇事窗口）。clip=1.0，记录的是裁剪前范数。217430 前后各 500 步 loss 均值 2.1108 → 2.0803，**没有持续恶化**；整体 2k 块在 220–222k 仅短暂 +0.023 随后回落。该尖峰是单步随机窗口/梯度事件，不足以支撑「反弹」；但说明未过滤低熵窗口的桶（new_foreign_code、misc_* 等不在 `GUARD_PROFILES`）可能在随机偏移下抽到病态窗口，值得监控。
- 桶调度：全期 χ²=6.756 (df=13) p=0.914；early/mid/late p=0.60/0.84/0.65；无桶缺样或系统性偏采。

## 2. 语料抽检

### 2.1 语料/Tokenizer 核实（只读）

- `/proc/764639/environ`：`V2_CORP=/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed6`；无 `V2_RANDOM_OFFSET`（即默认随机偏移）；训练进程 12-14 02:50 启动，未重启。
- manifest：当前 md5 `46b55dd5fb6c9e594c77c1b9a6c470c9`（与本地 `raw_20261216_0300/manifest.json` 相同）；14 profiles、231 shards、缺失 0、`size≠2×tokens` 0；`sum(shard tokens)=27,520,476,185==total_train_tokens`；`sum(sample_weight)=6,356,495,232==total_sample_weight`。
- 与本地 03:16 旧副本对比：14 桶 `sample_weight`、shard 文件集合完全一致；差异仅 `total_train_tokens` 从 25,956,556,659 修正为 27,520,476,185（旧 stale 字段）。manifest mtime 12-14 03:24，进程 02:50 已加载；采样只用 `sample_weight` 与目录 `*.bin`，且实际桶计数与权重吻合（见 1.4），故运行中无配比/子源变化。
- Tokenizer：`/root/autodl-tmp/tokenizer65k/tokenizer.json`，vocab 65,536；added tokens 仅 4 个：`<|pad|>`=0、`<|eos|>`=1、`<|user|>`=2、`<|assistant|>`=3；EOS=1。
- 采样机制：`V2_RANDOM_OFFSET` 默认 1；每块按权重选桶、按 token 大小选 shard、在 shard 内随机偏移取连续窗口；`GUARD_PROFILES={new_zh, replay_en, replay_zh, replay_code, replay_math, extra_style, extra_knowledge, extra_empathy, instr}` 才有低熵窗口过滤，fixed6 实际生效的只有 new_zh/replay_en/replay_code。**每步的 8 个窗口互相独立地随机抽样**；因此语料不存在「早期吃前段、晚期吃后段」的难度漂移，也不能在运行中「加入子源」。

### 2.2 抽样方法与覆盖

- 每桶随机 token 位置 → 找到前后 EOS → 取完整 EOS 文档（找不到则向两侧扩到 200k token）；用 tokenizer65k 解码（`skip_special_tokens=False`，仅去边界 EOS）；seed=20261216。
- 上升候选 8 桶各 **40 篇**；对照 5 桶（new_zh, new_encyclopedia, replay_code, misc_behavior, misc_domain）各 **30 篇**；共 **470 篇**。分片分配先保证每片 ≥1 篇（shard 数 ≤ n 时），其余按 shard token 比例；因此 rising 桶覆盖：misc_math 8/8、mnbvc 22/22、code_pairs 5/5、replay_en 17/17、misc_cn_edu 7/7、new_foreign_code 4/4、extra_multilang 4/4、k12 23/23。
- 指标：token 长度、CJK/Latin/数字、标记字符、控制/替换字符、4-gram 唯一率（字符/ token）、重复行、HTML 实体残留、广告/模板关键词、代码解析（Python `ast.parse`）、语言/分片来源；另对每桶 6 个随机 500k-token 块（3.0M token/桶）统计 EOS 密度、相邻 EOS、最大无 EOS 段。

### 2.3 汇总（中位数；token 为完整 EOS 文档长度；EOS 为 3M token 块抽样）

| 桶 | 抽检篇数(片) | 中位 / 最长 token | >4096 | CJK 中位 | 字符 4-gram | EOS/1k | 最大无 EOS 段 | 文档质量判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| misc_math | 40 (8) | 3,430 / 17,776 | 13 | 0.00 | 0.32 | 0.24 | 18,811 | 干净；英文 CoT 为主；11/40 含字面 `<|begin_of_thought|>` |
| new_zh_mnbvc | 40 (22) | 910 / 9,988 | 2 | 0.83 | 0.94 | 1.96 | 11,489 | 可读但低质网页文本多（~5/40）；分片 020 有局部乱码 |
| code_pairs | 40 (5) | 10,557 / 79,785 | 31 | 0.00 | 0.20 | 0.20 | 24,259 | 全部 .py，解析 35/39；长源码文件 |
| replay_en | 40 (17) | 2,091 / 48,820 | 11 | 0.00 | 0.46 | 0.91 | 40,948 | 英文干净；个别索引/模板行 |
| misc_cn_edu | 40 (7) | 1,016 / 7,750 | 1 | 0.67 | 0.86 | 1.91 | 6,606 | 混杂：英文 STEM OCR、HTML 实体、软文 |
| new_foreign_code | 40 (4) | 1,455 / 4,388 | 1 | 0.00 | 0.37 | 0.99 | 4,002 | Python 干净；解析 34/40 |
| extra_multilang_code | 40 (4) | 5,651 / ≥200,000 | 24 | 0.00 | 0.20 | 0.55 | 136,484 | C++13/Java10/Go9/Rust8，干净；超长源码 |
| new_wiki_k12 | 40 (23) | 3,047 / 4,096 | 0 | 0.72 | 0.86 | 1.00 | 4,096 | 干净；k12s 022 仍含 wiki 表格残渣 |
| new_zh | 30 (30) | 457 / 10,955 | 2 | 0.82 | 0.93 | 2.00 | 9,139 | 网文/教材/OCR/机翻，整体可读 |
| new_encyclopedia | 30 (28) | 2,428 / 27,376 | 12 | 0.70 | 0.87 | 1.07 | 32,346 | 书籍 OCR + wikitext 表格；可读 |
| replay_code | 30 (5) | 5,903 / 160,711 | 20 | 0.00 | 0.21 | 0.34 | 62,291 | Python 干净，解析 23/27；超长文件 |
| misc_behavior | 30 (30) | 121 / 101,031 | 1 | 0.40 | 0.93 | 4.75 | 3,158 | 合成表格 QA / agent / instr；低熵结构 |
| misc_domain | 30 (7) | 356 / 12,607 | 10 | 0.81 | 0.81 | 2.62 | 13,971 | 法律/税务/技术问答；含 AI 风格笔记 |

- 空文档 0；连续 EOS 0；每桶块扫描 `empty_pairs=0`。控制/替换字符极少（单篇最大 0.37%，new_zh 的 1 篇），无系统性乱码。
- EOS/长度不是缺陷：code_pairs/extra_multilang/replay_code/replay_en/encyclopedia/misc_math 已知存在 >4096 的长文档（k12 的最大无 EOS 段恰为 4096，23/23 超长段=4,096）；训练窗口本身是随机 4097-token 切片，本来就会切在文档中间。
- 4-gram 唯一率在代码/数学/表格桶偏低是结构所致（如 `code_pairs` 0.20、`misc_behavior` 0.93），不能与散文直接比较；只看散文时 `new_zh_mnbvc` 中仍有 3/40 高重复（分片 014/017/018，0.42–0.50）。

### 2.4 上升候选桶逐桶发现与摘录

**misc_math（40 篇；replay_math 19 / new_foreign_math 15 / new_math_zh 3 / new_reason_zh 3）** — 干净、题材符合。英文 CoT + 中文「问题/解答」包装；`replay_math`（831.6M token，占该桶 56%）的 19 篇中 11 篇含字面 `<|begin_of_thought|>`（该 tokenizer 的 added tokens 只有 4 个，故这是正文中的普通文本标签，不是特殊 token），部分为 instruction-style。未见乱码/截断。摘录：
- `问题：Find the remainder when $\dbinom{60}{0}+...$ is divided by $1000$. 解答：Okay, let me try to figure out how to solve this problem...`
- `<|begin_of_thought|> Okay, let's see. The problem is to generate a Python function that reads input and outputs the required student details...`

**new_zh_mnbvc（40 篇，22 片全覆盖；单一来源 v8i2_mnbvc_clean）** — 可读但低质比例最高；22 片中有明显 SEO/软文/机翻：
- 分片 002：`C_FIOAD_1909题库是拿到证书的捷径……` 与小说正文交错拼接，尾部整段重复；分片 017：`无锡市华润环保设备有限公司全体员工在“团结、求实、开拓、创新”的企业精神鼓舞下……` 在同一篇内重复 4 次；分片 017 另有 `妖神记免费txt下载地址|大唐逍遥侯txt下载……` 盗版小说导航；分片 018：`内容简介：` 大段重复；分片 019：`很多的。很多的。6传奇、孤梦幻西游手游...` 关键词堆砌。
- 另发现分片 020（仅 4.75M token，占桶 0.5%）在 ~2.10M token 处 1 段字形替换乱码（首次 recon 命中，40 篇随机样本未命中）：`昆士兰年夜学的迷信野们私布邪在《皮肤病学斟酌纯志》上的斟酌证伪……`（「大学→年夜学、研究→斟酌、发表→私布、在→邪在」），属局部污染，不是整片损坏。
- 语言：CJK 中位 0.83；部分为机翻（分片 013 英文小说中译、011 问答机翻）。

**code_pairs（40 篇；5/5 片）** — 干净；全部 `.py`，每篇带 `# repo:` / `# file:` 头；`ast.parse` 35/39（4 篇失败仍是正常源码，如 Python2.6 的 `aifc.py`，非乱码；另有 1 篇无 Python 特征）；长度中位 10.6k、最长 79.8k token。摘录：`# repo: vortex-ape/scikit-learn` / `# file: sklearn/preprocessing/label.py`。

**replay_en（40 篇；17/17 片 = en_edu 8 + dl_en 9）** — 干净的英文文章/教材/索引；个别圣经译文段落索引重复（`PARAGRAPH DIVISIONS OF MODERN TRANSLATIONS |The Healing of a Centurion's Servant||...`），不算异常。摘录：`From The Times, 13 July 2021: The Church of England plans to offer its “repentance” over antisemitic church laws...`

**misc_cn_edu（40 篇；7/7 片）** — 最混杂的桶：
- `new_subject part-000`（98.4M token，占该桶 **47.0%**）抽 17 篇，其中 **9 篇 CJK<0.1**：英文物理/量子/数学教材 OCR（`usually sensitive to the temperature. (The paramagnetism arising from the spinsWe will not be discussing this phenomenon here.）...`，缺空格/OCR 断词）；
- `new_edu_zh`（56.1M，26.8%）抽 10 篇：软文（`乐艺广思培训学校旗下的爱尔福婴幼中心在万圣节到来之际...`）、HTML 实体残留（`在某个特定时间&#xff0c;我们都会想&#xff0c;...`）、机翻/改字（`年老观众们`、`觅年青人`）；
- `new_dialogue_zh` 4 篇（短，47–154 token，模板 `问：…答：…`）、`new_k12` 3 篇（HTML 实体残字 `ldquo…dquo`、`mdahmdah`）、`new_story_zh`/`new_fiction_zh` 各 1 篇（可读）。
- 对按桶名预期「中文教育」而言，语言/编码混杂是值得回收到下轮清洗的静态问题；但早期就存在，非本次 trend 来源。

**new_foreign_code（40 篇；4/4 片）** — 干净 Python；`#!/usr/bin/env python`、`import ...`；解析 34/40（6 篇失败抽看均为真实 Python 源码，非乱码）；长度短（中位 1.46k，最长 4.4k）。

**extra_multilang_code（40 篇；4/4 片）** — C++ 13 / Java 10 / Go 9 / Rust 8；干净；含生成代码的重复块（`// Code generated by go generate; DO NOT EDIT.`、`// Code generated by software.amazon.smithy.rust.codegen...`）；超长（max≥200k token，EOS 最大间隔 136k）；未见乱码/截断。

**new_wiki_k12（40 篇；23/23 片）** — 干净；全部 ≤4096 token；简繁混用；百科/教材/问答列表；分片 022 仍有维基表格残渣（`|座標 =\n|車站構造 = 地面車站\n...`，来自 zhwiki_p0_0027；前次审计已标 3/23 分片标记率偏高）。摘录：`魁奇路站是广佛地铁和佛山地铁2号线的换乘車站……`；`大眾控股有限公司（ ）（ ），也稱“大眾集團”……`。

**对照桶（30 篇/桶）**：`new_zh` 网文/教材/OCR/机翻混杂但可读（如 NBA 机翻「莫推工作」）；`new_encyclopedia` 书籍 OCR + wikitext（`{| class="wikitable"`、问答题列表），有缺字/表格；`replay_code` 干净 Python 长文件；`misc_behavior` 合成表格 QA（`表1：采购明细… 逐行计算：7×84+...`）与 agent/instr 低熵结构化文本；`misc_domain` 法律/税务/技术问答 + AI 风格笔记（标注「小木AI学习」、整理日期 `2026-09-16`）。均无空文档/控制字符问题。

### 2.5 子源/权重与「难度变化」判断

- 子源分布已在 2.4；`misc_math` 56% 是 replay_math、33% 是 new_foreign_math；`misc_cn_edu` 47% 是 new_subject part-000；`new_zh_mnbvc` 单源 22 片；`code_pairs`/`replay_code`/`new_foreign_code`/`extra_multilang_code` 各 4–5 片；这些比例**都在运行前固定**，且 sampler 按 shard token 大小随机抽，不是按子源顺序。
- 因此「某一子源（新加入/后段数据）更差 → loss 反弹」在本 run 的机制上不成立；mnbvc/misc_cn_edu 的低质内容是固定噪声源，只能解释桶的**绝对难度/方差**，不能解释 mid→late 的桶标签均值变化。
- 权重与文档一致：全期及三窗口桶计数 χ² 检验均不拒绝 manifest 权重；manifest 权重与 shard 集合在旧/新副本间一致；`total_sample_weight` 对账精确。

## 3. 结论与建议

**真正上升的桶**：**统计上为 0 个。** 按 lead 的 late−mid 原始均值，为正的是 9 个：`misc_math` +0.162、`new_zh_mnbvc` +0.147、`code_pairs` +0.129、`replay_en` +0.088、`misc_cn_edu` +0.075、`new_foreign_code` +0.060、`extra_multilang_code` +0.041、`new_wiki_k12` +0.026、`new_zh` +0.006；它们 CI 全跨 0、FDR 后无一显著，且 early→late 仅 `code_pairs` 为正；其中 `misc_math/new_zh_mnbvc/replay_en/misc_cn_edu/code_pairs` 更符合 U 形（mid 局部低谷后的回归）。唯一全期斜率为正的 `code_pairs`（+0.084/10k，p=0.26）也只能算「弱/不显著」。

**最可能原因（按证据强度）**：
1. **统计噪声 + 窗口选择**：5k 窗口每桶 n=10–146，MDE 0.11–0.47；观测 |Δ|≤0.162 小于 MDE；mid 窗（218–223k）恰逢多个桶局部低谷，late 回归早期水平。
2. **log 的 bucket 字段语义导致「桶 loss」不可辨识**：每步 loss 是 8 个独立桶窗口的均值，`bucket` 只是最后一个；标签条件均值只反映约 1/8 的真实桶效应，且 7/8 的方差来自其他桶；任何基于此的单桶趋势都应视为噪声，除非有 per-bucket eval。
3. **语料静态、采样随机且无配比/子源变更**：fixed6 231 shards 完整、manifest 与权重对账、`V2_RANDOM_OFFSET` 默认随机偏移；数据难度不可能在 mid→late 系统性上升。低质内容（mnbvc 的 SEO/乱码、misc_cn_edu 的英文 STEM/实体残留）是静态问题，非趋势原因。
4. **单步 gnorm 尖峰（217430, 882.7）**：clip=1.0；尖峰后 500 步 loss 反而从 2.1108 降到 2.0803，无持续恶化；不是持续反弹的原因，但值得监控（可能来自随机窗口落入低熵区，尤其未做低熵过滤的 `new_foreign_code`/`misc_*` 等桶）。

**对整训的影响**：目前证据不支持「分桶 loss 反弹」；整体 loss/val 轨迹仍随退火下降（整体 early→mid −0.101，mid→late +0.002；2k 块 2.196→2.072；val 侧既有 03:00 审计 CE 2.5561→2.5465 亦下降）。**不需要据此次结论改动语料、配比或重启训练**。

**只读建议（不执行）**：
- 继续按整体 loss / val / PPL 监控；不要用 `log.jsonl` 的 `bucket` 字段做单桶趋势告警。若要单桶信号，需在下一个 run 的日志中记录每步 8 个 accum 的 `(bucket, loss)`（或多卡各自最后桶），或定期做 per-bucket PPL（GPU 空闲时；本次按指令未跑）。
- 监控 gnorm >50 的尖峰；若继续出现，优先排查未开低熵过滤的桶（`new_foreign_code`、`misc_math`、`misc_cn_edu`、`misc_behavior`、`misc_domain`、`code_pairs`、`extra_multilang_code`、`new_zh_mnbvc`、`new_wiki_k12` 等）随机窗口的极端低熵片段；当前 `GUARD_PROFILES` 在 fixed6 只覆盖 new_zh/replay_en/replay_code。
- 下轮语料清洗候选（静态、非本 run 问题）：`new_zh_mnbvc` 的 SEO 软文/机翻/重复与分片 020 局部字形映射乱码；`misc_cn_edu` 中 `new_subject part-000` 的语言标签/英文 OCR 与 `new_edu_zh` 的 HTML 实体、软文；`new_wiki_k12` 分片 022 wiki 表格残渣；`misc_math/replay_math` 的 `<|begin_of_thought|>` 标签与 instruction 混入。

**局限**：每桶 30–40 篇文档抽样；字符 4-gram 指标不能跨代码/数学/散文比较（未用于判定）；语料结论只在 13 桶上做；per-bucket PPL 引用既有 03:00 审计（非本次重跑）；未做任何写操作/GPU 推理。

## 附：本地文件

- 报告：`C:\my_projects\Training-a-transformer-from-scratch\.cache\audit\bucket_loss_20261216.md`
- 趋势：`.cache/audit_bucketloss/analyze_trend.py`、`final_trend.py`、`anova.py`、`trend_out.txt`、`final_trend_out.txt`、`trend_lead_windows.json`、`run_clean.jsonl`
- 日志快照：`.cache/audit_bucketloss/log_0700.jsonl`（step 228,690）；原始 `.cache/ckpt_a3_log_latest.jsonl`
- 语料抽检：`.cache/audit_bucketloss/sample_corpus.py`、`corpus_sample_out.txt`（UTF-16）、`samples/*.jsonl`（470 篇，含解码预览/指标）、`previews/*.txt`、`mnbvc_020_utf8.txt`
- 读取的源码副本（只读，供核对语义）：`.cache/audit_bucketloss/train_src.py`、`v2_sampler.py`、`block_sampler.py`
- 对照：`.cache/audit/raw_20261216_0300/manifest.json`（md5 同远端）、`.cache/audit/6h_20261216_0300.md`（既有 per-bucket PPL 复核）
