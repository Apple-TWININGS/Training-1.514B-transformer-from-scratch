# SFT-10 v5 训练前独立复核（2026-12-24，002 只读）

对象：`/root/autodl-tmp/sft_v20/sft10_v5.jsonl`
（sha256 `c8ee67c4c4f3ec596ebfd080ea02f69380d6c176eaf7dfb0ec9ba06fdef7155f`，191,061,798 B）
方法：只读分析（002 上 paramiko，`/tmp/sft10pre/*.py`；未改数据/权重、未启动训练）。tok 统计用
`/root/autodl-tmp/tokenizer65k/tokenizer.json`（与 trainer 相同）。人工复核 + 外部 DeepSeek `deepseek-chat`
初判（temperature=0）。**LLM 初判不是人工金标准。**

## 0. 结论

**修复后训练（必修成本很低，修完即 PASS）**。
主料整体质量达标：**235,567 行中 235,221 行可被 trainer 使用**，无重复 prompt、无空答、
H5=0、构建口径 H6=0、与 6 套 eval 的精确 prompt 重叠=0；200 条分层抽样 LLM 初判 **192/200 = 96.0%**
（人工看有 1–2 条 judge 误判，估计有效 96–97%），与 v4 持平。
但 **新增的 300 行 `longified_small_*` 桶质量是全部桶里最差的**（占答案 token 仅 0.078%，见 §4），
且有 3 条 v5_replay 与 nts eval prompt 近似包含（§2）。建议训练前删掉/重做这 300 行并删 3 行；
这两步合计 ≤303 行（0.13%）即可，**不必重做全量审计**。

## 1. 完整性（全量 235,567 行）

- 行数 **235,567**，JSON 解析失败 **0**；= v4 235,267 + 新增 300（recipe 200、bj_fact 100）。
- key 形状只有 `(answer, prompt, src_tag, tag)`。
- tag（26 个）：
  - v5_replay 137,174（58.23% 行）；E API 19 个 `e_*` 合计 **86,371**（36.66%）；
    agent_tool 9,356（3.97%）；hist_chatfix 1,510（0.64%）；ifeval 712（0.30%）；
    longified_v5_replay 144；longified_small_recipe 200；longified_small_bj_fact 100。
  - E 大头：e_math_phys_cs 19,596、e_knowledge 12,341、e_creative 10,194、e_cot_zh 6,873、
    e_tsinghua 6,353、e_ind_lang 5,165、e_cs408 4,763、e_llm_knowledge 4,387、e_english_vocab 2,823、
    e_quote_instruct 2,681、e_chemistry 2,500、e_biology 2,490、e_civil_exam 2,409、e_art 1,470、
    e_astronomy 1,457、e_chinese_lit 810、e_translation 30、e_english_qa 23、e_english_grammar 6。
- 归一化 prompt（`re.sub(r"\s+"," ",s).strip().lower()`）唯一 **235,567**，重复额外 **0**，
  最大同 prompt 组大小 1。无空 prompt / 空 answer。answer 精确重复的额外行 20,381（多为模板化短答/拒答，非阻塞）。
- **H6（构建口径）答案命中 0**（`\begin|\end|\text|\frac|\cdot|\times|\left|\right|\boxed|\$...\$`）。
- **H5：answer >1200 字符 = 0**；最长 1200；>1000 字符 435 行；<10 字符 15,882 行（短答/拒绝/工具）。
- 口径外但值得知道：宽匹配 `\\[A-Za-z]+|\$...\$|\\\(|\\\)|\\\[|\\\]` 命中 1,757 行（v5_replay 1,686、
  e_llm_knowledge 37、e_math_phys_cs 20、e_civil_exam 10、其他 4）；其中绝大多数是代码/regex 转义
  （`\n`、`\s`、`\d`、`\[`）。更严的“像公式”模式命中 167 行，去掉代码后 **91 行 prose** 使用 `\(...\)`
  行内 LaTeX（v5_replay 90、e_math_phys_cs 1）。这些不在旧 H6 正则内，**不阻断**，仅说明“0”依赖口径。
  prompt 侧 `\cmd`/`$...$` 命中 2,624 行（v5_replay 2,605、hist 19），属题面数学/code 题，不是答案污染。
- Token（全量、含 EOS）：answer 33,894,573；prompt+answer+EOS = 45,214,087。
  trainer 会跳过 `<16 token` 的 346 行 → 可用 **235,221** 行、总位置 **45,209,284**。
  answer token 份额：v5_replay 50.56%、E API 46.49%、agent_tool 2.45%、hist_chatfix 0.21%、
  ifeval 0.18%、longified_v5_replay 0.036%、new small 0.078%。

## 2. Eval 泄漏

先确认 eval 源文件（002 上）：

| eval | 文件 | 规模 |
|---|---|---:|
| long100/hard50/fp50/nts | `/root/autodl-tmp/audit_eval/local_eval_prompts.jsonl`（带 `set` 字段） | 289 行：100/50/50/89；唯一 prompt 286（nts 86） |
| 610 | `/root/repo/docs/bench/bench300-v3-1123.json`（299 条，其中 dim=agent 14）+ `/root/repo/dist/20261122/bench/tool_125.json` 125 + `/root/repo/dist/20261122/bench/supp_200.json` 200 | **610 条**（去 agent 后 285+125+200），唯一 prompt 607 |
| GSM8K test | `/root/autodl-tmp/gsm8k/test.parquet` | 1,319 题，唯一 prompt 1,319 |

与 v5 全量逐条归一化 prompt 精确比对：**全部 0**（local 286/610 607/GSM 1,319 均无命中）。
v5 构建脚本自身只读取了 289 条 `local_eval_prompts` 去重（未含 610/GSM）；本次独立复核确认后两者也为 0。

- **近似包含（建议删）**：3 行 v5_replay 的 prompt 与 nts eval prompt 互为子串（只差 1–2 个
  引号/冒号），0-based 行号 106560、173935、234543。例：
  - 106560: `既然你睡不着，那今晚的毛肚火锅，还带不带陈晨去吃？如果你不带，老姚就要带她去了。”`
  - 173935: `（气喘吁吁推开门）陈深，你到了！……你要对老姚说什么？`
  - 234543: `“陈深，如果你答应写代码，我就把烤鸭换成全聚德的顶级套餐，外加一箱冰可乐，怎么样？”`
  这不是精确匹配（所以“精确 overlap 0”仍成立），但属于 eval 题面近似泄漏，删掉 3 行即可。

## 3. E API 数据（e_*，86,371 行）

- **来源真实性核验通过**：`/root/autodl-tmp/e_api/*.jsonl`（56 个文件，223 MB）中同名源文件里，
  对 19 个 `e_*` tag 逐条比对（prompt, answer）归一化对，**86,371/86,371 = 100% 都能在源文件里找到原对**
  （每个 tag 的 cov_pair == 行数）。例：e_math_phys_cs 19,596 行 ← math_phys_cs.jsonl 23,383 行；
  e_knowledge 12,341 ← knowledge 24,116；e_creative 10,194 ← creative 11,561；e_tsinghua 6,353 ← 6,543。
- 格式：无空答；`作为AI/抱歉无法/以下是…` 类占位/AI 前缀命中 **0**；可疑占位正则 29 命中经人工看全是
  误报（如 IP 通配 `00001xxx`、小说里的“某某”）。answer 中位长度 110–399 字符（短知识）。
  e_creative 1,302/10,194 结尾不是常规句号（多为引号/省略/诗行式），LLM 初判未当作截断。
- 内容初判：分层 50 条（19 个子 tag 各 2–3 条）LLM 初判 **50/50**。注意这是 API 生成语料，
  来源可追溯不等于人工事实核验；本次没有做全量事实核查。

## 4. 新增小模型改写桶（longified_small_*，300 行）

占比极小（行 0.127%、answer token 0.078%），但**明显坏样本率最高**：

- `longified_small_recipe` 200 行：
  - 对 200 条 **prompt 本身** 做逐条 LLM 质检 + 人工看：**52/200 = 26.0% 是“原问题被截断后强拼
    ‘有什么讲究？’”的残句/病句**。例：`糖耳朵就有什么讲究？`、`炒肝不有什么讲究？`、
    `片鸭讲究片片带皮，一有什么讲究？`、`处理鲜毛肚要用面粉和有什么讲究？`、
    `红烧肉先大火烧开再转有什么讲究？`、`吃烤鸭讲究现烤现片现有什么讲究？`
    （答案往往还通顺，所以只看答案的抽检会漏）。
  - 答案有改写元话语残留：`…火候方面原答案未作具体说明。`（歌剧院蛋糕）、
    `原答案未涉及具体食材、调料、步骤或火候…`（全聚德 1864）。至少 2 条。
- `longified_small_bj_fact` 100 行：口径混乱、含硬错误。人口题共 16 条，其中 **6 条人口数
  与北京 2020 七普不符**：大兴 154.5 万（七普 199.36 万）、通州 135.6 万（184.03 万）、
  顺义 107.5 万（132.40 万）、怀柔 38.8 万（44.10 万）、密云 47.8 万（52.77 万）、
  门头沟 30.6 万（39.26 万）；其余 10 条人口数基本对上七普。面积题里 **9 条把朝阳区写成
  454.78 km²**（官方 470.8），另有房山 1994.73 vs 2019、密云 2225.92 vs 2229.45、
  昌平 1342.47 vs 1343.5、门头沟 1447.85 vs 1450.7 等 0.2–1.2% 的口径差。
  （七普来源：北京市统计局 2021-05-19 公报；朝阳/昌平/大兴官方概况页。）
- 合计：recipe 52 残句 + 2 元话语 + bj 15 错值 ≈ **69/300（≈23%）明显可定位问题**。
  300 条抽样 10 条 LLM 初判只抓到 1 条（9/10），说明“40/40 初判通过”不能证明这个桶干净。
- **建议：训练前整桶删除 new small 300 行**（或至少删 52+2+15 行并重做），再决定是否重造。
  删除代价 <0.1% token，远小于把这些残句/错人口数灌给 1 epoch 的风险。

## 5. 200 条分层随机抽检（LLM 初判）

- seed=2026122426；v5_replay 100、E API 50（19 个子 tag 各 2–3，按行数比例+下限）、
  agent_tool 20（e_tool_refuse 5,480 / e_tool_state 2,884 / e_tool_readout 992 的全量中抽）、
  hist_chatfix 10、ifeval 10、new small 10（recipe 7、bj_fact 3）。
- judge：DeepSeek `deepseek-chat`，temperature=0，逐条、按 tag rubric（拒绝题按“应拒绝且不调用工具”
  判）。人工复看全部 fail 和 30 条 new small（含 20 recipe / 10 bj）。
- 结果：**192/200 = 96.0%**（Wilson 95% CI 约 92.3–98.0%）。

| 组 | LLM 初判通过 | 备注 |
|---|---:|---|
| v5_replay | 93/100 | 7 fail，其中 1–2 条像 judge 误判 |
| E API | 50/50 | |
| agent_tool | 20/20 | 含大量 e_tool_refuse 正确拒绝 |
| hist_chatfix | 10/10 | |
| ifeval | 10/10 | |
| new small | 9/10 | 1 条 recipe prompt 残句 |

初判 fail 8 条（逐条复看）：

1. `v5_replay/eq_curated`：答案“A。**它它**把…”重复字（轻微格式）。
2. `v5_replay/long_answer`：prompt 给的资料本身在句中断掉，答案原样照抄且只有 1 段（硬伤）。
3. `v5_replay/safety_v4`：问 GB 88901-2030，答案答成“查不到 GB 82540-2032”（标准号答错）。
4. `v5_replay/long_answer`：要求分 3–5 段，答案未分段（指令未遵守）。
5. `v5_replay/code_exec`：只改 `z -= 0`→`z -= 1`（可能正是修死循环的正确改法），但 prompt 题干
   本身截断；judge 以“未解决超时+题干截断”判否，前半理由可疑。
6. `v5_replay/refusal`：问 SN/T 98429.2-2029，答案谈 ISO 224164:2028（答非所问）。
7. `v5_replay/code_exec`：只改 `p[-0]`→`p[-1]`；这很可能正是正确的一行修复，judge 误判。
8. `longified_small_recipe`：prompt“吃烤鸭讲究现烤现片现有什么讲究？”（残句）。

→ 真正硬伤约 3–4 条/100（v5_replay 95% 左右，与 v4 的 96/100 在噪声内）；整体估计 96–97%。
没有看到比 v4 更差；E/agent/hist/ifeval 初判 100%。**v5_replay 的残余主要是**
(a) 少量 `code_exec` 题 prompt 题面本身截断、修复只改一行；
(b) 少量 `long_answer` 照抄残缺资料/不守分段；
(c) 个别 safety/refusal 标准号串号。量级约 3–4%，是可接受的残余，但值得记录。

## 6. 训练配置复核

- **基座/初始化**：两个候选都真实存在、可 torch.load、与前序 SFT 同一架构：
  - 训练过 SFT 的 233k 派生点 `/root/autodl-tmp/ckpt_sft_233000_v5_clean.pt`（6.05 GB，meta：
    arch modern、d=2304、n_layer=28、heads=16、kv=4、hidden=5120、vocab=65536、tie=True；
    sft_samples=196,266、steps=1500、lr=1e-6、seq=2048）。v5 stage5/6 与 SFT-8 的 `--init` 就是它。
  - 纯 233k 基座 `/root/autodl-tmp/ckpt_a3/latest.pt`（=`latest_233000_backup.pt`，18.16 GB，
    step=233000、tokens_seen=45,809,811,456、Laniakea-1.5B）。
  两者相差 1500 步 SFT：**若说“从 233k 基座初始化”，请明确是 raw `ckpt_a3/latest.pt` 还是
  `ckpt_sft_233000_v5_clean.pt`**。按既有 SFT-10 系列做法用后者合理；trainer 的 `build_from_ckpt`
  对两者都适用（v5_clean 是 model-only meta ckpt，已验证 miss=0/unexpected=0 的同类点曾成功加载）。
- **1 epoch 步数**（`--pack 1`，per step = batch×(seq+1)）：
  - v5 全量（235,221 可用行、含 EOS 位置 45,209,284）：
    - **batch 4 → 5,517 步**（每步 8,196 位置）
    - **batch 2 → 11,033 步**（每步 4,098 位置）
  - 注意：lead 的 `_sft10_v5_audit.json` 里 `steps_1ep_pack4=5,488` 是**未计 EOS（235,567 token）、
    未扣 346 条 <16tok 行**的近似；按 5,488 跑 batch4 会少 29 步 ≈ 229,636 token（≈0.5%、约 1,200 行）
    没见到。要用 **5,517**（删 300 行 new small 后：**5,513** / b2 **11,025**）。
  - **必须加 `--no-replacement`**：trainer 默认有放回采样；按 1-epoch 步数跑有放回只会覆盖
    ≈63% 不同行（1−e⁻¹），不是“1 epoch”。加 `--no-replacement` 后才会全部行恰好一遍。
    `--token-mix` 在 no-replacement 下只改顺序，不改一个 epoch 的实际 token 份额。
  - 所有行 ≤2049 token（**无任何行被截断**，lost answer tokens=0），seq=2048 合理。
- **显存/OOM**：A800 80GB 当前空闲（0 MiB used）。已有实测日志：
  - SFT-8：`batch 2 / seq 2048 / pack 1 / block-diagonal mask` → **峰值 58.0 G**（`/root/_sft8_train.log`）；
  - v5 stage5、stage6：`batch 4 / seq 2048 / pack 1` 全程跑完 → **峰值 60.1 G**
    （`/root/_sft_v5_stage5.log`、`_sft_v5_stage6.log`）。
  → 80GB 卡离 OOM 还有 ~20GB；**batch 4 已有成功先例，batch 2 更稳**。建议首 100 步观察显存。
- 时间按前次实测 ~2,700 answer tok/s：33.9M / 2,700 ≈ 3.5 小时/epoch（batch4 约 5,517×(~2s)≈3h）。
- 磁盘 /root/autodl-tmp 132GB 可用，输出 ckpt ~6GB，足够。

建议启动命令（删 300 行 new small + 3 行 nts 后把 steps 改为 5,513；否则 5,517）：

```bash
cd /root/repo
CUDA_VISIBLE_DEVICES=0 /root/miniconda3/bin/python -u ops/train/_sft_from_ckpt_051.py \
 --init /root/autodl-tmp/ckpt_sft_233000_v5_clean.pt \
 --sft /root/autodl-tmp/sft_v20/sft10_v5.jsonl \
 --out /root/autodl-tmp/ckpt_sft_v5_stage10.pt \
 --pack 1 --no-replacement --steps 5517 \
 --batch 4 --seq 2048 --lr 2.5e-7 --warmup 100 --log-every 100
```

（若要 batch2：`--batch 2 --steps 11033`；当前 `/root/repo/ops/train/_sft_from_ckpt_051.py` sha256
`8b452ef...` 与本地已修版本一致，含 `--pack/--no-replacement/--token-mix`。）

## 7. 必须修 / 建议修（按优先级）

**P0（必修，低成本；修完即 PASS）**
1. **删掉 or 重做 `longified_small_recipe` + `longified_small_bj_fact`（300 行）**：
   recipe 52/200 prompt 残句 + 2 条元话语；bj 6 条人口错 + 9 条朝阳面积错（≈69/300 可定位坏行）。
   删整桶只损失 0.127% 行 / 0.078% answer token。若想保留好行：至少删上述 69 行。
2. **删 3 条 nts 近似泄漏的 v5_replay 行**（行号 106560、173935、234543；按 prompt 子串匹配删）。
3. **训练参数**：`--pack 1 --no-replacement --steps 5,517`（b4；删 small 后 5,513）/ b2 `11,033`。
   不要用 5,488；不要省略 `--no-replacement`。

**P1（建议，非阻断）**
4. 明确 init：233k raw → `ckpt_a3/latest.pt`；233k-SFT 派生 → `ckpt_sft_233000_v5_clean.pt`。
   两者别混叫“233k 基座”。
5. 记录残余：v5_replay ~3–4% 的 code_exec 题面截断、long_answer 分段/照抄、标准号串号；
   尚未单独清理。它们不改变 95% 结论，但下一版可加规则：
   prompt 以 `You should find a sequence of em` 等截断句结尾的、或 long_answer 要求分段却不分段的。
6. 口径外公式：91 行 prose 答案用 `\(...\)` 行内 LaTeX（v5_replay 90, e_math 1），若“无 LaTeX”
   是硬约束需另删；旧 H6 正则看不到这些。

**P2（可接受/留意）**
7. answer 精确重复 20,381 行（多为模板化短答/拒绝），非错误；如介意可按 tag 去重。
8. E API 是 100% 追溯到的 API 生成料（86,371/86,371），不是人工事实金标；本次只做 50 条初判=50/50。

## 8. 方法局限

- 200 条质量与 52/200 recipe prompt 判断为 DeepSeek LLM 初判 + 人工看错误；**不是人工金标准**，
  不是模型训练后的能力证据。E API 事实未全量核验。
- new small 的七普/面积对照来自公开官方数据（北京市七普公报 2021-05-19；朝阳/昌平/大兴政府概况）；
  我的比对只覆盖数值，不覆盖“这道题是否值得教”。
- 抽样/判卷文件位于本机临时目录 `%TEMP%\sft10_preflight\`（`sample200_v5.jsonl`、
  `sample200_v5_judged.jsonl`、`small30.jsonl`、`small_bj_all.tsv`、`recipe_bad_prompt_ids.json` 等），
  未写入仓库；seed 与口径已在本报告写明，可复现。
