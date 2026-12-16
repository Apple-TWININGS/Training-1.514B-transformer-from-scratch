# 判错短事实逐条修复（不删除）+ v2 语料（2026-12-16）

> 按用户要求：**判错的 5,883 条短事实逐条重写答案，不删除行**；并把 610 题目/知识点加回训练版本（v2 保留原始 mix 的全部行），之后用**新题集**验收，610 不再作独立评测。

## 一、逐条修复结果（`ops/sft/_repair_answers.py`）

- 输入：`mix_v7.dedup.jsonl` 中事实核查缓存判 `no` 的短事实 5,883 条（law_qa 5,524；biz 178；short_know 145；k12 14；domain_policy 9；knowledge 6；know 4；domain_oss 3）
- 方式：DeepSeek 批量重写（batch5，法律题用法律编辑提示）；改写后用“事实/法律正确 + 直接回答问题 + 不编造”判官复核；未过的再严格重写一轮并复核
- 结果：**5,789 条复核 yes（98.4%）**；**94 条两轮后仍 no（law_qa 80、biz 10、short_know 4）保留改写答案、不删除**（多为判官过严/题目本身歧义，例如刑法主刑/附加刑、海商法 244 条等）
- 样例（旧→新）：
  - 职业中介：“《社会法-就业促进法》第一条”→“《就业促进法》规定，未经依法许可和登记不得从事职业中介活动”（不再编造条号/书名）
  - “你是人吗”：旧“算是吧。不过我现在能陪你吃烧烤…”→“不是。我是人工智能语言模型，不是人类…”（fact_fix 覆盖）
  - 强制执行条件、海商法保险免责、夫妻债务/保证责任等：改为直接回答+不编造当事人/法条
- 明细：`.cache/law_repair_answers.jsonl`（含 key/tag/旧答/新答/status）、报告 `.cache/audit/law_repair_answers_20261216.md`

## 二、v2 语料（全保留、含 610 知识点）

- 构建：以原始 `mix_v7.dedup.jsonl` **195,594 行全保留**为底（不删 610 exact/near、不删 fact227、不删 tool），替换 5,883 条答案为修复版；并入 `fact_fix_20261215` 572 条（1 条覆盖同一问题，571 条追加）
- 结果：**196,165 行**；`law_qa` **19,959 条不变**；610 原题保留在训练中（**610 不再作独立评测**）
- 051：`/root/autodl-tmp/mix_v7_v2.jsonl`，md5 `1fc65cc54475deb8ee51afc5ab04a3be`（158MB）
- 说明：原 mix 里 1 条 open20-v2 near（sqrt(d_k) 改写题）也保留，因此 open20-v2 后续只作参考；新验收用 `docs/bench/bench_new_20261216.jsonl`（独立性 0/0/0）

## 三、v2 SFT 臂

- 051，基座 `ckpt_a3_228500.pt`，数据 `mix_v7_v2.jsonl`（196,165 行，可用 195,428），style80 权重（fact_fix 采样 19.9%），1500 步、batch4、seq2048、lr1e-6
- 训练：11:02:55–11:23:25；末 loss 2.4343；显存 60.1G
- ckpt：`/root/autodl-tmp/ckpt_sft_228500_v2_allkeep_style80.pt`，md5 `968ef25b5ba4320207faa2a6a76d3df4`（6.05GB）
- 评价：**只看新题集**（见 `docs/bench/bench_new_20261216_results.md`）；610 已进训练，不用于验收
