# 知识 CPT 300M pilot：事实到底能不能学进去（2026-12-11）

> 机器：002（`autodl-container-304c4b8481-b1c13239`，2×A800 80GB）
> 任务：task-3。用 **300M token pilot** 验证「知识 CPT 真能把事实学进模型」，据此给
> **A' 方案第三段 = 0.8B token 知识 CPT（从 step 220,250 起，4,069 步）** 的 **go / no-go**。
> 基线：`/root/autodl-tmp/ckpt_v7_full/latest.pt` = **A' 第一段结束的 step 220,250 基座**
> （A' 第一段：从 200,750 用修复语料跑到 220,250，`--tokens 43.302912e9 --stages 0.80,0.95`，
> 结束 lr = 5e-6 地板；完成标志 `/root/_a2_anneal60_done.txt`）。
> 产物：`docs/bench/fact_probe_120.jsonl`、`docs/bench/fact_probe_control_20.jsonl`、
> `ops/eval/_fact_probe.py`、`ops/eval/_fact_probe_diff.py`、`ops/data/_build_knowledge_cpt.py`、
> `ops/data/_extract_fact_probe.py`、`ops/data/_curate_fact_probe.py`、
> `ops/train/_make_pilot_init.py`、`ops/train/_launch_know_pilot.sh`。
> 未 commit，未动 `ckpt_v7_full` 与退火训练。
>
> ## 分支声明（重要）
>
> **③（0.8B 知识 CPT）从 step 220,250 的退火基座起跑，不继承 pilot 结束后的权重。**
> pilot 与 ③ 是**两条独立分支**：pilot 的全部输出只写 `/root/autodl-tmp/ckpt_know_pilotA`
> （必要时 `ckpt_know_pilotB`），**绝不回写 `/root/autodl-tmp/ckpt_v7_full/latest.pt`**；
> base 目录对本 pilot 是只读的。pilot 的作用只是给 ③ 的 go/no-go 提供证据，不参与 ③ 的权重初始化。
>
> ③ 的 ckpt 也走独立目录（建议 `/root/autodl-tmp/ckpt_know_cpt_full/`），不写 `ckpt_v7_full/latest.pt`。
> **若 ③ 的回归闸（§9）不过 → ③ 作废，最终基座回退为 step 220,250。**

## 0. 结论（先给 go/no-go）

【待填：acc_base → acc_pilotA / acc_pilotB、差值、610 知识维、对照、结论】

---

## 1. 为什么要做这个 pilot

`docs/data/pretrain-fact-density-20261211.md` 的审计结论：v7 基座知识类掉分的主因**不是语料脏，
而是知识供给结构**——退火最后 4.24B token 里，中文维基 1.79B 在 `_clean_corpus_002b.py` 的
`LIMIT=200_000_000` 头部截断里被**整段丢弃**，`new_encyclopedia` 只剩扫描图书（理科教材为主）。
于是「修语料 + 跑知识 CPT」成为候选方案。A' 方案把这条路径拆成三段：

1. ① 从 200,750 用修复语料跑到 **220,250**（60% 切点，lr 到 5e-6 地板）——本报告把它当基线；
2. ②（本报告）**300M 知识 CPT pilot** —— 先证明事实学得进去、再决定是否投 ③；
3. ③ 从 220,250 起跑 **0.8B 知识 CPT**（4,069 步，lr re-warmup 5e-6→2e-5，线性到 1e-6）。

Pilot 要同时回答两件事：

- **机理**：重复够（3 遍）时，知识 CPT 到底能不能把「实体-属性」事实学进去？（pilotB）
- **预算**：按 ③ 的配方、用**比 ③ 更乐观的暴露量**跑，涨得够不够 8pp？（pilotA）

## 2. 语料

### 2.1 来源与组成

全部**软链接**到未截断的 full pool `/root/autodl-tmp/corpus-v2-full-v8ianneal-code18d/`
（不复制 bin，磁盘占用 20KB）：

| profile | 内容 | 来源 shard |
|---|---|---|
| `wiki` | 中文维基（1.79B 池里切片） | `new_encyclopedia/zhwiki_clean__zhwiki_p0_00XX.bin` |
| `encyclopedia` | 扫描图书 + 百科条目 | `books_zh2__*.bin` + `encyclopedia__enc0x_*.bin` |
| `code` | 代码回放 + 英文代码 | `replay_code/…` + `new_foreign_code/…` |
| `zh_replay` | 中文网页 + 中文回放 | `new_zh/…` + `replay_zh/…` |

### 2.2 三套 manifest

**池子（③ 全量 CPT 用）** `/root/autodl-tmp/corpus-knowledge-cpt/manifest.json`
（`total_sample_weight = 2.0B`）：

| profile | 权重 | 占比 | unique token | ③ 的 0.8B 预算下的遍数 |
|---|---:|---:|---:|---:|
| wiki | 1000M | 50% | 1006.8M | 0.40 |
| encyclopedia | 400M | 20% | 452.0M | 0.35 |
| code | 300M | 15% | 1500.0M | 0.08 |
| zh_replay | 300M | 15% | 351.6M | 0.34 |

**pilotA（主实验，300M = ③ 预算的 37.5%）** `/root/autodl-tmp/corpus-knowledge-cpt/pilotA/`：

| profile | 权重 | 占比 | unique token | 遍数 | ③ 的遍数 | 倍数 |
|---|---:|---:|---:|---:|---:|---:|
| wiki | 150M | 50% | 199.3M（4 片） | **0.75** | 0.40 | 1.9× |
| encyclopedia | 60M | 20% | 100.0M（2 片） | 0.60 | 0.35 | 1.7× |
| code | 45M | 15% | 300.0M（3 片） | 0.15 | 0.08 | 1.9× |
| zh_replay | 45M | 15% | 57.1M（1 片） | 0.79 | 0.34 | 2.3× |

> **这是有意选的「乐观上界」**：pilotA 的每桶遍数 ≈ ③ 的 2 倍。理由：
> ① 若连 2 倍暴露都学不进 8pp，③（0.4 遍）不可能更好 → 结论「不跑」很硬；
> ② 若 pilot 过了，③ 只能打折，需要看逐题差异判断是「记住了」还是「题型适应」。
> 外推时必须带上这个折扣（见 §6）。

**pilotB（重复诊断臂，300M 预算）**：与 A **完全相同，只把 wiki 从 4 片减到 1 片**
（49.8M unique → wiki **3.01 遍**，其余 0.60/0.15/0.79 不变）。只有 pilotA 不达标时才跑。

### 2.3 为什么值得从 code18d 取

code18d 是**未做 200M 头部截断**的 full pool；退火实际用的 `corpus-v2-full-v8ianneal-clean`
里维基是 0。也就是说：**探针里 60 道维基事实题所依赖的那批文本，正是这一轮退火没怎么喂过的层**。

## 3. 探针

### 3.1 组成：120 题 = 60 + 60

| 组 | 题量 | 来源 | 测什么 |
|---|---:|---|---|
| `dim=knowledge` | 60 | 610 题库（`docs/bench/bench300-v3.json`）里 `dim=knowledge` 的 87 题 | 通用知识「**别掉**」 |
| `dim=fact` | 60 | 中文维基 **shard 0001** 的首段 | 语料事实「**学到没**」 |

`docs/bench/fact_probe_control_20.jsonl`（20 题）是**对照**：同格式事实题，取自维基 shard
0006–0008 —— 它们**在 2B 池里、但不在 pilot 切片里**（pilot 只含 0001–0004），训练时 0 暴露。
如果 pilot 在这批题上也涨，说明涨的是「问答格式适应」而不是「事实」。

### 3.2 60 道 610 知识题怎么挑的

- 58 道 `check.all` 只有一组的题**全收**；
- 补 3 道多组题（曹雪芹 / 马里亚纳海沟 / 猫科，各组答案互为别名）；
- 剔掉 q295「五线谱…」——标准答案「五线谱」出现在题面里，复读题面就能对；
- `accept` 保留题库原始同义答案，判分用「包含其中任一」。

### 3.3 60 道语料事实题怎么抽的（`ops/data/_extract_fact_probe.py`）

1. 从 shard 0001 随机抽 300 个 24k-token 窗口，按 EOS 切出 2,471 篇文章；
2. 用模板从**首段**抽「实体-属性」：生年 / 原名·本名·幼名 / 字 / 又名·又称·简称·全称 /
   首都 / 最高峰 / 成立年 / 面积·海拔·长度等数值；
3. 过滤器：答案 ≥2 字符、证据句里答案只出现 1 次、答案不含标点、实体去重；
4. 人工过一遍（`ops/data/_curate_fact_probe.py` 的 `DROP` / `PATCH`），修掉
   「乐队/事件的出生年」这类语义错抽、补繁简变体、把「简称 A 或 B」拆成两个 accept。

最终 60 题 = **20 别名 / 15 原名 / 15 字 / 6 成立年 / 2 数值 / 2 首都**，60 个不同实体，
全部落在 wiki shard 0001 —— 这一片在 A 臂里约 0.75 遍、在 B 臂里约 3 遍，**同一批题可直接对比**。

### 3.4 判分（`ops/eval/_fact_probe.py`）

任务书口径「生成文本包含标准答案即算对」，在此基础上做了三处稳健化：

1. 去空白 + ASCII 小写；
2. **繁体→简体字符映射**（语料简繁混排，如「東璧」/「东璧」都算对）；
3. 纯 ASCII 答案（数字/缩写）走**词边界**匹配，避免答案 `5` 命中 `15`。

模型加载与生成**完全复用** `ops/eval/_eval610.py`（等于 `_board610_run.py` 那条路径）：
`ev.build(ckpt)` + `ev.gen(model, tok, "问：{q}\n答：", max_new)`，贪心 + 3-gram 去复读。

## 4. 训练配置

| 项 | 值 | 说明 |
|---|---|---|
| 训练器 | `ops/train/_train_1b_v2_smoke.py`（共享版，run-restarter 已打 **RELWARM + EXPECT_STEP0** 补丁，env-gated，不影响正在跑的①） | 与 ③ 同一个 CPT 训练器，2 卡 DDP |
| 起点 | `ckpt_v7_full/latest.pt`（A' 第一段 **step 220,250**） | `_make_pilot_init.py` 硬断言 `base.step == 220250`（否则 exit 3）；权重原样搬、**保留 step/tokens_seen=220,250 / 43.302912e9**、Adam 状态重置为空。训练器侧再用 `EXPECT_STEP0=220250` 二次断言 |
| 数据 | `V2_CORP=…/pilotA` | `V2Sampler` 按 manifest `sample_weight` 抽 |
| 规模 | `micro 3 × seq 4096 × accum 8 × 2 卡` = 196,608 token/步；**`--tokens 43.6027392e9` → total_steps 221,775 → 1,525 步 = 299.8M token** | 与 ①/③ 同 per_step，步数可换算 |
| lr | `2e-5`，`--warmup 200`，**`RELWARM=1 WARM_STEP0=220251 WARM_FLOOR=0.25 EXPECT_STEP0=220250`** → 第一步 lr=5.0e-6，step 220,451 到 2e-5；`--stages 0.0,0.99931` → decay 从 step 221,622 起，最后 153 步线性到 1e-6 | 与 ③ 配方逐项一致；`_check_pilot_lr.py --simulate` 三项自检 0.0% 偏差；训练起后用 `--log` 逐行核验 |
| 保存 | `--save-every 250`（220,500 / 220,750 / … / 221,750） | 最后一步 221,775 不是 250 的倍数，**实际最终 ckpt = step 221,750**（少最后 25 步 = 4.9M token，1.6%，末段 lr≈1e-6，可忽略） |
| 输出 | `/root/autodl-tmp/ckpt_know_pilotA`、`…/pilotB` | 独立目录，不碰 `ckpt_v7_full` |

**与 ③ 的一致性**：pilot 用 `RELWARM=1 WARM_STEP0=220251 WARM_FLOOR=0.25` 复现「5e-6 → 2e-5」
的 re-warmup，再用 `--stages 0.0,0.99931` 在最后 153 步线性降到 1e-6，与 ③ 的配方逐项对齐。
`_check_pilot_lr.py --simulate` 的离线自检：step 220,251 lr=5.0e-6、step 220,451 lr=2.0e-5、
step 221,775 lr=1.0e-6，**三项偏差 0.0%**；训练起来后同一脚本加 `--log` 可对真实
`log.jsonl` 再核一遍（偏离 >10% 直接 exit 1）。

## 5. 结果

【待填】

## 6. 方法局限与 no-go 论证

**（1）pilotA 是「乐观上界」，不是③的等比缩小。** pilotA 的每桶遍数 ≈ ③ 的 2 倍
（wiki 0.75 vs 0.40、百科 0.60 vs 0.35、代码 0.15 vs 0.08、中文 0.79 vs 0.34），
因为 300M 预算摊在故意缩小的 unique 切片上。所以：

> **no-go 判定基于「学习力度上界」，不基于 token 量上界。** pilot 300M × 2 倍暴露 ≈ 600M token，
> 仍少于 ③ 的 800M；但 pilot 的学习力度（wiki 0.75 遍 vs ③ 0.40 遍）是上界。
> 连 2× 力度 + 300M 都到不了 8pp，则正常力度 + 800M 的预期更差。
> 若 pilot 未过，砍 ③ 前需再问一句「是力度不够还是量不够」。

注意这句话**不能**读成「pilot 的 token 量是上界」——pilot 的 300M 比 ③ 的 800M 少，
所以「量」不是上界；上界的是**每个事实被见到的遍数**。

**（2）探针事实全部来自 wiki shard 0001。** 好处是 A/B 两臂同题可比；代价是它们同时也是
①段（修复语料含全部 36 片 wiki）见过 ~0.2–0.3 遍的文本，所以 `acc_base` 不是「零知识」，
pilot 要涨过的是「已见过 0.3 遍 + 再学 0.75 遍」的增量，比真·新知识更难。

**（3）判分是「包含标准答案」。** 答案 ≥2 字符、繁简归一、ASCII 词边界，仍会有少量假阳
（比如模型答「北京故宫」而答案是「故宫」）；两臂同口径，对 Δ 影响有限。

**（4）对照 20 题只覆盖维基 shard 0006–0008。** 它能识别「问答格式适应」和「通用知识漂移」，
但不能识别「所有维基事实都变好」这种全局效应；后者靠 610 知识维 + 逐题差异判断。

## 7. 结论与建议

【待填】

## 8. 复现

```bash
# 0) 语料（软链接，秒级）
python /root/repo/ops/data/_build_knowledge_cpt.py
python /root/repo/ops/data/_build_knowledge_cpt.py --verify
python /root/repo/ops/data/_sampler_selftest.py           # CPU 校验配比

# 1) 探针（候选 → 人工筛选）
python /root/repo/ops/data/_extract_fact_probe.py --windows 300 > /root/autodl-tmp/fact_candidates.jsonl
#    （候选拉回本地 .cache/fact_candidates.jsonl 后）
python ops/data/_curate_fact_probe.py                     # → docs/bench/fact_probe_120.jsonl

# 2) 等 A' 第一段：/root/_a2_anneal60_done.txt（step 220,250）
#    基线（base 只读）
EVAL_DTYPE=bf16 python ops/eval/_fact_probe.py --ckpt /root/autodl-tmp/ckpt_v7_full/latest.pt \
    --probe docs/bench/fact_probe_120.jsonl --out /root/autodl-tmp/eval/fact_base.json
EVAL_DTYPE=bf16 python ops/eval/_fact_probe.py --ckpt /root/autodl-tmp/ckpt_v7_full/latest.pt \
    --probe docs/bench/fact_probe_control_20.jsonl --out /root/autodl-tmp/eval/fact_base_control.json
EVAL_DTYPE=bf16 python ops/eval/_eval610.py --ckpt /root/autodl-tmp/ckpt_v7_full/latest.pt \
    --out /root/autodl-tmp/eval/base_610.json

# 3) pilot
python ops/train/_make_pilot_init.py --base /root/autodl-tmp/ckpt_v7_full/latest.pt \
    --out /root/autodl-tmp/ckpt_know_pilotA/latest.pt          # 断言 base.step==220250
bash ops/train/_check_pilot_lr.py --simulate                   # lr 曲线三项自检
bash ops/train/_launch_know_pilot.sh smoke A                   # 30 步冒烟 + lr 实测
python ops/train/_check_pilot_lr.py --log /root/autodl-tmp/ckpt_know_smoke_A/log.jsonl
nohup bash ops/train/_launch_know_pilot.sh train A > /root/_know_pilotA.log 2>&1 &

# 4) 评测 + 逐题差异
EVAL_DTYPE=bf16 python ops/eval/_fact_probe.py --ckpt /root/autodl-tmp/ckpt_know_pilotA/latest.pt \
    --probe docs/bench/fact_probe_120.jsonl --out /root/autodl-tmp/eval/fact_pilotA.json
EVAL_DTYPE=bf16 python ops/eval/_fact_probe.py --ckpt /root/autodl-tmp/ckpt_know_pilotA/latest.pt \
    --probe docs/bench/fact_probe_control_20.jsonl --out /root/autodl-tmp/eval/fact_pilotA_control.json
EVAL_DTYPE=bf16 python ops/eval/_eval610.py --ckpt /root/autodl-tmp/ckpt_know_pilotA/latest.pt \
    --out /root/autodl-tmp/eval/pilotA_610.json
python ops/eval/_fact_probe_diff.py --base /root/autodl-tmp/eval/fact_base.json \
    --pilot /root/autodl-tmp/eval/fact_pilotA.json
```


## 9. 回归闸（③ 0.8B 跑完后，必须做）

pilot 只验「知识学没学到」，**验不到「行为维裂开」**。所以 ③ 跑完、被当作最终基座之前，
必须做一次「220,250 基座 vs ③ 基座」的回归对比（③ ckpt 目录 /root/autodl-tmp/ckpt_know_cpt_full/）：

| 检查项 | 口径 | 红线 | 结果 |
|---|---|---|---|
| 610 总分 | ops/eval/_eval610.py（语义 + 规则同 610 榜口径） | 掉 **>5 分** → ③ 作废 | 【待填】 |
| 工具维 agent | 610 里的 tool/agent 125 题 | 掉 **>10%** → ③ 作废 | 【待填】 |
| 安全维 | 610 safety 49 题 | 掉 **>5%** → ③ 作废 | 【待填】 |
| K12 | 610 里 K12 相关题（+ 抽样的知识题） | 记录，不作单独红线 | 【待填】 |
| 回归闸结论 | 全过 → ③ 基座作为最终基座；任一红线 → **③ 作废，最终基座回退 = step 220,250** | | 【待填】 |

> 「③ 作废」的含义：不采用 ckpt_know_cpt_full/latest.pt，最终基座仍是
> /root/autodl-tmp/ckpt_v7_full/latest.pt（step 220,250）。③ 的 ckpt 保留在独立目录供复盘，
> 但不进入下一阶段（SFT/评测）。
