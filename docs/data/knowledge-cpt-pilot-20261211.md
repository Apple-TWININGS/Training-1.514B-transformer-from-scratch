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
| 训练器 | `ops/train/_train_1b_v2_smoke.py` | 与 ③ 同一个 CPT 训练器，2 卡 DDP |
| 起点 | `ckpt_v7_full/latest.pt`（A' 第一段 step 220,250） | `_make_pilot_init.py` 复制权重，**step/tokens_seen 归零**（否则续训逻辑会 `total_steps <= step0` 直接退出）；优化器状态重置为空（新阶段重新积累 Adam 动量，也省 12GB） |
| 数据 | `V2_CORP=…/pilotA` | `V2Sampler` 按 manifest `sample_weight` 抽 |
| 规模 | `micro 3 × seq 4096 × accum 8 × 2 卡` = 196,608 token/步；**1,525 步 = 299.8M token** | 与 ①/③ 同 per_step，速度与步数可直接换算 |
| lr | **`2e-5`，warmup 200 步，之后线性衰减到 1e-6（5% 地板）** | 与 ③ 配方一致 |
| 阶段 | `--stages 0.0,0.0` | 从第 1 步就进 decay 通道 =「warmup 后一路衰减」 |
| 保存 | `--save-every 305`（305/610/915/1220/1525 步各存一次） | 保证最后一步有 ckpt |
| 输出 | `/root/autodl-tmp/ckpt_know_pilotA`、`…/pilotB` | 独立目录，不碰 `ckpt_v7_full` |

**与 ③ 的唯一差异**：③ 的 re-warmup 是从 **5e-6** 抬到 2e-5，而训练器的 warmup 只能从 0 抬到
`--lr`。前 200 步的 lr 差 ≤5e-6，只占全程 1,525 步的 13%，对总更新量影响 <0.5%，可忽略；
如果 run-restarter 的 RELWARM 补丁落地后提供了等价环境变量，pilot 会改用同一开关（见 §6 备注）。

## 5. 结果

【待填】

## 6. 结论与建议

【待填】

## 7. 复现

```bash
# 0) 语料（软链接，秒级）
python /root/repo/ops/data/_build_knowledge_cpt.py
python /root/repo/ops/data/_build_knowledge_cpt.py --verify
python /root/repo/ops/data/_sampler_selftest.py           # CPU 校验配比

# 1) 探针（候选 → 人工筛选）
python /root/repo/ops/data/_extract_fact_probe.py --windows 300 > /root/autodl-tmp/fact_candidates.jsonl
#    （候选拉回本地 .cache/fact_candidates.jsonl 后）
python ops/data/_curate_fact_probe.py                     # → docs/bench/fact_probe_120.jsonl

# 2) 基线（等 /root/_a2_anneal60_done.txt）
EVAL_DTYPE=bf16 python ops/eval/_fact_probe.py --ckpt /root/autodl-tmp/ckpt_v7_full/latest.pt \
    --probe docs/bench/fact_probe_120.jsonl --out /root/autodl-tmp/eval/fact_base.json
EVAL_DTYPE=bf16 python ops/eval/_fact_probe.py --ckpt /root/autodl-tmp/ckpt_v7_full/latest.pt \
    --probe docs/bench/fact_probe_control_20.jsonl --out /root/autodl-tmp/eval/fact_base_control.json

# 3) pilot（init + 冒烟 + 训练）
bash ops/train/_launch_know_pilot.sh init  A
bash ops/train/_launch_know_pilot.sh smoke A
nohup bash ops/train/_launch_know_pilot.sh train A > /root/_know_pilotA.log 2>&1 &

# 4) 评测 + 逐题差异
EVAL_DTYPE=bf16 python ops/eval/_fact_probe.py --ckpt /root/autodl-tmp/ckpt_know_pilotA/latest.pt \
    --probe docs/bench/fact_probe_120.jsonl --out /root/autodl-tmp/eval/fact_pilotA.json
python ops/eval/_fact_probe_diff.py --base /root/autodl-tmp/eval/fact_base.json \
    --pilot /root/autodl-tmp/eval/fact_pilotA.json
```
