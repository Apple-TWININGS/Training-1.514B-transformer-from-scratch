# 独立核验：A' 第一段退火① 与知识 CPT pilot 启动条件（2026-12-11）

> 核验人：verify-run（独立核验子代理，**只读**）
> 机器：002 `autodl-container-304c4b8481-b1c13239`（2×A800 80GB），容器时区 CST
> 核验窗口：2026-12-11 04:47–04:55（CST）
> 方法：ssh 只读读取 `/root/_v7a2_anneal60.log`、`/root/autodl-tmp/ckpt_v7_full/log.jsonl`、
> `/proc/<pid>/cmdline|environ`、`nvidia-smi`、`torch.load(..., mmap=True)` 读 ckpt 元数据、
> `nice -n 19 ionice -c3 md5sum` 算校验和；本地只读 `docs/bench/*.jsonl` 与 `ops/**`。
> **未修改 002 任何文件、未触碰训练进程、未 commit。**

## 0. 一句话结论

| 问题 | 结论 |
|---|---|
| ① 是否真在正确参数下运行 | **✓ 是**：`--tokens 43.302912e9 --stages 0.80,0.95 --lr 1e-4`、`V2_CORP=…v8ianneal-fixed`、从 ckpt step **200,750** 续训、**无** RELWARM/WARM_STEP0 |
| lr 三点实测值 | **点 1 = 1.0e-4（实测 ✓）**；点 2/3 **尚未跑到**（当前 step 200,850），代码反推：**209,238 → 9.9995e-5 起降**、**219,700 → 5.0e-6 地板**、220,250 → 5.0e-6。⚠ `log.jsonl` 里 step 219,700 的 `5.7397e-5` 是 **04:36 重启前旧 run 的遗留行**，不是本 run 证据 |
| ckpt 与备份 | **✓ 全部完好**：`latest.pt`=`snap_latest.pt`（step 200,750，md5 相同），`step223k_backup.pt`（step 223,000），三件同尺寸 18,163,940,515 B、mmap 加载成功、`opt.state` 310 项 |
| pilot 启动条件是否写死 | **✗ 否**：GPU 占用检查 ✓、init 归零 ✓，但脚本用的是 **300M / 归零 init** 的另一套方案（`--tokens 300e6 --stages 0.0,0.0 --lr 2e-5 --warmup 200`），**不是** `--tokens 43.6027392e9 --stages 0.0,0.99931`；`RELWARM/WARM_STEP0/WARM_FLOOR` 在整个 `/root/repo` **零命中**，训练器根本没有这个补丁。③「从 220,250 起跑」报告写了 ✓，「不继承 pilot 权重」**没有明写** ✗ |

---

## A. 退火① 是否真按参数在跑

### A.1 参数与起跑点 ✓

**日志本身没有参数行**（首行是 torchrun 的 OMP 警告），参数以进程真身为准：

```text
$ tr '\0' ' ' < /proc/445977/cmdline
/root/miniconda3/bin/python -u ops/train/_train_1b_v2_smoke.py --config config-1_5b.yaml
  --micro 3 --seq 4096 --accum 8 --out /root/autodl-tmp/ckpt_v7_full
  --tokens 43.302912e9 --stages 0.80,0.95 --mix {} --lr 1e-4
  --save-every 250 --log-every 10
```

```text
$ tr '\0' '\n' < /proc/445977/environ | grep -Ei 'V2_|RELWARM|WARM_|SAMPLER|OMP'
TRAIN_COMPILE=1
SAMPLER_FF=0
SAMPLER_SELFTEST=1
V2_CORP=/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed
OMP_NUM_THREADS=1
```

日志里的对应行（`/root/_v7a2_anneal60.log`）：

```text
配额：22 个桶 · 合计 35.714B token
续训：ckpt step 200750 · 已看 39.47B token
预算：43.3B token（来源：命令行）
V2Sampler: 33 profiles @ /root/autodl-tmp/corpus-v2-full-v8ianneal-fixed
2 卡 · {...} · micro 3 × seq 4096 × accum 8 → 196,608 token/步 · 总 220,250 步 · 目标 43.3B
══ 进入 mid 阶段（进度 91%）· 配比乘数 {}
  step 200760 · loss 2.6926 ·    16,731 tok/s · 74.0 GB/卡 · 已看 39.47B · new_zh_mnbvc/new_zh_mnbvc · gnorm 0.60
```

**自洽性校验**：`220,250 × 196,608 = 43,302,912,000` = 命令行 `43.302912e9`，**精确吻合**（不是凑数）。
起跑 step 200,750 与 ckpt 实读一致（见 B）。"进度 91%" = `200,750/220,250`，此时 `step/total=0.911 ≥ 0.80`，
所以第一个日志行就打印"进入 mid 阶段"（mid 不改 lr，`apply_stage` 的 mix 乘数为 `{}`）。

### A.2 lr 三点：只实测到点 1，点 2/3 尚未到达

**step 行不打印 lr，但训练器每 `log-every` 步往 `ckpt_v7_full/log.jsonl` 写一行带 lr 的记录**（每步都算 lr，
只是每 10 步落一次盘）。本 run 追加段首行（line 5102）：

```json
{"step": 200760, "loss": 2.69262, "tokens": 39471022080, "lr": 0.0001, "bucket": "new_zh_mnbvc", ...}
```

| 采样点 | 实测 lr | 依据 |
|---|---|---|
| step 200,760 / 200,810 / 200,850 | **0.0001 = 1.0e-4** | `log.jsonl` 本 run 追加段，全部 `"lr": 0.0001` ✓ |
| step ≈209,238 | **未到达**（当前 200,850） | 需再跑 8,388 步 |
| step ≈219,700 | **未到达** | 需再跑 18,850 步 |

当前训练只跑了 100 步（04:36:39 起，04:53:20 到 200,850，≈9.9 s/步 → 约 **53 小时**后才能到 219,700），
因此点 2/3 **不可能有本 run 的实测值**，只能按代码反推。

**代码依据**（`ops/train/_train_1b_v2_smoke.py`，远程 md5 `59fb8c5d76326bad664bbb86d2d7d2dd`）：

```python
# L164-165 / L173
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--warmup", type=int, default=2000)
ap.add_argument("--stages", default="0.75,0.93", help="base->mid->decay 的分界（按步数比例）")
...
# L346
bounds = [float(x) for x in a.stages.split(",")] if a.stages else []
...
# L418-427
for step in range(step0 + 1, total_steps + 1):
    apply_stage(step / max(1, total_steps))
    warm = min(1.0, step / max(1, a.warmup))
    if bounds and len(bounds) >= 2 and step / max(1, total_steps) >= bounds[1]:
        tail = (step / max(1, total_steps) - bounds[1]) / max(1e-9, 1 - bounds[1])
        lr_scale = warm * max(0.05, 1.0 - tail)   # 线性衰减到 5% 地板
    else:
        lr_scale = warm                              # base/mid：恒 1.0
    g["lr"] = a.lr * lr_scale
```
（`--warmup` 未传 → 默认 2000；本 run step≫2000 ⇒ `warm=1`。）

代入 `T=220,250`、`bounds[1]=0.95`、`a.lr=1e-4` 反推：

| step | lr（公式） | 说明 |
|---|---:|---|
| 200,750 | 1.0e-4 | 起点 |
| 209,237 | 1.0e-4 | decay 前最后一步 |
| **209,238** | **9.9995e-5** | `step/T ≥ 0.95` 首次成立，**开始降**（幅度 0.005%，线性起点） |
| 219,699 | 5.0034e-6 | 逼近地板 |
| **219,700** | **5.0e-6** | `0.95×T = 209,237.5`，`tail=0.95` 处触 5% 地板（`step=219,699.375`） |
| 220,250 | 5.0e-6 | 终点 |

即 `decay 起点 = 0.95×220,250 = 209,237.5`、`地板点 = 209,237.5 + 0.95×(220,250−209,237.5) = 219,699.375`，
与任务预期（209,238 起降、219,700+ 为 5.0e-6）在取整意义上**一致**。

> ⚠ **陷阱（必须记住）**：`log.jsonl` 是非单调的混合文件。旧 run 一直写到 step 223,050（line 5101），
> 本 run 才从 line 5102 以 200,760 重新追加。文件里 `{"step": 219700, ... "lr": 5.739709453487675e-05}`
> 和 `{"step": 223000, ... "lr": 4.3238744111413385e-05}` 是 **04:36 之前那套旧参数 run 的遗留行**
> （旧 lr 曲线对应总步数≈233,105、decay 起点≈90%，与本次 220,250/95% 完全不同），
> **不能**当作本次 lr 实测，后续审计必须只取 line 5102 之后（step ≥ 200,760）的追加段。

### A.3 V2Sampler：33 profiles、来自 fixed 目录、抽样以百科/new_zh 为主 ✓

```text
V2Sampler: 33 profiles @ /root/autodl-tmp/corpus-v2-full-v8ianneal-fixed
SAMPLER_SELFTEST new_zh:28.0%, new_zh_mnbvc:3.6%, new_subject:2.4%, ..., new_foreign_en:4.0%,
                  new_foreign_code:3.9%, new_encyclopedia:39.8%, ..., replay_en:5.6%, replay_code:7.9%,
                  replay_zh:1.0%, extra_zh_story:1.0%, new_edu_zh:1.8%, new_zh_tech:0.6%, 其余 0.0%
```

`/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed/manifest.json` 实测：**33 profiles**、
`total_sample_weight = 6,356,495,232`、Top 权重 `new_encyclopedia 2,542,598,093（40.0%）`、
`new_zh 1,760,749,180（27.7%）`、`replay_code 508,519,619`、`replay_en 349,607,238`——
与 `docs/data/anneal-corpus-fix-20261211.md` 的 B 方案权重表一致。
实际抽样行（本 run 前 10 行）也以 `new_encyclopedia` / `new_zh` / `new_zh_mnbvc` 为主 ✓。

### A.4 ① 的命令行/环境里**没有** RELWARM/WARM_STEP0 ✓

- `/proc/445977/environ` 全部含 WARM 的变量：`NO WARM* VAR`。
- `/proc/445899`（torchrun 父进程）环境只有 `V2_CORP / SAMPLER_FF / SAMPLER_SELFTEST / NCCL_* / PREFETCH_DEPTH`。
- 命令行无 `--warmup`（因此默认 2000，实际 `warm=1`）。

---

## B. ckpt 与备份

三件均 18,163,940,515 B；用 `/root/miniconda3/bin/python -c "torch.load(..., mmap=True)"` 读元数据（只读 pickle + 映射，不落盘）：

| 文件 | size (B) | mtime (CST) | step | tokens_seen | md5 | 加载 |
|---|---:|---|---:|---:|---|---|
| `latest.pt` | 18,163,940,515 | 12-11 04:35:34 | **200,750** | 39,469,056,000 | `680076116a125bb2b6a46d2cb0c09f26` | ✓ |
| `snap_latest.pt` | 18,163,940,515 | 12-08 18:52:07 | **200,750** | 39,469,056,000 | `680076116a125bb2b6a46d2cb0c09f26` | ✓ |
| `step223k_backup.pt` | 18,163,940,515 | 12-11 04:00:06 | **223,000** | 43,843,584,000 | `2dae953fa44f77c1e45f5a55589dd018` | ✓ |

- `tokens_seen = step × 196,608` 精确成立（200,750×196,608 = 39,469,056,000；223,000×196,608 = 43,843,584,000）。
- 三件 `keys = ['model','opt','arch','vocab','model_name','step','tokens_seen']`，`opt.state` 310 项，`arch.d=2304` → 结构完整，非半截文件。
- **`latest.pt` 与 `snap_latest.pt` md5 完全相同** → `latest.pt` 是从 `snap_latest.pt` 原样还原的（还原完 04:35:34），随后 04:36:39 起训。
- `latest.pt` 的 step 是 **200,750（不是 223,000）** ✓。首个存盘点在 201,000（`--save-every 250`），核验时还没到，
  所以 `latest.pt` 仍是启动前的 200,750；**"从 200,750 起递增"由 `log.jsonl` 每步 `tokens` 严格 +196,608 证明**
  （200,760→39,471,022,080 … 200,850→39,488,716,800）。

```text
$ nice -n 19 ionice -c3 md5sum latest.pt snap_latest.pt step223k_backup.pt
680076116a125bb2b6a46d2cb0c09f26  .../latest.pt
680076116a125bb2b6a46d2cb0c09f26  .../snap_latest.pt
2dae953fa44f77c1e45f5a55589dd018  .../step223k_backup.pt
```

---

## C. pilot 与 ③ 的启动条件是否"写死"

### C.1 `_launch_know_pilot.sh`：GPU 检查 ✓，但训练参数/RELWARM ✗

远程与本地同文件同 md5（`8b23f306891f9ef8899f2bc1dc43198c`），不存在"改了远端没同步"的情况。

**✓ 有 GPU 占用检查**（L32-36，`do_train`/`do_smoke` 开头调用，忙则 `exit 3`）：

```bash
gpu_busy() {
  local used
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ' | sort -n | tail -1)
  [ "$used" -gt 5000 ]
}
```

**✗ 训练参数不是 lead 给的那套**（L57-61）：

```bash
/root/miniconda3/bin/torchrun --nproc_per_node=2 --master_port="$PORT" \
  ops/train/_train_1b_v2_smoke.py --config config-1_5b.yaml \
  --micro 3 --seq 4096 --accum 8 --out "$OUT" \
  --tokens 300e6 --steps 1525 --stages 0.0,0.0 --mix '{}' \
  --lr 2e-5 --warmup 200 --save-every 305 --log-every 10
```

对照要求：`--tokens 43.6027392e9` → 实际 **`300e6`**；`--stages 0.0,0.99931` → 实际 **`0.0,0.0`**；`--lr 2e-5` ✓ 相同。

**✗ RELWARM 三件套根本不存在**：

```text
$ grep -rn "RELWARM\|WARM_STEP0\|WARM_FLOOR" /root/repo --include=*.py --include=*.sh
（零命中）
$ grep -rn "0.99931\|43.6027392" /root/repo /root/*.sh
（零命中）
```

报告 §4 自己写的是"**如果** run-restarter 的 RELWARM 补丁落地后提供了等价环境变量，pilot 会改用同一开关"——
也就是说补丁**没落地**，`RELWARM=1 WARM_STEP0=220251 WARM_FLOOR=0.25` 既不在脚本、也不在环境、训练器也不认。

> 两套方案的区别（重要）：
> - **脚本现状**：从 `ckpt_v7_full/latest.pt` 复制权重 → `_make_pilot_init.py` 把 step/tokens 归零、Adam 清空 →
>   独立跑 1,525 步（0.3B）→ 相当于"在同一基座上另起一段小 CPT"。
> - **lead 要求的 43.6027392e9 方案**：`43.6027392e9 /196,608 = 221,775 = 220,250 + 1,525`，
>   即**不归零、从 220,250 续训**，用 `stages 0.0,0.99931` 把 decay 压到最后 + `RELWARM` 把 lr 从 5e-6 抬回 2e-5。
> 两者都能叫 "pilot"，但**启动条件完全不同**，当前代码只实现了前者。

### C.2 `_make_pilot_init.py`：真的归零 + 清 Adam ✓

```python
# L45-58
ck = torch.load(base, map_location="cpu", weights_only=False, mmap=True)
model = ck["model"]; opt = ck["opt"]
if not a.keep_opt:
    opt = {"state": {}, "param_groups": opt["param_groups"]}   # 动量清空
    log(f"优化器状态重置为空（{len(ck['opt']['param_groups'])} 个 param_group 原样保留）")
init = {"model": model, "opt": opt, "arch": ..., "vocab": ...,
        "model_name": ..., "step": 0, "tokens_seen": 0}        # 归零
tmp = out.parent / (out.name + ".tmp"); torch.save(init, tmp); tmp.replace(out)  # 原子写
```

**但有一个真实风险（✗ 缺断言）**：脚本只检查 `$OUT/latest.pt` 是否存在，**不检查 base 的 step 是否 220,250**。
现在 `latest.pt` 是 **200,750 的中间态**，此刻跑 `init` 会静默造出"200,750 基座"的 init；
而且由于 `do_init` 是"已存在即跳过"，等 ① 跑完后也不会自动纠正 —— 这个错误 init 会被永久沿用。
建议加 `assert int(ck["step"]) == 220250`（或在 shell 里先 `torch.load` 校验）。

### C.3 探针与 pilot 语料 ✓

- `docs/bench/fact_probe_120.jsonl`：**120 行 / 120 个唯一 id**；`fact 60 + knowledge 60`；
  60 道 fact 题来自 **60 个不同实体、60 个不同答案**（20 alias / 15 原名 / 15 字 / 6 成立年 / 2 数值 / 2 首都），
  全部标 `shard = zhwiki_p0_0001.bin`；60 道 knowledge 题来自 `610-v3`（qid、题干均唯一）。
  每题 `answer` 非空且 `answer ∈ accept`，无空 `accept`、无重复题干。
- `docs/bench/fact_probe_control_20.jsonl`：**20 行 / 20 实体 / 20 答案**，`dim` 全为 `fact`，
  来源 shard = **`zhwiki_p0_0006.bin`(3) / `0007`(12) / `0008`(5)**。
  对照 002 上 `corpus-knowledge-cpt/pilotA/manifest.json`：wiki = **shard 0001–0004**（4 片）；
  `pilotB/manifest.json`：wiki = **仅 0001**。→ **对照题来源 shard 确实不在 pilotA/pilotB 切片里** ✓
  （这也与报告 §3.1"训练时 0 暴露"一致）。
- 002 上 `corpus-knowledge-cpt/{manifest.json, pilotA, pilotB}` **存在**（04:20 建）；三套 manifest 权重 50/20/15/15、
  pilotA/B 各 300M 预算 ✓；pilotA/B 里的 bin 全是指向 `corpus-v2-full-v8ianneal-code18d` 的软链，
  `stat -L` 可读（如 wiki 0001 = 99,615,982 B），**无断链**。
- pilot **确实没跑**：`/root/autodl-tmp/ckpt_know_pilotA|B` 不存在、`/root/_know_pilotA|B.log` 不存在 ✓
  （GPU 被 ① 占 74 GB，launcher 会 `exit 3`，符合预期）。

### C.4 "③ 从 220,250 基座起跑、不继承 pilot 权重"：半写死

- ✓ 报告 `docs/data/knowledge-cpt-pilot-20261211.md` L5-8、L28-30 明写：
  `① 从 200,750 → 220,250`、`② 300M pilot`、`③ 从 220,250 起跑 0.8B 知识 CPT（4,069 步，lr re-warmup 5e-6→2e-5）`；
  且 §4 起点表写"`ckpt_v7_full/latest.pt`（A' 第一段 step 220,250）"。
- ✗ **没有任何一处明写"③ 不继承 pilot 权重"**（全文 grep `不继承` / 权重相关均无）。
  只能从"③ 与 pilot 都从同一个 220,250 基座出发"**隐含**推出；一旦有人把 ③ 写成 `ckpt_know_pilotA/latest.pt` 续训，
  现有文档/脚本都拦不住。
- ✗ 也**没有 ③ 的启动器**：repo 里不存在含 `43.6B / 0.99931 / RELWARM` 的脚本，③ 的启动条件目前仍是口头 + 报告描述。

---

## D. 运行态补充（供 lead 决策）

1. **进度**：04:53:20 时 step **200,850**（本 run 第 100 步），`21,236 tok/s`、≈9.9 s/步、两卡各 74.0 GB。
   到 220,250 还需 **19,400 步 ≈ 53 小时**（预计 12-13 中午前后完成）。
   在它跑完前，pilot / ③ **都不该起**（会抢卡，脚本也会拒绝）。
2. **修复确实发生过**（两条被杀的启动记录，说明"参数不对"不是传说）：
   - `_v7a2_anneal60.log.wrongparams.2026-12-11_0434`：`预算 45.3B · 总 230,611 步`，起跑即"进入 decay 阶段（进度 87%）"，随后 SIGTERM。
   - `_v7a2_anneal60.log.unapproved.2026-12-11_0435`：起跑 30 秒即 SIGTERM。
   - 现在这次是 04:36:39 起的第三次，参数见 A.1。
3. **`log.jsonl` 非单调**（旧 run 223,050 → 本 run 200,760），且旧行 lr 会误导 grep（见 A.2 陷阱）。
4. **建议（只建议，未改）**：
   - ① 完成后**立刻**把 220,250 的 ckpt 复制成 `snap_step220250.pt`，再让 pilot/③ 读它，避免被后续存盘覆盖；
   - `_make_pilot_init.py` 加 `step == 220250` 硬断言；
   - 若确要走 lead 的"220,250 续训 + RELWARM"方案，需先在 trainer 实装 `RELWARM/WARM_STEP0/WARM_FLOOR`
     并把 `--tokens 43.6027392e9 --stages 0.0,0.99931` 写进 launcher —— 现在是**两样都没做**；
   - 若坚持"归零 init"方案，报告里应显式写"③ 不继承 pilot 权重"，并说明 pilot 与 ③ 的 lr 起点差异。

---

## 附：本次用到的原始命令（只读）

```bash
# 进程真身与起跑点
tr '\0' ' ' < /proc/445977/cmdline
tr '\0' '\n' < /proc/445977/environ | grep -Ei 'V2_|RELWARM|WARM_|SAMPLER'
ps -eo pid,ppid,etime,cmd | grep _train_1b_v2_smoke
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader

# 日志
cat /root/_v7a2_anneal60.log
tail -n 3 /root/autodl-tmp/ckpt_v7_full/log.jsonl
grep -nE '"step": (209238|219700|220250|223000)' /root/autodl-tmp/ckpt_v7_full/log.jsonl

# ckpt 元数据（只读，mmap）
/root/miniconda3/bin/python - <<'PY'
import torch
b=torch.load('/root/autodl-tmp/ckpt_v7_full/latest.pt', map_location='cpu', weights_only=False, mmap=True)
print(b['step'], b['tokens_seen'], list(b.keys()), len(b['opt']['state']))
PY

# 校验和（idle 优先级，避免抢 ① 的 IO）
nice -n 19 ionice -c3 md5sum /root/autodl-tmp/ckpt_v7_full/{latest,snap_latest,step223k_backup}.pt

# pilot 条件
grep -n "gpu_busy\|--tokens\|--stages\|--lr\|RELWARM" /root/repo/ops/train/_launch_know_pilot.sh
grep -rn "RELWARM\|WARM_STEP0\|WARM_FLOOR\|0.99931\|43.6027392" /root/repo /root/*.sh
md5sum /root/repo/ops/train/_launch_know_pilot.sh /root/repo/ops/train/_make_pilot_init.py /root/repo/ops/eval/_fact_probe.py
```

> 备注：`_v7a2_anneal60.log` 里没有任何参数行，A.1 的参数全部来自 `/proc` 与日志里的"预算/续训/总步数"行；
> 这是本次核验唯一需要"绕道"的地方，但结论是确定的（三个数与 43,302,912,000 精确互证）。
