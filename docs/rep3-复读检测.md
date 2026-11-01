# rep-3 复读检测（已挂到训练/评测上）

> 起因：另一个 Agent 用实测确认「**复读在预训练权重里就有**」，并提出把 rep-3 做成脚本、
> 每 N 步跑一次、超阈值报警。这一份就是那个东西。

## 一、三个判据（任一越线即报警）

| 指标 | 含义 | 阈值 |
|---|---|---:|
| `rep3_ratio` | 1 − 不同 3-gram / 总 3-gram（整体重复度） | **0.35** |
| `max_rep3` | 同一个 3-gram 的最大出现次数（卡死强度） | **5** |
| `longest_loop` | 连续重复的最长 3-gram 串（`尸尸尸尸` 这类） | **4** |

## 二、怎么用

```bash
# ① 单次检测（退出码 2 = 触发报警，可直接被 CI / 守护脚本接）
python ops/rep3_check.py --ckpt /root/autodl-tmp/pretrain500/M500L.latest.pt --n 64

# ② 批量体检一组权重，结果追加到 jsonl
python ops/rep3_check.py --ckpt A.pt --ckpt B.pt --json-out /root/.../rep3.jsonl

# ③ 挂到训练上（零侵入：权重文件一变就测，等价于"每 N 步测一次"）
nohup python -u ops/rep3_watch.py \
    --dir /root/autodl-tmp/pretrain500 --pattern 'M500*.pt' \
    --out /root/autodl-tmp/_lesson9/rep3.jsonl \
    --alert /root/autodl-tmp/_lesson9/rep3.alert.json \
    --interval 600 > /root/autodl-tmp/_lesson9/rep3_watch.log 2>&1 &
```

报警会被 **`ops/watch_alerts.py`** 一起读走（它的 ④ 段读 `rep3*.alert.json`），
所以用户只需要看一个告警日志。

## 三、首次实测（2026-10-22）

| 权重 | 闲聊 | **长写** | 说明 | 算术 | 判定 |
|---|---|---|---|---|---|
| `M500L.latest`（**纯预训练**） | 0.00 | **0.95 / max=21** | 0.04 | 0.00 | **ALERT** |
| `M500L_S11`（SFT） | 0.05 | 0.07 | 0.00 | 0.00 | ok |
| `M500L_S17`（S17 新轮） | 0.00 | 0.11 | 0.16 | 0.03 | ok |

**结论**：预训练底座在"写 150 字日记"上 `rep3_ratio=0.95`、同一个 3-gram 出现 **21 次**
（`写日记，写日记，写日记…`），而 SFT 之后归零 —— 与另一个 Agent 的判断一致：
**复读来自预训练，SFT 只是用短答把症状盖住。**

## 四、还没解决的问题（不要误读）

S17（按老线配方、算术占 38%）**并没有让算术变对**：

```
问：一个书架 3 层每层 12 本，借出 15 本，又买 8 本，现在多少本？
M500L_S11：- 借出15本后，书架有：3 × 12 = 24 本书。        ← 老错法
M500L_S17：有 8 本。原来有 (3,12)。设原来有 x 本，那么 x-1 本-2 本=8，所以 x=8。  ← 换了个错法
```

⇒ 这件事**不是 SFT 能修的**，需要在预训练层面改配比（zh ≥0.35、code ≤0.15、dialogue ≥0.10）
并重新训练；rep-3 检测就是用来在训练中**尽早发现**同类退化的。
