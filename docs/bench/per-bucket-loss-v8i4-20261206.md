# v8i4 分桶 loss 记录（2026-12-06）

> 对象：002 上 `corpus-v2-full-v8i4` 续训，日志 `/root/_v7_full16.log`
> 窗口：2026-12-05 18:11 → 2026-12-06 05:33（step 172,510 → 176,910）
> 规模：441 条记录（每 10 步一条），约 0.87B token，已看 34.78B / 45.83B
> 训练状态：2×A800，21.2k tok/s，68 GB/卡，gnorm 正常，无 nan/inf

## 一、方法

训练日志每步只打印一个 `last_prof`（该步最后一个 micro-batch 所属桶），不是逐桶验证集。
本表按 `last_prof` 分组统计该桶被抽到时的 batch loss：

- `n`：窗口内该桶命中次数，`n/441` 约等于采样占比；
- `mean / median`：均值 / 中位数；
- `p90`：第 90 百分位，代表偏难样本；
- `min / max`：窗口内极值（单条 batch，噪声大）；
- `last`：窗口最后一条，不代表该桶稳定水平。

小样本桶（n < 10）只看趋势，不据此下结论。

## 二、分桶总表（按 median 升序）

| 桶 | n | 占比 | mean | median | p90 | min | max | last |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| agent_traj | 3 | 0.7% | 2.070 | 2.080 | 2.080 | 1.947 | 2.182 | 2.080 |
| new_project_code | 2 | 0.5% | 2.318 | 2.318 | 2.062 | 2.062 | 2.575 | 2.062 |
| table_rag | 4 | 0.9% | 2.355 | 2.322 | 2.547 | 2.004 | 2.772 | 2.004 |
| new_foreign_math | 17 | 3.9% | 2.331 | 2.325 | 2.785 | 1.737 | 2.964 | 2.785 |
| instr（英文指令） | 6 | 1.4% | 2.335 | 2.350 | 2.370 | 1.911 | 2.758 | 2.340 |
| new_foreign_code | 24 | 5.4% | 2.392 | 2.406 | 2.840 | 1.560 | 3.059 | 2.519 |
| new_encyclopedia | 15 | 3.4% | 2.474 | 2.503 | 2.833 | 1.805 | 3.107 | 3.107 |
| replay_en | 35 | 7.9% | 2.537 | 2.517 | 2.994 | 1.865 | 3.413 | 2.845 |
| replay_math | 17 | 3.9% | 2.579 | 2.526 | 2.888 | 2.081 | 3.090 | 2.929 |
| new_subject | 4 | 0.9% | 2.438 | 2.539 | 2.594 | 2.060 | 2.614 | 2.594 |
| replay_code | 28 | 6.3% | 2.479 | 2.548 | 2.913 | 1.788 | 3.177 | 3.177 |
| new_foreign_en | 25 | 5.7% | 2.653 | 2.598 | 2.943 | 2.175 | 3.404 | 2.985 |
| **new_zh** | **207** | **46.9%** | **2.579** | **2.624** | **3.057** | **1.453** | **3.397** | **2.597** |
| new_zh_mnbvc | 47 | 10.7% | 2.698 | 2.699 | 3.112 | 1.658 | 3.325 | 2.905 |
| replay_zh | 5 | 1.1% | 2.689 | 2.833 | 2.922 | 2.012 | 3.243 | 2.012 |
| extra_zh_story | 1 | 0.2% | 3.024 | 3.024 | 3.024 | 3.024 | 3.024 | 3.024 |
| new_behavior | 1 | 0.2% | 3.116 | 3.116 | 3.116 | 3.116 | 3.116 | 3.116 |
| **全部** | **441** | **100%** | **2.555** | **2.573** | — | 1.453 | 3.413 | 2.597 |

未出现的桶：`new_k12`（13.5M，预期 <1 条）、`new_instr_zh`（0.16M）、`new_letter`（0.48M）、`new_user_dialogue`（0.17M）——占比太小，441 步抽不到是正常的，不代表没进训练。

## 三、主桶观察

1. **new_zh（46.9%）**：median 2.624，mean 2.579；仍是最大桶，曲线平稳，没有发散。相对 v8i3/v8h 早期 2.3–2.4 的读数偏高，符合“换成清洗后的中文、去掉低质短文后熵更高”的预期。
2. **new_zh_mnbvc（10.7%）**：median 2.699，是所有主桶里最高的。MNBVC 的 blog/forum/crawler 文本更口语、更杂，loss 高正常；但它已占中文配比近 1/4，后续若继续偏高，可再洗一轮 forum/crawler。
3. **代码**：new_foreign_code 2.392 / replay_code 2.479（median），低于自然语言，说明代码语法结构好学；replay_code 的 p90 2.91、max 3.18，来自少数难文件，不是 license 头问题（v8i4 已清过）。
4. **数学**：new_foreign_math 2.331 / replay_math 2.579；replay_math 已换成纯数学（不再混 C++），这个读数合理，比带 C++ 噪声时的表面低 loss 更可信。
5. **英文**：replay_en 2.537 / new_foreign_en 2.653；new_foreign_en（FineWeb-Edu）偏难，符合教育网页的长句分布。
6. **知识/教材**：new_subject 2.539（n=4）、new_project_code 2.318（n=2）、agent_traj 2.070（n=3）、table_rag 2.322（n=4）——样本少，仅记录，不下结论。
7. **长尾**：new_behavior 3.12、extra_zh_story 3.02 各只有 1 条，纯噪声。

## 四、时间趋势（早期 150 条 vs 最近 150 条）

| 指标 | 早期（~18:11–22:00） | 最近（~01:40–05:33） | 变化 |
|---|---:|---:|---:|
| 全部 mean | 2.465 | 2.601 | +0.136 |
| new_zh | 2.510（n=73） | 2.597（n=73） | +0.087 |
| new_zh_mnbvc | 2.614（n=12） | 2.677（n=19） | +0.063 |
| replay_en | 2.307（n=10） | 2.627（n=14） | +0.320 |
| replay_code | 2.290（n=7） | 2.670（n=9） | +0.380 |
| new_foreign_en | 2.654（n=9） | 2.712（n=10） | +0.058 |

读法：

- 上升是**全桶性的缓慢漂移**，不是某个桶炸了；每个 batch 都是独立采样，单桶 n 很小，+0.3 这种量级也可能是抽样噪声。
- 不是发散：无 nan，gnorm 除一次单点外都 < 2，loss 没有台阶式跳变。
- 合理解释：v8i4 起 replay_code/replay_math 换成清洗后的数据、中文换成清洗后的 ladder/MNBVC，整体熵变高；另外部分桶 epoch 已 >1，重复数据反而应该让 loss 降，所以“数据变难”比“过拟合”更可能。
- 继续观察 6–12h；若全部 mean 再单调上升 >0.2 且 new_zh 同步上升，再考虑降 LR 或回查数据，而不是现在动手。

## 五、gnorm 单点异常

- step 176,600：`loss 2.2776 · new_zh · gnorm 46.95`
- 前后步：176,590 gnorm 0.36、176,610 gnorm 0.44；loss 未见跳变。
- 判断：单个 batch 的极端样本（或数值抖动），梯度裁剪已生效，未污染后续。窗口内其余 gnorm 全部 < 1.8。
- 处理：记录、继续跑；若同一桶再出现 >10 的 gnorm，再定位该 batch 的文档。

## 六、结论

- v8i4 目前**健康**：主桶 loss 2.3–2.7，比例与采样配置一致（new_zh 46.9%、MNBVC 10.7%、代码 11.7%、英文 13.6%）。
- 没有发现错桶、EOS 缺失导致的异常高 loss，也没有发散迹象。
- 目前 step 176,910 / 233,078（75.9%），距退火点 step 209,770 还有约 32,860 步（~3.2B token，约 42h）。
- 后续在 step 180k / 190k / 200k 各再记一次同口径表，观察趋势是否延续。

## 附：复现

远端解析（只读）：

```bash
ssh -p 20639 -i D:\from-laptop\.ssh\a800 root@connect.nma1.seetacloud.com
python3 - <<'PY'
import re, statistics, collections
pat = re.compile(r"step\s+(\d+)\s+·\s+loss\s+([0-9.]+)\s+·\s+([\d,]+) tok/s.*?·\s+([a-z0-9_]+)/[a-z0-9_]+\s+·\s+gnorm\s+([0-9.]+)")
rows = []
for line in open('/root/_v7_full16.log', errors='ignore'):
    m = pat.search(line)
    if m:
        rows.append((int(m.group(1)), float(m.group(2)), m.group(4), float(m.group(5))))
by = collections.defaultdict(list)
for _, loss, prof, _ in rows:
    by[prof].append(loss)
for prof, v in sorted(by.items(), key=lambda kv: statistics.median(kv[1])):
    print(prof, len(v), round(statistics.mean(v), 3), round(statistics.median(v), 3))
PY
```

相关文档：`docs/data/v8i3-corpus-ledger-20261205.md`、`docs/data/v8h-corpus-ledger-20261205.md`、`docs/bench/per-bucket-loss-v8i4-20261206.md`（本文）。
