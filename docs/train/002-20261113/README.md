# 002 训练日志与指标快照（2026-11-13 03:45）

> 从 002 拉回来的原始观测数据，仓库内留档，方便离线复算。
> 拉取时间：2026-11-13 03:52；训练当时 step ≈ **504,950**。

## 文件

| 文件 | 内容 | 大小 |
|---|---|---:|
| `log.jsonl` | 逐 50 步训练日志（step/loss/tokens/lr/gnorm/bucket/profile），step 50 → 504,950 | 1.2 MB |
| `health.log` | 每小时一行看门狗摘要（step/loss/disk/alerts/GPU） | 11 KB |
| `val_trend.csv` | 历次验证 loss（含口径、token 数、tag） | 0.6 KB |
| `train_lr15e5.log` | 降 lr 那次重启的完整启动+步进日志 | 46 KB |
| `val_per_bucket.log` | 分桶 val loss（348k vs 484k，CPU 口径） | 1.6 KB |
| `val_at_522k.txt` | watcher 到 522k 时的自动复测输出（拉取时尚未到点） | 0.1 KB |
| `quality_report.md` | 全桶质检报告（清洗前） | 2.1 KB |
| `sft_dup_audit.md` | SFT 跨文件重复审计 | 3.4 KB |

## 关键读数

### 验证 loss（819,200 token 口径，seed 0）

| step | val_loss | ppl | 说明 |
|---:|---:|---:|---|
| 200,000 | 3.4970 | 33.02 | |
| 348,500 | **3.3338** | 28.05 | 旧最佳（换 mix 前） |
| 483,500 | **3.6115** | 37.02 | 劣化点（+8.3%） |
| 497,000 | **3.3830** | 29.46 | 降 lr 后 11k 步（−6.3%） |

> ⚠️ `409000 · 3.5865` 那一行只有 **32,768 token**（早期便宜评测），**不能**与 819k 口径直接比较。

### 分桶 val loss（348k → 484k，CPU/seq256 口径）

```
books_zh  3.980 → 4.572 (+0.59)    code      3.929 → 5.221 (+1.29)
dialog    3.269 → 3.554 (+0.29)    en_other  4.261 → 5.345 (+1.08)
ind       4.067 → 4.301 (+0.23)    math      4.434 → 5.593 (+1.16)
novel     4.139 → 5.183 (+1.04)    stem_text 4.513 → 5.853 (+1.34)
wiki      3.602 → 4.039 (+0.44)    zh_misc   3.217 → 3.458 (+0.24)
zh_pro    4.910 → 5.752 (+0.84)    zh_web    3.962 → 4.385 (+0.42)
→ 12/12 全部上涨，判定为「真退化」而非验证集错配
```

### 吞吐

```
2026-11-12 19:39 → 2026-11-13 03:39：连续 8 小时 2,950 步/小时
2,950 × 24,576 / 3600 = 20,139 tok/s（与生成 worker 并行时也未下降）
```

## 复算方法

```bash
# 验证 loss（GPU）
python ops/eval/val_loss.py --ckpt <ckpt> --n-batches 200 --batch 4 --seq 1024 --seed 0

# 分桶验证 loss（GPU 被占时用 CPU 版）
python ops/eval/_val_per_bucket_cpu.py

# 趋势
python ops/diag/_loss_trend.py docs/train/002-20261113/log.jsonl
```
