# 原始训练日志（同步自 002）

同步时间：2026-12-14 06:08:02

| 文件 | 大小 | 内容 |
|---|---:|---|
| `codetool_208k_ongoing.log` | 31.3 KB | codetool 续训原始 stdout（从 208k 起，当前仍在写；文件名 ongoing = 未到终点，到 233,078 后会改名为 codetool_208k-233078.log） |
| `fixed6_223k-226k.log` | 31.1 KB | fixed6（223k 线）原始 stdout（已停） |
| `fixed3_200k-222k.log` | 274.3 KB | fixed3（fixed2 语料）原始 stdout |
| `codetool_monitor.log` | 1.4 KB | 每 30 分钟监控行 |
| `codetool_alert.log` | 0.0 KB | 告警（空=无告警） |
| `ckpt_log.jsonl` | 389.3 KB | 训练器结构化日志（step/loss/tokens/lr/bucket/gnorm） |

说明：这些是训练器原始输出，未做清洗；结构化分析请用 `E:\checkpoint\oss-metrics.db`（`ops/metrics/ingest_logs.py` 同步）。
