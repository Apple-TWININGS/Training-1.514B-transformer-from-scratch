# SFT 轮次台账

| 时间 | 轮次 | 权重 | 本地备份 |
|---|---|---|---|
| 2026-10-21 09:07 | M500L_S2 | pretrain500/M500L_S2.pt | checkpoints/m500l/M500L_S2.pt ✓ |
| 2026-10-21 09:59 | M500L_S3 | pretrain500/M500L_S3.pt | checkpoints/m500l/M500L_S3.pt ✓ |
| 2026-10-21 10:53 | M500L_S4 | pretrain500/M500L_S4.pt | checkpoints/m500l/M500L_S4.pt ✓ |
| 2026-10-21 11:45 | M500L_S5 | pretrain500/M500L_S5.pt | checkpoints/m500l/M500L_S5.pt ✓ |
| 2026-10-21 12:39 | M500L_S6 | pretrain500/M500L_S6.pt | checkpoints/m500l/M500L_S6.pt ✓ |
| 2026-10-21 13:32 | M500L_S7 | pretrain500/M500L_S7.pt | checkpoints/m500l/M500L_S7.pt ✓ |
| 2026-10-21 14:27 | M500L_S8 | pretrain500/M500L_S8.pt | checkpoints/m500l/M500L_S8.pt ✓ |

> **2026-10-31 补记**：这张表停在 S8（2026-10-21 14:27），S9–S15 没补行（**待核**）。
> 已知 S16 的口径在 `checkpoints/m500l/M500L_S16.pt` 的 meta 里（`sft_samples: 1512`、`steps: 1000`、
> `lr: 3e-6`，见 `ops/train/_s16_gap_arms.py` 文件头）；2026-10-31 起的 5 臂 SFT（`M500L.best` 基座、
> 每臂 8,000 步）不是 S 系列，记在 `docs/夜间交接-20261031.md` 与 README 第六节。
