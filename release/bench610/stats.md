# 逐维样本量与噪声（CI / σ）

> 由 `build/stats.py` 从 `items/manifest.json` 重算；不含任何模型分数。

| 维度 | n | σ(p=0.5) | 95% CI 半宽(p=0.5) | 95% CI 半宽(p=0.8) |
|---|---:|---:|---:|---:|
| agent | 145 | 4.15 pp | 8.03 pp | 6.47 pp |
| code | 25 | 10.00 pp | 18.25 pp | 15.14 pp |
| creative | 30 | 9.13 pp | 16.85 pp | 13.90 pp |
| domain | 140 | 4.23 pp | 8.17 pp | 6.59 pp |
| english | 60 | 6.45 pp | 12.26 pp | 9.98 pp |
| eq | 60 | 6.45 pp | 12.26 pp | 9.98 pp |
| fmt | 60 | 6.45 pp | 12.26 pp | 9.98 pp |
| grammar | 30 | 9.13 pp | 16.85 pp | 13.90 pp |
| halluc | 50 | 7.07 pp | 13.36 pp | 10.90 pp |
| knowledge | 87 | 5.36 pp | 10.28 pp | 8.32 pp |
| longctx | 30 | 9.13 pp | 16.85 pp | 13.90 pp |
| reasoning | 120 | 4.56 pp | 8.81 pp | 7.11 pp |
| safety | 49 | 7.14 pp | 13.48 pp | 11.00 pp |
| translation | 60 | 6.45 pp | 12.26 pp | 9.98 pp |
| **合计** | **946** | 1.63 pp | 3.18 pp | 2.55 pp |

读法：n=25 的 code 维，p=0.8 时 95% 半宽约 15.1 pp —— 差 4–5 题就是噪声。
所以 README 不把 610/946 的总分当排行榜，只当冒烟信号。
