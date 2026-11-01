# 文档清理（2026-11-01）

用户：「仓库那些对齐费劲又不是必要的文档你可以清理」。
原则：**移到 archive 而不是删除**（git 里仍可追溯），归档目录不进索引。

## 移走的文件

- docs/文档一致性报告.md → docs/_archive_20261101/文档一致性报告.md（5,529 B）
- docs/文档一致性-体检.md → docs/_archive_20261101/文档一致性-体检.md（4,629 B）
- docs/sessions/STATUS-NOW.md → docs/_archive_20261101/STATUS-NOW.md（7,978 B）
- docs/bench/排行榜.md → docs/_archive_20261101/排行榜.md（15,512 B）
- docs/gpu-training/500m-预注册判据.md → docs/_archive_20261101/500m-预注册判据.md（4,730 B）
- docs/gpu-training/500m-巡检.md → docs/_archive_20261101/500m-巡检.md（1,411 B）
- docs/进度-20261030-午休.md → docs/_archive_20261101/进度-20261030-午休.md（6,194 B）
- docs/夜间交接-20261031.md → docs/_archive_20261101/夜间交接-20261031.md（4,846 B）

## 为什么移走

- 文档一致性报告.md / 文档一致性-体检.md：事实源换了两代，命中列表已无意义，作用由 docs/_docs-align-20261101.md 取代；
- sessions/STATUS-NOW.md：90% 正文还是 corpus-v18 / d1536L32，只加横幅是止血，不如归档；
- ench/排行榜.md：榜单里没有 arm6/arm10b/arm11，新数据补不了（缺四维逐题），旧榜只能作历史；
- 500m-预注册判据.md / 500m-巡检.md：判据没有「实际结果 vs 判据」结案页；
- 进度-20261030-午休.md / 夜间交接-20261031.md：一次性状态快照，时效已过。

## 保留的

- docs/eval/臂对照-20261031.md（当前主表）、docs/v21-配额与掩码-30B.md（配额）、
  docs/gpu-training/1B-预训练.md（1B 方案）、docs/_docs-align-20261101.md（本次对齐报告）、
  docs/bench/bench300v3-设计与回炉.md（新卷设计）。