# 语料版本盘点（P2，实测重写）

盘点时间：2026-11-02 04:40 · 机器 002 · 根目录 `/root/autodl-tmp`
数据源：`ops/corpus/_corpus_versions_audit.py` 输出 `docs/_corpus_versions.json`（逐 inode 统计，可复算）

## 为什么重写

worker 的初版写「22 个目录合计 **422 GB**、可释放 **235 GB**」，与磁盘实测不符：
`du -sb` 合计 **165.3 GB**，逐文件字节累加 **335.6 GB** —— 差的 170 GB 全是**硬链接**
（`corpus-v21` 是 `corpus-v20` 的硬链视图，`corpus-current` 与 `corpus-v20` 是同一批 inode）。
按目录大小相加来估「删了省多少」会高估，因为删掉一个硬链视图 **一字节都不会释放**。

## 实测清单

| 版本 | 逻辑字节 | **独有字节**（真占盘） | 文件 | 最后修改 | 处置 |
|---|---:|---:|---:|---|---|
| corpus-v20 | 66.05 GB | 20.09 GB（du） | 129 | 10-28 15:52 | **保留**（训练源） |
| corpus-current | 66.05 GB | **0** | 129 | 10-28 15:52 | 删（与 v20 同 inode） |
| corpus-v19 | 45.97 GB | **0** | 93 | 10-28 08:35 | 删（全硬链到 v20） |
| corpus-v18 | 43.30 GB | **0** | 87 | 10-27 11:02 | 删（全硬链到 v20） |
| corpus722 | 32.36 GB | 32.36 GB | 1,500 | 10-28 08:11 | **保留**（OCR 原始 PDF） |
| corpus-65k | 28.33 GB | 28.33 GB | 106 | 10-22 01:52 | 可删（被 v20 取代） |
| corpus-v14 | 20.72 GB | 20.72 GB | 68 | 10-26 13:54 | 可删 |
| corpus-clean | 18.62 GB | 18.62 GB | 36 | 10-24 20:26 | 可删（v2 取代） |
| corpus-v21 | 4.64 GB | **0** | 302 | 11-02 00:20 | **保留**（增量视图） |
| corpus-md | 3.54 GB | 3.54 GB | 19 | 10-01 23:48 | 可删 |
| corpus-v11 | 2.61 GB | 2.61 GB | 62 | 10-25 07:50 | 可删 |
| corpus-v8 | 1.75 GB | 1.75 GB | 55 | 10-25 00:38 | 可删 |
| corpus-v12 | 0.89 GB | 0.89 GB | 57 | 10-25 07:26 | 可删 |
| corpus-clean-v2 | 0.74 GB | **0** | 11 | 11-02 04:19 | **保留**（P1 页级清洗产物） |
| corpus-v13 | ~0 | 0 | 64 | 10-25 08:16 | 删（空壳） |
| corpus-full | ~0 | 0 | 166 | 10-22 23:11 | 删（空壳） |
| corpus-v3 / v4 / v5 / v2 | ~0 | 0 | 42–61 | 10-23/24 | 删（空壳） |
| corpus-smoke | ~0 | 0 | 29 | 10-22 20:15 | 删（空壳） |
| corpus-empty | ~0 | 0 | 1 | 10-28 07:34 | 删（空） |

## 结论

- **真能释放：76.5 GB**（65k 28.33 + v14 20.72 + clean 18.62 + md 3.54 + v11 2.61 + v8 1.75 + v12 0.89）
- **删了释放 0 字节但能收敛目录数：11 个**（current / v19 / v18 / v13 / full / v3 / v4 / v5 / v2 / smoke / empty）
- 现盘：286 GB 总 / 已用 200 GB / 剩 **87 GB** —— 不紧张，**暂不删**

## 暂不删的理由

1. 剩余 87 GB，删 76 GB 没有紧迫收益；
2. `corpus-65k` 是不是 v20 的严格超集，还没逐 profile 核过 —— 万一 v20 有缺失，它是唯一回退；
3. 删是不可逆的，而现在没有任何东西卡在磁盘上。

要做的话按这个顺序（先零收益的那批，风险最低）：

```bash
cd /root/autodl-tmp
rm -rf corpus-current corpus-v13 corpus-full corpus-v3 corpus-v4 corpus-v5 corpus-v2 corpus-smoke corpus-empty   # 释放 0，仅收敛
# 第二批（释放 76.5 GB）等你看完再动：
# rm -rf corpus-65k corpus-v14 corpus-clean corpus-md corpus-v11 corpus-v8 corpus-v12
```

## 与 worker 初版的差异

| 项 | worker 初版 | 实测 |
|---|---|---|
| 合计 | 422 GB | 165.3 GB（du）/ 335.6 GB（逻辑） |
| 可释放 | 235 GB | **76.5 GB** |
| corpus-v20 | 61.5 GB | 66.05 GB 逻辑 / 20.09 GB 占盘 |
| corpus-current | 61.5 GB「疑似软链」 | 66.05 GB，**与 v20 同 inode**（硬链） |
| corpus-v19 | 42.8 GB | 45.97 GB 逻辑 / **0 GB 占盘** |
| corpus-v18 | 40.3 GB | 43.30 GB 逻辑 / **0 GB 占盘** |
| corpus-v13 | 13.9 GB | **空壳** |
| corpus-v3/v5/v4/v2 | 各 14.8 GB | **空壳** |
| corpus-full | 19.2 GB | **空壳** |
