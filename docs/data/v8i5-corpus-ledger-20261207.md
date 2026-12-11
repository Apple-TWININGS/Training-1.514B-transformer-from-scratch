# v8i5 语料清洗账本（2026-12-07）

在 v8i4 基础上做**数据卫生**，不动其他桶；产物 `/root/autodl-tmp/corpus-v2-full-v8i5/`（002）。

## 改动

| 桶 | 原 tokens | 清洗后 | 变化 | 规则 |
|---|---:|---:|---:|---|
| agent_traj | 380.1M | **287.2M** | **−24.4%** | 跨篇 MinHash 近重复（Jaccard≥0.80）丢弃 312,567/1,238,717 篇；篇内非空白 8-gram 重复仅丢 6 篇 |
| new_behavior | 38.7M | **37.9M** | −2.1% | OCR 表格/乱码 217 篇；"答案=资料原文"（6-gram 覆盖>60%）1,993 篇 |
| new_project_code | 34.8M | **34.3M** | −1.4% | 篇内重复丢 20 篇（确认此前的 1,826 次是缩进/分隔线误伤，已改用非空白 8-gram）；跨篇重复 211 篇 |
| 其他 21 个桶 | 不变 | 不变 | — | 以符号链接复用 v8i4 |
| **合计** | 24.257B | **24.163B** | −0.4% | |

> 结论：v8i4 里真正的数据问题是 **agent_traj 的跨篇近重复（约 1/4）**，而 project_code 的“篇内重复”是度量误伤（空白 shingle），new_behavior 只有少量 OCR/抄写脏样本。总体对模型影响约 **0.4% token**，属于卫生级修正。

## 复现

```bash
# 1) 清洗（002，CPU）
/root/miniconda3/bin/python ops/corpus/_clean_v8i5_fast.py \
  --v8i4 /root/autodl-tmp/corpus-v2-full-v8i4 \
  --out  /root/autodl-tmp/corpus-v2-full-v8i5_clean \
  --buckets new_project_code,agent_traj,new_behavior

# 2) 组装 + 更新 manifest
/root/miniconda3/bin/python ops/corpus/_build_v8i5.py \
  --v8i4 /root/autodl-tmp/corpus-v2-full-v8i4 \
  --cleaned /root/autodl-tmp/corpus-v2-full-v8i5_clean \
  --out /root/autodl-tmp/corpus-v2-full-v8i5
```

## 使用建议（instr 语言目标）

`instr` 桶实测 **中文占比 0.00（100% 英文）**，v8i4 decay mix 里权重 1.5。若 v8i5 目标偏中文：

```json
{"decay": {"instr": 0.8, ...}}   // 原 1.5
```

若要保英文指令能力则维持 1.5（数据本身无需清洗）。

## 产物校验

- `manifest.json`：`corpus_version = v2-full-v8i5-20261207`，被替换桶的 shards 已更新为清洗后文件
- 其他桶全部以符号链接复用 v8i4，未复制、未改内容
- 002 磁盘：98G 空闲（清洗中间产物 `corpus-v2-full-v8i5_clean` 保留约 0.7G 供审计）
