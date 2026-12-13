# 六小时全方位审计清单（2026-12-14 起）

每次由子智能体**只读**执行，报告写入 `.cache/audit/6h_YYYYMMDD_HHMM.md`，并在回复里给 5 条结论。
连接：`ssh -p 20639 -i D:/from-laptop/.ssh/a800 root@connect.nma1.seetacloud.com`，远程 python `/root/miniconda3/bin/python`。

## A. 训练健康（必查）
1. 日志最新 5 个 `step` 行：step 单调 +10、loss、gnorm、tok/s；是否有 NaN/inf/0。
2. 最近 500 步 loss 总均值与分桶均值；与 6 小时前对比是否上升 >0.05。
3. gnorm：均值 / p90 / max / >1（clip 阈值）次数。
4. 速度：tok/s 是否 ≥21,000；单步秒数是否 ~9.06s；有无卡顿。
5. `latest.pt`：mtime 是否在 250 步周期内；`torch.load(mmap)` 读 step 是否等于日志最后 step（±250）。
6. 续训账：`step × 196,608 == tokens_seen`（允许 +147,456 的 accum 余数）。

## B. 桶调度（必查）
7. 最近 1,000 个 `step` 行的桶出现次数 vs manifest 权重；χ² 检验；列出 0 次但期望 ≥3 的桶。
8. 14 桶权重和是否 = 6,356,495,232；`new_wiki_k12` 是否按 3% 出现、new_zh 27.3%。

## C. 语料完整性（抽样）
9. manifest 每个 shard 是否存在、size == 2×tokens；断链/缺失清单。
10. 每桶抽 1 个 shard：EOS 密度、最长无 EOS 段（应 ≤4096 for k12，其他桶记录）、尾部是否 EOS、连续 EOS。
11. 跨桶去重：k12 vs new_zh/encyclopedia/cn_edu/mnbvc 的 4-gram Jaccard。
12. val 泄漏：全库搜名字含 val 的 shard；manifest 是否引用。

## D. 质量指标（每 6 小时至少两项）
13. **PPL**：用固定 held-out 序列（`/root/heldout_seq.npz`，wiki/zh/en/code 各 8×1024）算当前 latest.pt 的 PPL，与 6 小时前对比；上升 >5% 报警。
14. **复读率**：生成 20 题（固定题单 `/root/open20.jsonl`），统计 4-gram 重复率、中位长度、Q&A 回显；与上次对比。
15. **val loss**：用 `/root/autodl-tmp/val/v21b/val.bin` 前 2,000 万 token 算交叉熵（只读，勿写入），记录数值。

## E. 运维（必查）
16. 进程：`pgrep -fc _train_1b_v2_smoke` 应 ≥3；`_ct_monitor2`、`_guard_night` 是否活着。
17. 磁盘：`/root/autodl-tmp` >60G、`/` >5G。
18. 告警：`_ct_ALERT` 最近 6 小时是否有新行。
19. 冷备：049 上 `ct_latest.pt` 的 mtime 是否在 12 小时内。

## F. 结论模板
```
[6h 审计 YYYY-MM-DD HH:MM]
1. 训练：step X / 233,078，loss 均值 a，gnorm b，tok/s c —— 正常/异常
2. 桶：χ² p=… ，k12 3% 实测 …% —— 正常/异常
3. 语料：shard 完整 …，EOS 最长段 …，val 泄漏 有/无
4. 指标：PPL 变化 ±x%，复读率 y%，val loss z
5. 需处理：…（无则写"无"）
```
