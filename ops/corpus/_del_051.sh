#!/bin/bash
# 删 051 上这 5 项（用户 m02957 明确授权）。
# 已核对：n336 的 7 个权重（S2/S3/S4/S6/S8/S10/S）在笔记本 E:\模型权重备份\checkpoints-moved\n336 与 D:\...\checkpoints\n336 都有；
#         _lesson 的 L6/L7/L8 在 E:\模型权重备份\_sft250m\lesson 有；只有 _lesson/smoke.pt 笔记本没有（一次性 smoke 产物）；
#         models = qwen2.5-vl-7b（HF 可重下）；hw5 = YOLO 作业目录；_oldresults.tar = 旧结果归档。
set -u
T=/root/autodl-tmp
echo '=== 删前 ==='
df -h $T | tail -1
for d in models n336 hw5 _lesson _oldresults.tar; do
  if [ -e "$T/$d" ]; then
    echo "  删 $T/$d ($(du -sh $T/$d 2>/dev/null | cut -f1))"
    rm -rf "$T/$d"
  fi
done
echo '=== 删后 ==='
df -h $T | tail -1
du -sh $T/* 2>/dev/null | sort -hr | head -20
echo "总: $(du -sh $T 2>/dev/null | cut -f1) · 文件数 $(find $T -type f 2>/dev/null | wc -l)"
