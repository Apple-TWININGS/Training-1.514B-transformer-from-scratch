#!/bin/bash
# 全量处理三个新源（多进程）
set -u
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
OUT=/root/autodl-tmp/new4_bins
mkdir -p "$OUT/cfe" "$OUT/mnbvc" "$OUT/zhwiki"

echo "=========================================="
echo " ① chinese-fineweb-edu（19 文件 → 8 进程）"
echo "=========================================="
for a in $(seq 0 7); do
  setsid nohup $PY -u ops/corpus/_pipeline_new4.py \
    --src cfe --out "$OUT/cfe" --proc "$a/8" \
    > /root/_p_cfe_$a.log 2>&1 < /dev/null &
  sleep 1
done
echo "  已启动 8 个进程"

echo
echo "=========================================="
echo " ② MNBVC qa + 年报（47 文件 → 6 进程）"
echo "=========================================="
for a in $(seq 0 5); do
  setsid nohup $PY -u ops/corpus/_pipeline_new4.py \
    --src mnbvc --out "$OUT/mnbvc" --proc "$a/6" \
    > /root/_p_mnbvc_$a.log 2>&1 < /dev/null &
  sleep 1
done
echo "  已启动 6 个进程"

echo
echo "=========================================="
echo " ③ zh.wikipedia（单大文件 → 1 进程）"
echo "=========================================="
setsid nohup $PY -u ops/corpus/_pipeline_new4.py \
  --src zhwiki --out "$OUT/zhwiki" \
  > /root/_p_wiki.log 2>&1 < /dev/null &
echo "  已启动"

echo
sleep 120
echo "=========================================="
echo " 2 分钟后的进度"
echo "=========================================="
echo "--- cfe（8 进程汇总）---"
grep -h '已完成\|收下' /root/_p_cfe_*.log 2>/dev/null | tail -3
for f in /root/_p_cfe_*.log; do
  [ -f "$f" ] && echo "  $(basename $f): $(grep -c '' $f) 行"
done
echo "--- 产出 ---"
du -sh "$OUT"/* 2>/dev/null
echo "--- 进程 ---"
ps -eo args | grep -c '[p]ipeline_new4'
echo "--- 内存 ---"
free -g | sed -n 2p
