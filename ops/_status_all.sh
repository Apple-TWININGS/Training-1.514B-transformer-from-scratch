#!/bin/bash
set -u
T=/root/autodl-tmp
echo "===== 两条腿 ====="
for t in M500 M500L; do
  echo "  $t: $(tail -1 $T/pretrain500/$t.jsonl 2>/dev/null | cut -c1-150)"
  echo "     val: $(grep '"val_mean"' $T/pretrain500/$t.jsonl 2>/dev/null | sed -E 's/.*"step": ([0-9]+).*"val_mean": ([0-9.]+).*/\1→\2/' | tail -3 | tr '\n' ' ')"
done
pgrep -fc '^/[^ ]*/bin/python -u -m research\.pretrain500' | sed 's/^/  训练进程：/'
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | sed 's/^/  /'
df -h $T | tail -1 | sed 's/^/  /'