#!/bin/bash
# 在空闲机（26160）上跑三点 val，避免和训练抢显存
#
# 背景：002 的两张卡被训练占到 76/80 GB，本地 val 会 OOM（实测 torch.OutOfMemoryError）。
# 所以 val 改为：把 latest.pt 传到 26160（内部网络约 4.5 分钟），在那边用空闲 A800 跑。
# 用法：bash ops/eval/_val_remote.sh [远端主机] [端口]
set -u
DEST=${1:-root@connect.nma1.seetacloud.com}
PORT=${2:-26160}
SSHOPT="-o StrictHostKeyChecking=no -o ConnectTimeout=20"
CK=/root/autodl-tmp/ckpt_31b_v2/latest.pt
STAMP=$(date +%m%d_%H%M)

echo "[$(date '+%F %T')] 传 checkpoint（18G）→ $DEST"
scp $SSHOPT -P "$PORT" "$CK" "$DEST:/root/autodl-tmp/val_ckpt.pt" 2>&1 | tail -1

echo "[$(date '+%F %T')] 远端三点 val"
ssh $SSHOPT -p "$PORT" "$DEST" "cd /root/repo && for s in 0 7 13; do
  /root/miniconda3/bin/python -u ops/eval/val_loss.py --ckpt /root/autodl-tmp/val_ckpt.pt \
    --n-batches 200 --batch 4 --seq 1024 --seed \$s --tag remote_\$s 2>&1 | grep -E 'val loss|val_loss'
done" 2>&1 | tail -12

echo "[$(date '+%F %T')] 完成（把三个 seed 的中位数记进 docs/口径索引-20261115.md §5）"
