#!/bin/bash
set -u
T=/root/autodl-tmp
#: ⚠️ 必须锚定：`pgrep -f '[_]supplement_wave.sh'` 会匹配到**它自己的 bash -c 包装**
#:    （包装的命令行文本里就含这个字符串），于是"已有 wave 在跑"永远成立。
N=$(pgrep -fc '^bash /root/autodl-tmp/_supplement_wave\.sh' || true)
echo "===== 现有真 wave 驱动实例：${N:-0} ====="
if [ "${N:-0}" -gt 0 ]; then
  pgrep -af '^bash /root/autodl-tmp/_supplement_wave\.sh'
  echo "  ⇒ 已经在跑，不重复起"; exit 0
fi
cd $T || exit 1
HF_HUB_DISABLE_XET=1 setsid nohup bash $T/_supplement_wave.sh $T/_wave_jobs_5.txt \
  > $T/_supplement5.log 2>&1 < /dev/null &
sleep 30
echo "  起完，实例数：$(pgrep -fc '^bash /root/autodl-tmp/_supplement_wave\.sh' || echo 0)"
echo "--- 日志头 22 行 ---"
head -22 $T/_supplement5.log 2>/dev/null | sed 's/^/    /'
echo
echo "===== 训练 / 队列 / 盘 ====="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | sed 's/^/    /'
echo "  队列实例：$(pgrep -fc '^bash /root/autodl-tmp/_queue_a1c_v2.sh$' || echo 0)"
tail -1 $T/ab336/ab-old.jsonl | cut -c1-120
df -h $T | tail -1