#!/bin/bash
# 训练进度 + 链条状态（每小时看一次就够）
set -u
T=/root/autodl-tmp
cd "$T" || exit 1
date '+%m-%d %H:%M:%S'
echo
echo "=== ① ab336 跑足版（2e9 token / 61,035 步）==="
for t in ab-old ab-new; do
  if [ -f "ab336/$t.jsonl" ]; then
    printf '  %-7s %s\n' "$t" "$(tail -1 "ab336/$t.jsonl" | cut -c1-150)"
  else
    printf '  %-7s （还没有 jsonl）\n' "$t"
  fi
done
echo "  正在跑：$(pgrep -f 'pretrain500 .*--tag ab-' | wc -l) 条 · 日志尾："
tail -2 _ab336.log 2>/dev/null | sed 's/^/    /'

echo
echo "=== ①b 两臂的 val 轨迹（**同一把尺子**：老语料 val）==="
for t in ab-old ab-new; do
  echo "  --- $t ---"
  grep val_mean "ab336/$t.jsonl" 2>/dev/null | sed 's/^/    /' | cut -c1-120
done

echo
echo "=== ② 队列 ==="
#: ⚠️ 模式要写成**完整文件名**：`[_]${q%.sh}[.]sh` 会拼出 `[_]_queue...`（两个下划线）✗
#:    ⇒ 明明在跑也报 0 个（我因此误判"队列死了"、多起了一份）。
for q in _queue_after_xl _queue_a1c_v2; do
  printf '  %-22s %s 个进程\n' "$q.sh" "$(pgrep -f "^bash /root/autodl-tmp/${q}\\.sh$" | wc -l)"
done
tail -2 _queue_after_xl.log 2>/dev/null | sed 's/^/    /'
tail -2 _queue_a1c_a2c.log 2>/dev/null | sed 's/^/    /'

echo
echo "=== ③ 卡 / 盘 ==="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | sed 's/^/  /'
df -h "$T" | tail -1 | sed 's/^/  /'
echo "  盘上大件："
du -sh "$T"/corpus-65k "$T"/ab-corpus "$T"/pretrain500 "$T"/sftnb 2>/dev/null | sed 's/^/    /'

echo
echo "=== ④ 训练进程 ==="
ps -eo pid,etime,args | grep -E 'pretrain500' | grep -v grep | cut -c1-110
