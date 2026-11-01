#!/bin/bash
# ============================================================================
#  删掉两条坏臂的归档（用户要求）＋ **真正**把两支臂起起来
# ============================================================================
#  ## 上一版为什么没起来（我的错，记在这里免得再犯）
#
#  上一版里我写了 `cd "$REPO"` 然后 `bash _xl_arm_share.sh` —— 而那个脚本在
#  `/root/autodl-tmp/`，不在 repo 里 ⇒ 两条臂**立刻死在 "No such file or directory"**，
#  而我在 90 秒后只看 `nvidia-smi`（卡还没开始用）＋ `tail` 旧日志，
#  于是输出看起来"发出去了"，其实一条都没跑。**判据又一次跑在错的信号上**：
#     · 只看 nvidia-smi ⇒ 分不清"还没开始"和"死了"
#     · tail 的是**上一轮留下的同名日志** ⇒ 看到的是 2026-10-16 的内容
#  这一版：用绝对路径；起跑前把旧日志改名；起跑后**同时验三样**
#  （新日志的时间戳、外层日志有没有报错、GPU 是否被占）。
set -u
T=/root/autodl-tmp
D=$T/sftnb
PY=/root/miniconda3-py311/bin/python
SHARE=$T/_xl_arm_share.sh          #: ⚠️ 绝对路径。它就是**不在** repo 里。
cd "$T" || exit 1
date '+%m-%d %H:%M:%S'

echo "########## 1) 删掉坏臂归档（用户：不想要了，直接删）##########"
ls -la "$D/archive/" 2>/dev/null
rm -f "$D/archive/sftXL-xlv16.bad-20261016.pt" "$D/archive/sftXL-xlv17.bad-20261016.pt"
echo "  已删 2 个 .pt；保留 archive/WHY.txt（**结论的文字记录**：那个 bug 的现象、判据、阈值都在文档里，"
echo "   不需要靠那两份 1.2GB 的权重才能复现结论）"
ls -la "$D/archive/" 2>/dev/null
df -h "$T" | tail -1

echo
echo "########## 2) 旧日志改名（否则新臂会追加到 2026-10-16 那份里，看日志会看串）##########"
for t in xlv16 xlv17; do
  if [ -f "$D/xl_$t.log" ]; then
    mv "$D/xl_$t.log" "$D/xl_$t.old-20261016.log"
    echo "  xl_$t.log → xl_$t.old-20261016.log"
  fi
  [ -f "$D/xl_${t}_outer.log" ] && mv "$D/xl_${t}_outer.log" "$D/xl_${t}_outer.old-20261016.log"
done

echo
echo "########## 3) 闸：脚本在不在、语料在不在、卡空不空 ##########"
for f in "$SHARE" "$T/sft-qa5-v18.json" "$T/sft-qa5-v19.json"; do
  [ -f "$f" ] && echo "  ✓ $f ($(stat -c %s "$f") B)" || echo "  ✗ **缺** $f"
done
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
echo "  还在跑的训练进程：$(pgrep -f '^/root/miniconda3-py311/bin/python -u -m ' | wc -l) 个（该是 0）"

echo
echo "########## 4) 起两支臂 ##########"
CORPUS="$T/sft-qa5-v18.json" EXPECT_N=87194 STEPS=65870 TAG=xlv16 GPU=0 LR=3e-5 \
  setsid nohup bash "$SHARE" >> "$D/xl_xlv16_outer.log" 2>&1 </dev/null &
sleep 30
CORPUS="$T/sft-qa5-v19.json" EXPECT_N=92187 STEPS=65870 TAG=xlv17 GPU=1 LR=3e-5 \
  setsid nohup bash "$SHARE" >> "$D/xl_xlv17_outer.log" 2>&1 </dev/null &
echo "  两条都发出去了，等 150 秒看它们**是不是真的在干活**"

echo
echo "########## 5) 三样一起验（日志时间戳 / 报错 / GPU）##########"
sleep 150
date '+%m-%d %H:%M:%S'
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
for t in xlv16 xlv17; do
  echo "--- $t ---"
  echo "  [外层日志] $(tail -2 "$D/xl_${t}_outer.log" 2>/dev/null | tr '\n' ' ' | cut -c1-170)"
  echo "  [内层日志] $(tail -3 "$D/xl_$t.log" 2>/dev/null | tr '\n' ' ' | cut -c1-200)"
  echo "  日志文件时间：$(stat -c '%y' "$D/xl_$t.log" 2>/dev/null | cut -c1-19)（该是刚刚）"
  echo "  进程：$(pgrep -f "_xl_arm_share\.sh" | wc -l) 个 share 脚本 · $(pgrep -f 'sft_eos|posttrain|train' | wc -l) 个训练进程"
done
echo
echo "########## 6) 判据：两条臂到底活了没有 ##########"
alive=0
for t in xlv16 xlv17; do
  if grep -qE 'start|steps=|build|epoch|step +[0-9]' "$D/xl_$t.log" 2>/dev/null; then
    if ! grep -qi 'No such file\|Traceback\|✗' "$D/xl_$t.log" "$D/xl_${t}_outer.log" 2>/dev/null; then
      alive=$((alive + 1)); echo "  ✓ $t 有活动且没报错"
    else
      echo "  ✗ $t 日志里有报错：$(grep -i 'No such file\|Traceback\|✗' "$D/xl_$t.log" "$D/xl_${t}_outer.log" 2>/dev/null | head -2 | cut -c1-120)"
    fi
  else
    echo "  ? $t 还没写出可判读的内容"
  fi
done
echo "  ⇒ 活着 $alive / 2"
