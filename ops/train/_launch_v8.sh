#!/bin/bash
# ============================================================================
#  v8 = 去重(v7) + 新料 —— 等 xlv4dd 训练完，占 GPU0 起这条臂
# ============================================================================
#  剂量（N / STEPS）**不写死在脚本里**，从 `_v8_dose.env` 读 ——
#  写死过一次就出过事：语料改了、STEPS 没改 ⇒ 剂量律 `round(9N/32)` 被破坏，
#  而破坏是**不报错**的（只是训练量不对），两轮结果就没法比。
set -u
T=/root/autodl-tmp
D=$T/sftnb
: "${V8_DOSE:=$T/_v8_dose.env}"
export PYTHONUNBUFFERED=1

echo "=========== v8 排队 $(date -Iseconds) ==========="
t=0
while [ ! -f "$D/DONE_XL_XLV4DD" ]; do
  if [ -f "$D/FAILED_XL_XLV4DD" ]; then
    echo "✗ xlv4dd 训练失败 ⇒ **不排 v8**（否则是拿一个坏基准去比）"
    exit 9
  fi
  sleep 60; t=$((t+60))
  [ $((t % 600)) -le 60 ] && echo "  .. 等 xlv4dd 第 $((t/60)) 分钟（现在 $(date +%H:%M)）"
  [ "$t" -ge 21600 ] && { echo "✗ 等超时 6h"; exit 8; }
done
echo "  OK xlv4dd 完了（等了 $((t/60)) 分钟）"

[ -f "$V8_DOSE" ] || { echo "✗ 缺剂量文件 $V8_DOSE"; exit 7; }
# shellcheck disable=SC1090
. "$V8_DOSE"
echo "  剂量：N=$V8_N STEPS=$V8_STEPS 语料=$(basename "$V8_CORPUS")"
echo "  对照：xlv7 N=234205 STEPS=65870 ⇒ v8 用的是它的 $(( V8_STEPS * 100 / 65870 ))% 算力"

# 语料身份（在真机上再算一次 md5，与本地那一次对账）
MD5=$(md5sum "$V8_CORPUS" | cut -d' ' -f1)
echo "  语料 md5=$MD5（本地记的是 $V8_MD5）"
[ "$MD5" = "$V8_MD5" ] || { echo "✗ md5 不一致 —— 停下"; exit 6; }

CORPUS="$V8_CORPUS" EXPECT_N="$V8_N" STEPS="$V8_STEPS" TAG=xlv8 GPU=0 \
REQUIRE_ZERO="engword2" REQUIRE_POS="pitfall lit wordprob reason" \
  nohup setsid bash "$T/_xl_arm_new.sh" >> "$D/_v8_train.log" 2>&1 &
echo "  pid=$!  日志 $D/xl_xlv8.log"
sleep 15
tail -n 4 "$D/xl_xlv8.log" 2>/dev/null || echo "  （日志还没出现）"
echo "=========== v8 已排 $(date -Iseconds) ==========="
