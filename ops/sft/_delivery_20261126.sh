#!/bin/bash
# V11 交付臂（2026-11-26，100% 基座）—— 一版一参数，便于 5–8 次迭代。
#
# 用法:
#   bash ops/sft/_delivery_20261126.sh <base.pt> <data.jsonl> <out_name> [mix_json] [epochs] [lr]
# 例:
#   bash ops/sft/_delivery_20261126.sh /root/autodl-tmp/base100p.pt /root/autodl-tmp/v11_delivery.jsonl d1 \
#        "$(cat ops/sft/_mix_delivery.json)" 2 2.5e-6
#
# 产出: <out_name>.pt + eval/chat37_<name>.json / letter30_<name>.json / board/<name>_610.jsonl / en150_<name>.json
set -u
BASE="${1:?base.pt}"
DATA="${2:?data.jsonl}"
NAME="${3:?out name}"
MIXFILE="${4:-}"
EPOCHS="${5:-2}"
LR="${6:-2.5e-6}"

LOG="/root/_sft_${NAME}.log"
PY=/root/miniconda3/bin/python
D=$(dirname "$BASE")
CK="$D/sft_${NAME}.pt"
E=/root/autodl-tmp/eval
exec >> "$LOG" 2>&1
cd /root/repo || exit 1
echo "===================== SFT ${NAME} [$(date '+%F %T')] ====================="
ls -lh "$BASE" "$DATA" || { echo "缺文件，退出"; exit 1; }
MIXARG=""
if [ -n "$MIXFILE" ] && [ -f "$MIXFILE" ]; then MIXARG="--mix $(cat "$MIXFILE")"; fi
STEPS=$($PY /root/_steps_v814.py "$DATA" "$EPOCHS")
echo "[$(date '+%F %T')] 数据 $(wc -l < "$DATA") 行 · ${EPOCHS} 遍 · 步数 $STEPS · lr $LR · mix=${MIXARG:-均匀}"
rm -f "$CK"
$PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$DATA" --out "$CK" \
  --steps "$STEPS" --pack 1 --batch 8 --seq 1024 --lr "$LR" --warmup 100 \
  --save-every 0 --log-every 200 $MIXARG
echo "[$(date '+%F %T')] 训练 rc=$?"
mkdir -p "$E" /root/autodl-tmp/eval/board
$PY /root/_chat_eval_run.py --ckpt "$CK" --name "$NAME" --out "$E/chat37_${NAME}.json"
$PY ops/eval/_eval_letter30.py --ckpt "$CK" --name "$NAME" --out "$E/letter30_${NAME}.json"
$PY ops/eval/_board610_run.py --ckpt "$CK" --out "/root/autodl-tmp/eval/board/sft_${NAME}_610.jsonl"
$PY ops/eval/_eval_en.py --ckpt "$CK" --out "$E/en150_${NAME}.json"
touch "/root/_sft_${NAME}.done"
echo "[$(date '+%F %T')] ==== ${NAME} 完成 ===="
